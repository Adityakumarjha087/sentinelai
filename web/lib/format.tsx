import type { ReactNode } from "react";

export function fmtPct(x: number, digits = 1): string {
  return `${(x * 100).toFixed(digits)}%`;
}

export function fmtTime(ts: string): string {
  const d = new Date(ts);
  if (Number.isNaN(d.getTime())) return ts;
  return d.toISOString().replace("T", " ").slice(0, 19) + " UTC";
}

function inline(text: string, key: string): ReactNode[] {
  const out: ReactNode[] = [];
  const re = /(\*\*[^*]+\*\*|`[^`]+`|\[[^\]]+\]\([^)]+\)|_[^_]+_)/g;
  let last = 0;
  let i = 0;
  for (const m of text.matchAll(re)) {
    const idx = m.index ?? 0;
    if (idx > last) out.push(text.slice(last, idx));
    const tok = m[0];
    const k = `${key}-${i++}`;
    if (tok.startsWith("**")) out.push(<strong key={k}>{inline(tok.slice(2, -2), k)}</strong>);
    else if (tok.startsWith("`")) out.push(<code key={k}>{tok.slice(1, -1)}</code>);
    else if (tok.startsWith("[")) {
      const [, label, href] = /\[([^\]]+)\]\(([^)]+)\)/.exec(tok)!;
      out.push(
        <a key={k} href={href} target="_blank" rel="noreferrer">
          {label}
        </a>
      );
    } else out.push(<em key={k}>{tok.slice(1, -1)}</em>);
    last = idx + tok.length;
  }
  if (last < text.length) out.push(text.slice(last));
  return out;
}

/** Minimal Markdown for the generated incident reports: headings, bullets, checkboxes, tables of text. */
export function Markdown({ source }: { source: string }) {
  const nodes: ReactNode[] = [];
  let bullets: string[] = [];
  const flush = (k: number) => {
    if (bullets.length) {
      nodes.push(
        <ul key={`ul-${k}`}>
          {bullets.map((b, i) => (
            <li key={i}>{inline(b.replace(/^\[ \]\s*/, "☐ "), `li-${k}-${i}`)}</li>
          ))}
        </ul>
      );
      bullets = [];
    }
  };
  source.split("\n").forEach((line, i) => {
    if (/^\s*[-*]\s+/.test(line)) {
      bullets.push(line.replace(/^\s*[-*]\s+/, ""));
      return;
    }
    flush(i);
    const h = /^(#{1,3})\s+(.*)/.exec(line);
    if (h) {
      const Tag = (`h${h[1].length + 2}` as "h3" | "h4" | "h5");
      nodes.push(<Tag key={i}>{inline(h[2], `h-${i}`)}</Tag>);
    } else if (line.trim()) nodes.push(<p key={i}>{inline(line, `p-${i}`)}</p>);
  });
  flush(source.length);
  return <div className="md">{nodes}</div>;
}
