import { useEffect, useMemo, useState } from "react";
import type { KbDoc } from "@/lib/types";

const SUGGESTIONS = ["port scan", "T1046", "lateral movement", "credential dumping", "log4j", "ransomware"];

export default function KnowledgeBase() {
  const [docs, setDocs] = useState<KbDoc[] | null>(null);
  const [error, setError] = useState(false);
  const [q, setQ] = useState("port scan");
  const [kind, setKind] = useState("all");

  useEffect(() => {
    fetch("/data/kb.json").then((r) => r.json()).then(setDocs).catch(() => setError(true));
  }, []);

  const results = useMemo(() => {
    if (!docs) return [];
    const terms = q.toLowerCase().split(/\s+/).filter((t) => t.length > 1);
    if (terms.length === 0) return [];
    return docs
      .filter((d) => kind === "all" || d.kind === kind)
      .map((d) => {
        const title = d.title.toLowerCase();
        const body = d.text.toLowerCase();
        const phrase = q.trim().toLowerCase();
        let score = d.id.toLowerCase() === phrase ? 50 : 0;
        if (terms.length > 1) {
          if (title.includes(phrase)) score += 10;
          if (body.includes(phrase)) score += 8;
          if (terms.every((t) => title.includes(t) || body.includes(t))) score += 4;
        }
        for (const t of terms) {
          if (title.includes(t)) score += 5;
          if (d.tactics.some((x) => x.includes(t))) score += 2;
          if (body.includes(t)) score += 1 + Math.min(3, body.split(t).length - 2);
          if (d.id.toLowerCase().includes(t)) score += 3;
        }
        return { d, score };
      })
      .filter((r) => r.score > 0)
      .sort((a, b) => b.score - a.score)
      .slice(0, 15);
  }, [docs, q, kind]);

  return (
    <section className="card">
      <div className="toolbar">
        <input type="search" value={q} onChange={(e) => setQ(e.target.value)} placeholder="Search ATT&CK techniques and exploited CVEs…" aria-label="Search knowledge base" />
        <select value={kind} onChange={(e) => setKind(e.target.value)} aria-label="Kind">
          <option value="all">ATT&amp;CK + CVE</option>
          <option value="attack">ATT&amp;CK only</option>
          <option value="cve">CVE only</option>
        </select>
        {docs && <span className="muted">{docs.length.toLocaleString()} entries</span>}
      </div>
      <div className="chips" style={{ marginBottom: 8 }}>
        {SUGGESTIONS.map((s) => <button key={s} className="chip" onClick={() => setQ(s)}>{s}</button>)}
      </div>
      {error && <div className="empty">Could not load the knowledge base.</div>}
      {!docs && !error && <div className="empty">Loading knowledge base…</div>}
      {docs && results.length === 0 && <div className="empty">No matches. Try another term.</div>}
      {results.map(({ d }) => (
        <article className="kb-card" key={d.id}>
          <h3>
            <a href={d.url} target="_blank" rel="noreferrer">{d.id}</a> · {d.title}{" "}
            <span className={`badge ${d.kind === "attack" ? "neutral" : "warn"}`}>{d.kind === "attack" ? "ATT&CK" : "CVE"}</span>
            {d.severity && <span className="badge neutral" style={{ marginLeft: 6 }}>{d.severity}{d.cvss ? ` · CVSS ${d.cvss}` : ""}</span>}
          </h3>
          {d.tactics.length > 0 && <div className="muted">tactics: {d.tactics.join(", ")}</div>}
          <p>{d.text.length > 420 ? `${d.text.slice(0, 420).trimEnd()}…` : d.text}</p>
          {d.mitigations.length > 0 && <p>Mitigations: {d.mitigations.join(" · ")}</p>}
        </article>
      ))}
    </section>
  );
}
