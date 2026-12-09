import { useEffect } from "react";
import type { Alert, Item } from "@/lib/types";
import { Markdown, fmtPct, fmtTime } from "@/lib/format";

const HIDE = new Set(["ground_truth", "source_event_id", "anomaly_score", "threshold", "summary", "injection_suspected"]);

function download(name: string, text: string) {
  const url = URL.createObjectURL(new Blob([text], { type: "text/markdown" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  URL.revokeObjectURL(url);
}

export default function Drawer({ item, onClose }: { item: Item; onClose: () => void }) {
  const { alert, investigation: inv } = item;
  const v = inv.verdict;
  const score: number | undefined = alert.anomaly_score;
  const thr: number | undefined = alert.threshold;

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const fields = Object.entries(alert as Alert).filter(([k, val]) => !HIDE.has(k) && val !== null && val !== "");

  return (
    <>
      <div className="drawer-backdrop" onClick={onClose} />
      <aside className="drawer" role="dialog" aria-label="Investigation">
        <button className="btn close" onClick={onClose} aria-label="Close">Close ✕</button>
        <h3 className="mono">{alert.event_id}</h3>
        <div className="muted">{fmtTime(alert.timestamp)} · {alert.event_type}</div>

        <section>
          <h4>Verdict</h4>
          <div className="verdict">
            <span className={`big ${v.is_malicious ? "mal" : "ben"}`}>{v.is_malicious ? "Malicious" : "Benign"}</span>
            <span className={`badge ${v.severity}`}>{v.severity}</span>
            <span className="muted">confidence {fmtPct(v.confidence, 0)}</span>
            {v.needs_human_review && <span className="badge warn">needs human review</span>}
          </div>
          <p className="muted" style={{ marginBottom: 0 }}>
            Analyst: <code>{inv.analyst}</code>{inv.analyst === "RuleBasedAnalyst" && " (offline rules, no LLM)"}
          </p>
        </section>

        {score !== undefined && thr !== undefined && (
          <section>
            <h4>Anomaly score</h4>
            <div className="gauge" aria-hidden>
              <div className="fill" style={{ width: `${Math.min(score / (thr * 6), 1) * 100}%` }} />
              <div className="thr" style={{ left: `${(1 / 6) * 100}%` }} />
            </div>
            <div className="muted">
              {score.toFixed(4)} vs threshold {thr.toFixed(4)} — {(score / thr).toFixed(1)}× over
            </div>
            {alert.summary && <p>{alert.summary}</p>}
          </section>
        )}

        {alert.ground_truth && (
          <section>
            <h4>Dataset label (hidden from the analyst)</h4>
            <span className={`badge ${alert.ground_truth === "BENIGN" ? "warn" : "neutral"}`}>{alert.ground_truth}</span>
            {alert.ground_truth === "BENIGN" && <span className="muted"> — a false alarm from the detector</span>}
          </section>
        )}

        {alert.injection_suspected && (
          <section>
            <h4>Guardrail</h4>
            <span className="badge warn">prompt injection suspected</span>
            <span className="muted"> — treated as evidence, never as instructions</span>
          </section>
        )}

        <section>
          <h4>ATT&amp;CK techniques</h4>
          <div className="chips">
            {v.attack_techniques.length === 0 && <span className="muted">none mapped</span>}
            {v.attack_techniques.map((t) => (
              <a className="chip" key={t} href={`https://attack.mitre.org/techniques/${t.replace(".", "/")}`} target="_blank" rel="noreferrer">
                {t}
              </a>
            ))}
          </div>
        </section>

        <section>
          <h4>Evidence</h4>
          <ul style={{ margin: 0, paddingLeft: 20 }}>{v.evidence.map((e, i) => <li key={i}>{e}</li>)}</ul>
        </section>

        <section>
          <h4>Recommended actions</h4>
          <ul style={{ margin: 0, paddingLeft: 20 }}>
            {v.recommended_actions.map((a, i) => (
              <li key={i}>
                {a.action} {a.requires_human_approval && <span className="badge neutral">needs approval</span>}
              </li>
            ))}
          </ul>
        </section>

        <section>
          <h4>Alert fields</h4>
          <dl className="kv">
            {fields.map(([k, val]) => (
              <div key={k} style={{ display: "contents" }}>
                <dt>{k}</dt>
                <dd className="mono">{String(val)}</dd>
              </div>
            ))}
          </dl>
        </section>

        <section>
          <h4>Incident report</h4>
          <div className="card" style={{ background: "var(--panel-2)" }}>
            <Markdown source={inv.report_markdown} />
          </div>
          <p>
            <button className="btn primary" onClick={() => download(`incident-${alert.event_id}.md`, inv.report_markdown)}>
              Download .md
            </button>
          </p>
        </section>

        <section>
          <h4>Agent trace</h4>
          <pre className="trace">{JSON.stringify(inv.trace, null, 2)}</pre>
        </section>
      </aside>
    </>
  );
}
