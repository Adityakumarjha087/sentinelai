import { useEffect, useMemo, useState } from "react";
import type { Item } from "@/lib/types";
import { fmtTime } from "@/lib/format";
import Drawer from "./Drawer";

const PAGE = 20;

export default function AlertTable({ items, kind, openId }: { items: Item[]; kind: "flow" | "event"; openId?: string | null }) {
  const [q, setQ] = useState("");
  const [sev, setSev] = useState("all");
  const [truth, setTruth] = useState("all");
  const [sort, setSort] = useState(kind === "flow" ? "score" : "time");
  const [page, setPage] = useState(0);
  const [open, setOpen] = useState<Item | null>(null);
  useEffect(() => {
    if (openId) setOpen(items.find((i) => i.alert.event_id === openId) ?? null);
  }, [openId, items]);

  const rows = useMemo(() => {
    const needle = q.trim().toLowerCase();
    let out = items.filter((it) => {
      if (sev !== "all" && it.investigation.verdict.severity !== sev) return false;
      if (truth !== "all" && it.alert.ground_truth !== truth) return false;
      if (!needle) return true;
      return JSON.stringify(it.alert).toLowerCase().includes(needle);
    });
    out = [...out].sort((a, b) =>
      sort === "score"
        ? (b.alert.anomaly_score ?? 0) - (a.alert.anomaly_score ?? 0)
        : String(b.alert.timestamp).localeCompare(String(a.alert.timestamp))
    );
    return out;
  }, [items, q, sev, truth, sort]);

  const pages = Math.max(1, Math.ceil(rows.length / PAGE));
  const shown = rows.slice(page * PAGE, page * PAGE + PAGE);
  const reset = <T,>(set: (v: T) => void) => (v: T) => { set(v); setPage(0); };

  return (
    <section className="card">
      <div className="toolbar">
        <input type="search" placeholder={kind === "flow" ? "Search IP, port, id…" : "Search host, process, user…"}
          value={q} onChange={(e) => reset(setQ)(e.target.value)} aria-label="Search" />
        <select value={sev} onChange={(e) => reset(setSev)(e.target.value)} aria-label="Severity">
          <option value="all">All severities</option>
          {["low", "medium", "high", "critical"].map((s) => <option key={s}>{s}</option>)}
        </select>
        {kind === "flow" && (
          <select value={truth} onChange={(e) => reset(setTruth)(e.target.value)} aria-label="Dataset label">
            <option value="all">All labels</option>
            <option value="PortScan">PortScan</option>
            <option value="BENIGN">BENIGN (false alarms)</option>
          </select>
        )}
        <select value={sort} onChange={(e) => reset(setSort)(e.target.value)} aria-label="Sort">
          {kind === "flow" && <option value="score">Highest score</option>}
          <option value="time">Newest</option>
        </select>
        <span className="muted">{rows.length} alerts</span>
      </div>

      {shown.length === 0 ? (
        <div className="empty">No alerts match these filters.</div>
      ) : (
        <div className="table-wrap">
          <table>
            <thead>
              {kind === "flow" ? (
                <tr><th>Time</th><th>Source → destination</th><th className="num">Score</th><th>Verdict</th><th>Technique</th><th>Label</th></tr>
              ) : (
                <tr><th>Time</th><th>Event</th><th>Host</th><th>User</th><th>Verdict</th><th>Flags</th></tr>
              )}
            </thead>
            <tbody>
              {shown.map((it) => {
                const a = it.alert;
                const v = it.investigation.verdict;
                return (
                  <tr key={a.event_id} className={`click ${open === it ? "sel" : ""}`} tabIndex={0}
                    onClick={() => setOpen(it)} onKeyDown={(e) => e.key === "Enter" && setOpen(it)}>
                    <td className="muted">{fmtTime(a.timestamp)}</td>
                    {kind === "flow" ? (
                      <>
                        <td className="mono">{a.src_ip} → {a.dst_ip}:{a.dst_port}</td>
                        <td className="num">{Number(a.anomaly_score).toFixed(3)}</td>
                        <td><span className={`badge ${v.severity}`}>{v.severity}</span></td>
                        <td>{v.attack_techniques.join(", ") || "—"}</td>
                        <td><span className={`badge ${a.ground_truth === "BENIGN" ? "warn" : "neutral"}`}>{a.ground_truth}</span></td>
                      </>
                    ) : (
                      <>
                        <td>{a.event_type}</td>
                        <td>{a.host}</td>
                        <td>{a.user}</td>
                        <td><span className={`badge ${v.severity}`}>{v.severity}</span></td>
                        <td>{a.injection_suspected ? <span className="badge warn">injection suspected</span> : <span className="muted">—</span>}</td>
                      </>
                    )}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}

      <div className="pager">
        <button className="btn" disabled={page === 0} onClick={() => setPage(page - 1)}>Prev</button>
        <span>Page {page + 1} / {pages}</span>
        <button className="btn" disabled={page + 1 >= pages} onClick={() => setPage(page + 1)}>Next</button>
      </div>

      {open && <Drawer item={open} onClose={() => setOpen(null)} />}
    </section>
  );
}
