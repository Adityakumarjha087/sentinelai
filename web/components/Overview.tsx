import type { Overview as OverviewData } from "@/lib/types";
import { fmtPct } from "@/lib/format";

function Kpi({ label, value, sub }: { label: string; value: string; sub?: string }) {
  return (
    <div className="card kpi">
      <div className="label">{label}</div>
      <div className="value">{value}</div>
      {sub && <div className="sub">{sub}</div>}
    </div>
  );
}

export default function Overview({ data }: { data: OverviewData }) {
  const ae = data.results.models.find((m) => m.model === "autoencoder")!;
  const det = data.health.detector;
  const attacks = [...data.results.per_attack].sort((a, b) => b.autoencoder - a.autoencoder);
  const { feed } = data;
  const mal = feed.ground_truth.PortScan ?? 0;
  const ben = feed.ground_truth.BENIGN ?? 0;

  return (
    <>
      <div className="grid kpis">
        <Kpi label="ROC-AUC" value={ae.roc_auc.toFixed(3)} sub="autoencoder, CICIDS2017 test split" />
        <Kpi label="Recall" value={fmtPct(ae.recall)} sub="attack flows caught" />
        <Kpi label="Precision" value={fmtPct(ae.precision)} sub="flagged flows that are attacks" />
        <Kpi label="False-positive rate" value={fmtPct(ae.fpr)} sub="benign flows flagged" />
        <Kpi
          label="Flows scored"
          value={det.flows_scored.toLocaleString()}
          sub={`${det.flows_flagged.toLocaleString()} flagged (${fmtPct(det.flows_flagged / det.flows_scored)})`}
        />
      </div>

      <div className="grid cols-2">
        <section className="card">
          <h2>Detector comparison</h2>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Model</th>
                  <th className="num">ROC-AUC</th>
                  <th className="num">PR-AUC</th>
                  <th className="num">F1</th>
                  <th className="num">Recall</th>
                  <th className="num">FPR</th>
                </tr>
              </thead>
              <tbody>
                {data.results.models.map((m) => (
                  <tr key={m.model}>
                    <td>
                      {m.model.replace("_", " ")}
                      {m.model === "autoencoder" && <span className="badge ok" style={{ marginLeft: 8 }}>deployed</span>}
                    </td>
                    <td className="num">{m.roc_auc.toFixed(3)}</td>
                    <td className="num">{m.pr_auc.toFixed(3)}</td>
                    <td className="num">{m.f1.toFixed(3)}</td>
                    <td className="num">{m.recall.toFixed(3)}</td>
                    <td className="num">{m.fpr.toFixed(3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="muted" style={{ marginTop: 10 }}>
            Trained unsupervised on benign traffic only; attacks are anomalies. Threshold{" "}
            <code>{det.threshold.toFixed(4)}</code>.
          </p>
        </section>

        <section className="card">
          <h2>Recall by attack type (autoencoder)</h2>
          <div className="bars">
            {attacks.map((a) => (
              <div className="bar-row" key={a.label} title={`Isolation forest: ${fmtPct(a.isolation_forest)}`}>
                <span className="name">{a.label}</span>
                <span className="bar-track">
                  <span className="bar-fill" style={{ width: `${Math.max(a.autoencoder * 100, 0.5)}%`, display: "block" }} />
                </span>
                <span className="val">{fmtPct(a.autoencoder, 0)}</span>
              </div>
            ))}
          </div>
          <p className="muted" style={{ marginTop: 10 }}>
            Honest limits: it catches volumetric and scan attacks well, and misses low-and-slow ones (SSH-Patator, web
            attacks) that look like normal traffic.
          </p>
        </section>

        <section className="card">
          <h2>Analyst queue in this demo</h2>
          <div className="bars">
            <div className="bar-row">
              <span className="name">Port scan (true attack)</span>
              <span className="bar-track"><span className="bar-fill" style={{ width: `${(mal / feed.alerts) * 100}%`, display: "block" }} /></span>
              <span className="val">{mal}</span>
            </div>
            <div className="bar-row">
              <span className="name">Benign (false alarm)</span>
              <span className="bar-track"><span className="bar-fill" style={{ width: `${(ben / feed.alerts) * 100}%`, display: "block", background: "var(--medium)" }} /></span>
              <span className="val">{ben}</span>
            </div>
          </div>
          <p style={{ marginTop: 12 }}>
            The investigation agent&apos;s verdict matched the dataset label on{" "}
            <strong>
              {feed.analyst_agrees_with_label} of {feed.alerts}
            </strong>{" "}
            flows. The analyst never sees the label.
          </p>
        </section>

        <section className="card">
          <h2>How an alert becomes a verdict</h2>
          <div className="flow">
            <div className="step"><b>1 · Detect</b><span>Autoencoder scores each flow against a benign baseline</span></div>
            <div className="step"><b>2 · Guard</b><span>Log text is sanitized and scanned for prompt injection</span></div>
            <div className="step"><b>3 · Investigate</b><span>Agent calls allow-listed tools and ATT&amp;CK retrieval</span></div>
            <div className="step"><b>4 · Enforce</b><span>Policy code validates the verdict; destructive actions need human approval</span></div>
          </div>
        </section>
      </div>
    </>
  );
}
