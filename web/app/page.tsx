"use client";

import { useEffect, useState } from "react";
import type { Item, Overview as OverviewData } from "@/lib/types";
import Overview from "@/components/Overview";
import AlertTable from "@/components/AlertTable";
import KnowledgeBase from "@/components/KnowledgeBase";
import ThemeToggle from "@/components/ThemeToggle";

type Tab = "overview" | "flows" | "events" | "kb";

export default function Page() {
  const [tab, setTab] = useState<Tab>("overview");
  const [overview, setOverview] = useState<OverviewData | null>(null);
  const [flows, setFlows] = useState<Item[] | null>(null);
  const [events, setEvents] = useState<Item[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [openId, setOpenId] = useState<string | null>(null);

  useEffect(() => {
    const fromHash = () => {
      const [h, id] = window.location.hash.slice(1).split("/");
      if (h === "overview" || h === "flows" || h === "events" || h === "kb") setTab(h);
      setOpenId(id ? decodeURIComponent(id) : null);
    };
    fromHash();
    window.addEventListener("hashchange", fromHash);
    return () => window.removeEventListener("hashchange", fromHash);
  }, []);

  useEffect(() => {
    const get = (name: string) =>
      fetch(`/data/${name}.json`).then((r) => {
        if (!r.ok) throw new Error(`${name}: ${r.status}`);
        return r.json();
      });
    Promise.all([get("overview"), get("detections"), get("events")])
      .then(([o, f, e]) => {
        setOverview(o);
        setFlows(f);
        setEvents(e);
      })
      .catch((e) => setError(String(e.message ?? e)));
  }, []);

  const tabs: [Tab, string, number?][] = [
    ["overview", "Overview"],
    ["flows", "Network detections", flows?.length],
    ["events", "Host events", events?.length],
    ["kb", "Knowledge base"],
  ];

  return (
    <div className="shell">
      <header className="topbar">
        <div className="brand">
          <div className="logo" aria-hidden>S</div>
          <div>
            <h1>SentinelAI</h1>
            <p>AI SOC analyst · detection, ATT&amp;CK retrieval, guarded investigation</p>
          </div>
        </div>
        <span className="spacer" />
        <a className="pill" href="https://github.com/Adityakumarjha087/sentinelai" target="_blank" rel="noreferrer">
          GitHub ↗
        </a>
        <span className="pill"><span className="dot" />Precomputed demo</span>
        <ThemeToggle />
      </header>

      <div className="notice" role="note">
        <strong>Static demo.</strong> Every alert, score, verdict and report below was produced by the real pipeline
        (trained autoencoder, ATT&amp;CK knowledge base, investigation agent) and exported ahead of time, so this page
        needs no GPU or server. Verdicts come from the offline rule-based analyst; the LLM analyst needs an API key.
      </div>

      <nav className="tabs" role="tablist">
        {tabs.map(([id, label, n]) => (
          <button key={id} role="tab" aria-selected={tab === id} className="tab" onClick={() => { setTab(id); window.history.replaceState(null, "", `#${id}`); }}>
            {label}
            {n !== undefined && <span className="count">{n}</span>}
          </button>
        ))}
      </nav>

      {error && <div className="card empty">Could not load demo data ({error}).</div>}
      {!error && !overview && <div className="card empty">Loading…</div>}
      {overview && tab === "overview" && <Overview data={overview} />}
      {flows && tab === "flows" && <AlertTable key="flows" items={flows} kind="flow" openId={openId} />}
      {events && tab === "events" && <AlertTable key="events" items={events} kind="event" openId={openId} />}
      {tab === "kb" && <KnowledgeBase />}

      <p className="foot">
        Detector trained on CICIDS2017 benign traffic. Defensive use only. Source and evaluation harness on GitHub.
      </p>
    </div>
  );
}
