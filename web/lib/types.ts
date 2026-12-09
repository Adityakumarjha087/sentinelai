export type Alert = Record<string, any>;

export type Verdict = {
  is_malicious: boolean;
  confidence: number;
  severity: "low" | "medium" | "high" | "critical";
  attack_techniques: string[];
  evidence: string[];
  recommended_actions: { action: string; requires_human_approval: boolean }[];
  needs_human_review: boolean;
  notes: string[];
};

export type Investigation = {
  analyst: string;
  verdict: Verdict;
  trace: Record<string, any>[];
  report_markdown: string;
};

export type Item = { alert: Alert; investigation: Investigation };

export type ModelRow = {
  model: string;
  precision: number;
  recall: number;
  f1: number;
  fpr: number;
  roc_auc: number;
  pr_auc: number;
  fit_s: number;
};

export type Overview = {
  health: {
    detector: { detector: string; threshold: number; flows_scored: number; flows_flagged: number; flagged_attack_share: number };
    events: number;
  };
  results: { models: ModelRow[]; per_attack: { label: string; isolation_forest: number; autoencoder: number }[] };
  feed: {
    alerts: number;
    ground_truth: Record<string, number>;
    severity: Record<string, number>;
    analyst_agrees_with_label: number;
  };
};

export type KbDoc = {
  id: string;
  kind: "attack" | "cve";
  title: string;
  text: string;
  url: string;
  tactics: string[];
  mitigations: string[];
  severity: string | null;
  cvss: number | null;
};
