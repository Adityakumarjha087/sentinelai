import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "SentinelAI — AI SOC analyst",
  description:
    "Autoencoder anomaly detection (ROC-AUC 0.947) on CICIDS2017, MITRE ATT&CK retrieval, an investigation agent and prompt-injection guardrails.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
