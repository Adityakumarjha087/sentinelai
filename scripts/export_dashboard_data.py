"""Export the dashboard's data bundle from the real pipeline.

Runs the API in-process (detector, host-event feed, knowledge base, investigation
agent) and writes static JSON under ``web/public/data`` so the Next.js dashboard
can be hosted for free without torch. Nothing here is invented: every alert,
score, verdict and report comes from the same code the FastAPI service runs.

    SENTINEL_KB_DIR=artifacts/kb ... uv run python scripts/export_dashboard_data.py

Investigations use the repo's offline ``RuleBasedAnalyst`` unless an LLM client is
configured; the bundle records which analyst produced each verdict.
"""

from __future__ import annotations

import contextlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from api.main import default_app

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "web" / "public" / "data"
MAX_DETECTIONS = 500


def parse_results(path: Path) -> dict[str, Any]:
    """The two markdown tables in results.md as plain dicts."""
    models, labels = [], []
    for line in path.read_text().splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 8 and cells[0] not in ("model", "---") and not cells[0].startswith("-"):
            models.append(
                {
                    "model": cells[0],
                    "precision": float(cells[1]),
                    "recall": float(cells[2]),
                    "f1": float(cells[3]),
                    "fpr": float(cells[4]),
                    "roc_auc": float(cells[5]),
                    "pr_auc": float(cells[6]),
                    "fit_s": float(cells[7]),
                }
            )
        elif len(cells) == 3 and cells[0] not in ("attack label",) and not cells[0].startswith("-"):
            with contextlib.suppress(ValueError):
                labels.append({"label": cells[0], "isolation_forest": float(cells[1]), "autoencoder": float(cells[2])})
    return {"models": models, "per_attack": labels}


def compact_kb(path: Path) -> list[dict[str, Any]]:
    docs = []
    for line in path.read_text().splitlines():
        d = json.loads(line)
        docs.append(
            {
                "id": d["doc_id"],
                "kind": d["kind"],
                "title": d["title"],
                "text": re.sub(r"\s+", " ", d["text"])[:1200],
                "url": d["url"],
                "tactics": d.get("tactics") or [],
                "mitigations": (d.get("mitigations") or [])[:4],
                "severity": d.get("severity"),
                "cvss": d.get("cvss"),
            }
        )
    return docs


def write(name: str, payload: Any) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(payload, separators=(",", ":"), default=str))
    print(f"wrote {name}: {(OUT / name).stat().st_size / 1024:.0f} KB")


def main() -> None:
    client = TestClient(default_app())
    health = client.get("/health").json()

    detections = client.get(f"/detections?limit={MAX_DETECTIONS}").json()
    host = client.get("/alerts?limit=500").json()

    def investigate(alert: dict[str, Any]) -> dict[str, Any]:
        body = client.post("/investigate", json={"alert": alert})
        body.raise_for_status()
        data = body.json()
        return {
            "analyst": data["analyst"],
            "verdict": data["verdict"],
            "trace": data["trace"],
            "report_markdown": data["report_markdown"],
        }

    flows = []
    for alert in detections["alerts"]:
        flows.append({"alert": alert, "investigation": investigate(alert)})
    events = []
    for alert in host:
        events.append({"alert": alert, "investigation": investigate({"event_id": alert["event_id"]})})

    verdicts = Counter(f["investigation"]["verdict"]["severity"] for f in flows)
    truth = Counter(f["alert"].get("ground_truth") for f in flows)
    correct = sum(
        1
        for f in flows
        if f["investigation"]["verdict"]["is_malicious"] == (f["alert"].get("ground_truth") not in (None, "BENIGN"))
    )

    write(
        "overview.json",
        {
            "health": health,
            "results": parse_results(ROOT / "artifacts" / "models" / "cicids2017" / "results.md"),
            "feed": {
                "alerts": len(flows),
                "ground_truth": dict(truth),
                "severity": dict(verdicts),
                "analyst_agrees_with_label": correct,
            },
        },
    )
    write("detections.json", flows)
    write("events.json", events)
    write("kb.json", compact_kb(ROOT / "artifacts" / "kb" / "documents.jsonl"))


if __name__ == "__main__":
    main()
