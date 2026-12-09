# How SentinelAI works

SentinelAI is a defensive SOC-analyst pipeline: it normalizes security logs, flags anomalous
network flows with a trained detector, investigates alerts with an agent that only sees
sanitized log content through allow-listed read-only tools, maps findings to MITRE ATT&CK via a
hybrid retrieval knowledge base, and writes incident reports.

It runs in three shapes:

- **Python package + CLIs** (`sentinel-data`, `sentinel-detect`, `sentinel-kb`, `sentinel-guard`,
  `sentinel-eval`) for building datasets, models and the knowledge base.
- **FastAPI service** (`api/main.py`) and **Streamlit dashboard** (`ui/app.py`), run locally or
  with `docker compose up`; both load the same artifacts in-process.
- **Static Next.js dashboard** (`web/`), the hosted demo. It has no backend: its JSON under
  `web/public/data` was produced by running the real API in-process
  (`scripts/export_dashboard_data.py`).

## Data flow

```mermaid
flowchart LR
    subgraph Build[Offline build]
        RAW[CICIDS2017 CSV/parquet<br/>Sysmon XML] --> NORM[data/: parse + normalize<br/>common event schema, parquet]
        NORM --> FEAT[data/features.py<br/>flow features]
        FEAT --> TRAIN[detection/train.py<br/>Isolation Forest vs autoencoder<br/>MLflow tracking]
        STIX[ATT&CK STIX + known-exploited CVEs] --> KBB[rag/: chunk, embed<br/>BM25 + ChromaDB]
    end
    subgraph Runtime[API / Streamlit, in-process]
        RES[api/resources.py<br/>loads sample, KB, detector, classifier]
        DET[detection/service.py<br/>score a day of flows → alert feed]
        AG[agent/investigator.py<br/>analyst: rule-based or LLM]
        GR[guardrails/<br/>sanitize, delimit, injection detector]
        TOOLS[agent/tools.py<br/>allow-listed read-only tools]
        REP[agent/report.py<br/>Markdown / PDF]
    end
    TRAIN --> RES
    KBB --> RES
    RES --> DET --> AG
    GR --> AG
    AG <--> TOOLS
    TOOLS <--> KBB
    AG --> REP
    AG --> API[FastAPI endpoints]
    API -- scripts/export_dashboard_data.py --> JSON[(web/public/data/*.json)]
    JSON --> WEB[Next.js static dashboard<br/>Vercel]
```

## Main components

| Path | Responsibility |
|---|---|
| `common/settings.py` | Pydantic settings, all read from `SENTINEL_*` environment variables (or `.env`). |
| `data/` | Download (checksum-verified), CICIDS2017 and Sysmon parsers, normalization to one event schema (parquet), flow feature engineering, synthetic data, the `sentinel-data` CLI. |
| `detection/` | Benign-only training split, Isolation Forest and PyTorch autoencoder behind one interface, threshold selection and metrics, MLflow-tracked training (`sentinel-detect`), and `service.py`, which scores a whole day of flows and samples the flagged ones into an alert feed. |
| `rag/` | ATT&CK / CVE document parsing and chunking, embeddings, `HybridRetriever` (BM25 + ChromaDB vectors, reciprocal-rank fusion, cross-encoder rerank), `sentinel-kb`. |
| `agent/` | Investigation loop (`investigator.py`), the LLM client protocol and an Anthropic client (`llm.py`), read-only tools (`tools.py`), structured verdict and policy checks (`verdict.py`), incident reports (`report.py`). |
| `guardrails/` | Control/invisible-character stripping and nonce-delimited untrusted text, regex injection patterns, an optional fine-tuned DistilBERT injection classifier (`sentinel-guard`). |
| `eval/` | Labelled evaluation set and harness (`sentinel-eval`) with offline baseline analysts. |
| `api/` | FastAPI app: `GET /health`, `/alerts`, `/detections`, `/kb/search`; `POST /investigate`, `/reports` (Markdown or PDF). `resources.py` loads whatever artifacts exist and reports what is missing. |
| `ui/app.py` | Streamlit dashboard (local / Docker): feeds, investigations, reports, CSV export. |
| `web/` | Next.js 15 static export: overview (metrics, detector comparison, recall by attack), network detections and host events tables with an investigation drawer, knowledge-base search, light/dark theme. |
| `scripts/` | `export_dashboard_data.py` (builds `web/public/data`), `smoke_test.py` (checks a running deployment), `record_demo.py` (demo GIF). |
| `artifacts/` | Small pre-built detector, featurizer, knowledge base and 30k-flow sample so the demo needs no 306 MB download. |

## Data model and storage

There is no database server. Storage is files:

- **Events**: the common event schema (`data/schema.py`), stored as parquet under
  `data/processed/` (git-ignored) or `artifacts/demo_flows.parquet`.
- **Models**: detector weights + metadata (`artifacts/models/cicids2017/best/`), feature scaling
  (`artifacts/featurizer.json`); training runs tracked in MLflow (`sqlite:///mlflow.db` by default).
- **Knowledge base**: ChromaDB persistent store plus JSONL chunks/documents (`artifacts/kb/`).
- **Static dashboard data**: `web/public/data/overview.json`, `detections.json`, `events.json`,
  `kb.json`.

## External services

- **Dataset / KB sources** (build time only): CICIDS2017 mirror on Hugging Face, MITRE ATT&CK
  STIX, CISA known-exploited vulnerabilities, sentence-transformers / cross-encoder / DistilBERT
  models from Hugging Face.
- **LLM provider** (optional): the Anthropic API for the LLM analyst. Without a key, investigations
  use the offline `RuleBasedAnalyst`; the hosted demo uses that analyst.
- **Vercel**: hosts the static dashboard.
- **GitHub Actions**: lint, mypy, pytest, and a Docker build + smoke test.

## Local setup

```bash
make install        # uv sync
make demo-data      # offline synthetic flows through the pipeline
make api            # http://127.0.0.1:8000/docs
make ui             # Streamlit dashboard
docker compose up --build   # API :8000 and Streamlit :8501

# Static dashboard
cd web && npm ci && npm run dev     # http://localhost:3000
```

To regenerate the static dashboard data from the shipped artifacts:

```bash
SENTINEL_KB_DIR=artifacts/kb SENTINEL_DETECTOR_DIR=artifacts/models/cicids2017/best \
SENTINEL_FEATURIZER_PATH=artifacts/featurizer.json SENTINEL_DEMO_FLOWS_PATH=artifacts/demo_flows.parquet \
uv run python scripts/export_dashboard_data.py
```

## Tests

```bash
make check          # ruff format --check, ruff check, mypy (strict), pytest
cd web && npm run build   # type-checks and exports the dashboard
```

CI (`.github/workflows/ci.yml`) runs the same checks and builds the Docker image, starts it with
compose and runs `scripts/smoke_test.py` against it.

## Deployment

- **Dashboard**: Vercel project `sentinelai`, deployed from `web/` with the Vercel CLI
  (`vercel deploy --prod`). `next.config.mjs` uses `output: "export"`, so the result is plain
  static files; nothing runs server-side.
- **API / Streamlit**: not hosted. Run them locally or with Docker (`Dockerfile`,
  `docker-compose.yml`, read-only containers with dropped capabilities).

## Environment variables

Names only; see `.env.example`.

- Paths and data: `SENTINEL_DATA_DIR`, `SENTINEL_CICIDS_BASE_URL`, `SENTINEL_MODELS_DIR`,
  `SENTINEL_MLFLOW_TRACKING_URI`
- Optional artifacts: `SENTINEL_KB_DIR`, `SENTINEL_DETECTOR_DIR`, `SENTINEL_FEATURIZER_PATH`,
  `SENTINEL_DEMO_FLOWS_PATH`, `SENTINEL_INJECTION_MODEL_DIR`, `SENTINEL_MAX_DETECTIONS`
- LLM analyst: `ANTHROPIC_API_KEY`, `SENTINEL_LLM_MODEL`
