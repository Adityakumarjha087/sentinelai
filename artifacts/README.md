# Pre-built demo artifacts

Small, reproducible outputs so the demo works without downloading the
306 MB CICIDS2017 dataset or retraining. `scripts/export_dashboard_data.py` runs
the pipeline over them to produce the static data behind the hosted dashboard
(`web/public/data`):

| Path | What | Rebuild with |
|---|---|---|
| `models/cicids2017/best/` | trained autoencoder detector (ROC-AUC 0.947) | `make data train` |
| `featurizer.json` | feature scaling fitted on the training split | `make data` |
| `kb/` | ATT&CK + CISA KEV vector store (3,006 chunks) | `make kb` |
| `demo_flows.parquet` | 30k-flow random sample of the Friday PortScan capture | `make data` |

The app finds them through environment variables:

```bash
SENTINEL_KB_DIR=artifacts/kb
SENTINEL_DETECTOR_DIR=artifacts/models/cicids2017/best
SENTINEL_FEATURIZER_PATH=artifacts/featurizer.json
SENTINEL_DEMO_FLOWS_PATH=artifacts/demo_flows.parquet
```
