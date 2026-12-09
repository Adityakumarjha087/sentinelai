# Pre-built demo artifacts

Small, reproducible outputs so the hosted demo works without downloading the
306 MB CICIDS2017 dataset or retraining:

| Path | What | Rebuild with |
|---|---|---|
| `models/cicids2017/best/` | trained autoencoder detector (ROC-AUC 0.947) | `make data train` |
| `featurizer.json` | feature scaling fitted on the training split | `make data` |
| `kb/` | ATT&CK + CISA KEV vector store (3,006 chunks) | `make kb` |
| `demo_flows.parquet` | 30k-flow random sample of the Friday PortScan capture | `make data` |

The app finds them through `SENTINEL_KB_DIR`, `SENTINEL_DETECTOR_DIR`,
`SENTINEL_FEATURIZER_PATH` and `SENTINEL_DEMO_FLOWS_PATH` (see `render.yaml`).
