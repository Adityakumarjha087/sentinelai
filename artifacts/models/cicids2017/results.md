| model | precision | recall | f1 | false_positive_rate | roc_auc | pr_auc | fit (s) |
|---|---|---|---|---|---|---|---|
| isolation_forest | 0.7056 | 0.8351 | 0.7649 | 0.1115 | 0.9251 | 0.6605 | 0.9 |
| autoencoder | 0.7687 | 0.9637 | 0.8552 | 0.0928 | 0.9467 | 0.7369 | 14.2 |

| attack label | isolation_forest | autoencoder |
|---|---|---|
| Bot | 0.264 | 0.616 |
| DDoS | 0.974 | 1.000 |
| DoS GoldenEye | 0.580 | 0.641 |
| DoS Hulk | 0.694 | 0.996 |
| DoS Slowhttptest | 0.998 | 0.996 |
| DoS slowloris | 0.997 | 0.960 |
| FTP-Patator | 0.509 | 0.172 |
| Heartbleed | 1.000 | 1.000 |
| Infiltration | 0.833 | 0.778 |
| PortScan | 0.999 | 1.000 |
| SSH-Patator | 0.007 | 0.006 |
| Web Attack - Brute Force | 0.045 | 0.000 |
| Web Attack - Sql Injection | 0.000 | 0.000 |
| Web Attack - XSS | 0.037 | 0.000 |
