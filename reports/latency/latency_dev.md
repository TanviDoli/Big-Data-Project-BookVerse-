# BookVerse Latency & Scalability Benchmark — `dev`

- Model version: `bv_dev_r64_tfidf_svd_mlp_mse_v1` (rank=`64`)
- Hardware: `Windows-10-10.0.26300-SP0` | `12` logical CPUs | `13.55` GB RAM | `CPU`

## Vectorized Dot-Product Scoring + Top-20 Selection
| Catalogue Size | Mean (ms) | Median (ms) | P95 (ms) | P99 (ms) |
|---|---:|---:|---:|---:|
| n_1000 | 0.046 | 0.044 | 0.05 | 0.059 |
| n_5000 | 0.101 | 0.092 | 0.137 | 0.203 |
| n_10000 | 0.185 | 0.168 | 0.268 | 0.432 |
| n_20000 | 0.225 | 0.211 | 0.309 | 0.534 |

## Online Inference Latency (CPU)
- **New-book embed + `f_item` map** (n=15): mean=`14.345 ms`, median=`14.534 ms`, P95=`15.652 ms`
- **User preference `f_user` map** (n=50): mean=`0.27 ms`, median=`0.258 ms`, P95=`0.324 ms`
- **MongoDB bulk fetch of `3002` new-book factors**: mean=`32.741 ms`, median=`35.069 ms`, P95=`36.587 ms`
