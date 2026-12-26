# BookVerse Latency & Scalability Benchmark — `smoke`

- Model version: `bv_smoke_r32_tfidf_svd_ridge_v1` (rank=`32`)
- Hardware: `Windows-10-10.0.26300-SP0` | `12` logical CPUs | `13.55` GB RAM | `CPU`

## Vectorized Dot-Product Scoring + Top-20 Selection
| Catalogue Size | Mean (ms) | Median (ms) | P95 (ms) | P99 (ms) |
|---|---:|---:|---:|---:|
| n_1000 | 0.015 | 0.013 | 0.023 | 0.027 |
| n_5000 | 0.047 | 0.05 | 0.063 | 0.069 |
| n_7514 | 0.041 | 0.041 | 0.042 | 0.048 |

## Online Inference Latency (CPU)
- **New-book embed + `f_item` map** (n=15): mean=`11.337 ms`, median=`11.217 ms`, P95=`12.835 ms`
- **User preference `f_user` map** (n=50): mean=`0.484 ms`, median=`0.379 ms`, P95=`0.656 ms`
- **MongoDB bulk fetch of `1144` new-book factors**: mean=`7.887 ms`, median=`7.594 ms`, P95=`10.572 ms`
