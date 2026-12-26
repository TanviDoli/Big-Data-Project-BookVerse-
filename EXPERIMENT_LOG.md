# BookVerse — Experiment Log (EXPERIMENT_LOG.md)

All values recorded here come exclusively from verified executions on real Goodreads data.

| Run ID | Timestamp | Stage / Profile | Model / Config | Key Metrics | Runtime | Artifacts / Notes |
|---|---|---|---|---|---|---|
| `prep_smoke` | 2026-12-23T12:58Z | Spark Prepare (`smoke`) | 250k scanned -> 60,517 explicit ratings, 518 users, 7,514 books (7,274 works) | Sparsity `0.98445`, zero/implicit `128,375` separated | 5m 53s | `data/processed/smoke/`, `reports/dataset_audit/audit_smoke.json` |
| `als_smoke_v2` | 2026-12-23T15:29Z | Spark MLlib ALS (`smoke`, mean-centered) | `rank=32`, `regParam=0.1`, `maxIter=10`, `mean=3.9702` | `val_RMSE=0.9193`, `val_MAE=0.7284`, cold NaN coverage `0.0%` | 18.81s | `artifacts/smoke/als/` |
| `eval_smoke_v2` | 2026-12-23T15:30Z | 4-Scenario Eval (`smoke`) | `bv_smoke_r32_tfidf_svd_mlp_mse_cos_v1` | `WW_NDCG@10=0.0050`, `WC_NDCG@10=0.0766`, `CW_NDCG@10=0.0893`, `CC_NDCG@10=0.0217` | 3.34s | `reports/evaluation/eval_smoke.md` |
| `prep_dev` | 2026-12-23T15:35Z | Spark Prepare (`dev`) | 2.5M scanned -> 688,064 explicit ratings, 4,843 users, 20,000 books (18,929 works), 8,598 authors | Sparsity `0.992896`, `97.25%` desc, `68.99%` valid covers | 264.96s | `data/processed/dev/`, `reports/dataset_audit/audit_dev.json` |
| `als_dev` | 2026-12-23T15:38Z | Spark MLlib ALS (`dev`, mean-centered grid) | Grid `r={32,64} x reg={0.05,0.1,0.15}`, best `rank=64, reg=0.1, maxIter=12` | `val_RMSE=0.8563`, `val_MAE=0.6738`, `U=(4117,64)`, `Q=(16998,64)` | ~160s | `artifacts/dev/als/` |
| `nlp_dev` | 2026-12-23T15:55Z | NLP Embeddings (`dev`, 20,000 books) | TF-IDF+SVD (256-d), Word2Vec (200-d), MiniLM `all-MiniLM-L6-v2` (384-d CPU) | TF-IDF `10.2s`, W2V `82.04s`, MiniLM `23.6 books/s` | 16m 16s | `artifacts/dev/embeddings/` |
| `imap_dev` | 2026-12-23T16:02Z | Item Mapping (`dev`) | Best: `tfidf_svd + mlp_mse` (ep=27) vs Ridge/Word2Vec/MiniLM | `val_MSE=0.0237`, `cos=0.3325`, `WC_val_NDCG@10=0.0671` | ~90s | `artifacts/dev/mappings/best_item_mapper.pt` |
| `umap_dev` | 2026-12-23T16:03Z | User Mapping (`dev`) | Best: `ridge(alpha=1000.0)` on `tfidf_svd` vs MLP variants | `val_MSE=0.0256`, `cos=0.3067`, `CW5_val_NDCG@10=0.0504` | ~30s | `artifacts/dev/mappings/best_user_mapper.joblib` |
| `eval_dev` | 2026-12-23T16:04Z | 4-Scenario Untouched Test (`dev`) | `bv_dev_r64_tfidf_svd_mlp_mse_v1` | `WC_NDCG@10=0.0326` (vs `0.0` ALS, `0.0046` pop), `CW_NDCG@10=0.0488`, `CC_NDCG@10=0.0176` | 46.47s | `reports/evaluation/eval_dev.md`, `reports/figures/*.png` |
| `bench_dev` | 2026-12-23T16:04Z | Latency Benchmark (`dev`) | CPU i7-1355U + MongoDB 8.0.6 (20k books, 3,002 new) | Scoring 20k `0.225ms` mean; book ingest `14.35ms` mean; `f_user` `0.27ms`; Mongo fetch `32.74ms` | ~5s | `reports/latency/latency_dev.md` |
