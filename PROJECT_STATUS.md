# BookVerse — Project Status (PROJECT_STATUS.md)

**Last updated:** 2026-12-26T17:02+05:30
**Spec:** `BOOKVERSE_MASTER_SPEC.md` (unchanged)

## Current Status
- **All core Big Data, ML/NLP, MongoDB, FastAPI, and React TypeScript phases are COMPLETE and VERIFIED.**
- Live services running (`mongod` on `127.0.0.1:27017`, FastAPI on `127.0.0.1:8000`, Vite React on `localhost:5173`).

## Verified Milestones (`dev` profile)
- **Dataset (`dev`):** `688,064` explicit 1–5 ratings, `4,843` users, `20,000` books (`18,929` unique works), `8,598` authors. Zero-rating implicit interactions (`1,316,141`) kept separate.
- **Leakage-Safe Splits:** Automated assertions passed (`0` work overlap, `0` cold entity leakage, `0` train/eval pair overlap).
- **Spark MLlib ALS:** Grid search selected `rank=64, regParam=0.1` (`val_RMSE=0.8563`, `val_MAE=0.6738`).
- **NLP Embeddings:** TF-IDF+SVD (256-d), Word2Vec (200-d), Sentence-BERT `all-MiniLM-L6-v2` (384-d) for all `20,000` books.
- **Mappers:** Item mapper `tfidf_svd + mlp_mse` (`WC_val_NDCG@10=0.0671`); User mapper `ridge(alpha=1000.0)` (`CW5_val_NDCG@10=0.0504`).
- **MongoDB Feature Store:** `20,000` books (`16,998` existing, `3,002` new), `20,000` embeddings, `20,000` factors, `8,598` authors, `10` genres, `0` default user accounts.
- **Tests:** `7/7` unit tests + `2/2` integration tests + `1/1` full Playwright E2E browser test (`10/10` total) PASSING with zero console/page/network errors.
- **Browser Screenshots:** 10 verified screenshots captured in `reports/screenshots/` (`01_landing_dark.png` through `10_admin_console.png`, including Light theme & Mobile `390x844` overflow checks).
- **Frontend Production Build:** `tsc && vite build` passed with zero errors.

## Blockers / Notes
- **No NVIDIA CUDA GPU:** Executed on CPU (`i7-1355U`, `13.55 GB` RAM) with documented CPU fallback.
- **No reliable timestamps in `goodreads_interactions.csv`:** Deterministic work-grouped and user-stratified splits used instead of chronological splits.
