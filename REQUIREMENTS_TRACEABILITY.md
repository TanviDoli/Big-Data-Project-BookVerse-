# BookVerse — Requirements Traceability Matrix

Authoritative source: `BOOKVERSE_MASTER_SPEC.md` (unchanged).

| ID | Requirement (Spec §) | Planned Component | Verification | Status |
|---|---|---|---|---|
| R-01 | Autonomous workspace/hardware audit & tracking files (§1, §4) | `AGENTS.md`, `PROJECT_STATUS.md`, `IMPLEMENTATION_PLAN.md`, `REQUIREMENTS_TRACEABILITY.md`, `EXPERIMENT_LOG.md` | Files created & updated with verified outputs | DONE |
| R-02 | Referenced paper verified accurately; new-user extension documented (§2) | `docs/ACADEMIC_REPORT.md` | Cross-checked DOI `10.31449/inf.v48i5.5255`; 4-equation scope amendment | DONE |
| R-03 | Locate & audit 6 Goodreads files, ID maps, schema, missing/duplicates (§5) | `ml/preprocessing/spark_prepare.py` | `reports/dataset_audit/audit_dev.json` & `.md` | DONE |
| R-04 | Spark DataFrame cleaning, explicit 1–5 ratings, partitioned Parquet (§5) | `ml/preprocessing/spark_prepare.py` | `data/processed/dev/{books,authors,ratings}.parquet` | DONE |
| R-05 | Leakage-safe train/val/test manifests, work-grouped cold books & cold users (§6) | `ml/datasets/splits.py` | Automated leakage assertions pass + `test_leakage_assertion_catches_overlap` | DONE |
| R-06 | Actual Spark MLlib explicit ALS training, tuning, persistence, NaN coverage (§7) | `ml/als/train_als.py` | Grid search `r={32,64} x reg={0.05,0.1,0.15}`, saved `spark_als_model` & `.npy` | DONE |
| R-07 | NLP text preprocessing + TF-IDF + Word2Vec + MiniLM (384-d) (§8) | `ml/nlp/build_embeddings.py`, `text_prep.py` | Saved vectorizers, Word2Vec, MiniLM 20,000x384 embeddings | DONE |
| R-08 | Book embedding -> ALS factor mapping (Ridge + MLP comparison) (§9) | `ml/mappings/train_item_mapping.py` | Compared Ridge, MLP-MSE, MLP-MSE+Cos across 3 embeddings | DONE |
| R-09 | User preference -> ALS factor mapping (Ridge + MLP + regimes) (§10) | `ml/mappings/train_user_mapping.py` | Evaluated across `k={0,1,3,5}` onboarding regimes | DONE |
| R-10 | Regularized least-squares fold-in `solve(Q^T Q + λI, Q^T r)` (§10) | `ml/serving/fold_in.py`, `backend/app/services/factors.py` | Unit test `test_fold_in_matches_closed_form_rls` + live rating upgrade | DONE |
| R-11 | Four-scenario scoring (W/W, W/C, C/W, C/C) in shared versioned space (§3) | `ml/evaluation/evaluate_all.py`, `ml/serving/` | Evaluated independently on untouched test splits | DONE |
| R-12 | Baselines (Popularity, Pure ALS, TF-IDF, W2V, MiniLM, ALS+NLP) + Recall/NDCG@5/10/20 + coverage (§16) | `ml/evaluation/evaluate_all.py` | `reports/evaluation/eval_dev.{json,md}`, `reports/figures/*.png` | DONE |
| R-13 | Latency benchmarks (MongoDB, inference, scoring, API, login-to-rec) (§16) | `ml/evaluation/benchmark_latency.py` | `reports/latency/latency_dev.{json,md}` | DONE |
| R-14 | Real local MongoDB feature store (all 16 collections + indexes) (§13) | `backend/app/db/mongo.py`, `scripts/import_to_mongodb.py` | 20,000 books/embeddings/factors, 8,598 authors, 10 genres imported | DONE |
| R-15 | FastAPI backend, Argon2id, HttpOnly JWT, RBAC, zero default accounts (§14) | `backend/app/` | `tests/integration/test_api_and_mongo.py` (all pass; 0 default users) | DONE |
| R-16 | Live new-book ingestion (pending/processing/ready/failed, retry, no ALS retrain) (§12) | `backend/app/services/ingestion.py` | Integration test verifies sync NLP-to-ALS + eligibility | DONE |
| R-17 | Frontend: Landing, Auth, Onboarding, Home (new + Explore), Details, Library, Profile, Admin (§15) | `frontend/` | Vite production build passed; browser E2E inspection running | IN PROGRESS |
| R-18 | Dark (#101018/#191923/#7955DC/#A78BFA) & Light themes, responsive (§15) | `frontend/` | CSS tokens + Tailwind dark/light; browser verification running | IN PROGRESS |
| R-19 | No research dashboard, no cold-start simulator, no hardcoded recs/fake scores (§15) | `frontend/`, `backend/` | Code audit + withheld ratings nulled on `catalogue_type="new"` | DONE |
| R-20 | Documentation, Mermaid diagrams, startup & demo scripts (§17, §20) | `docs/ACADEMIC_REPORT.md`, `README.md`, `scripts/start_bookverse.ps1` | Complete & updated with verified numbers | DONE |
| R-21 | Progressive scaling (`smoke` -> `dev`) & optimization (§18) | `configs/profiles.yaml`, mean-centered ALS + grid search | `smoke` -> `dev` (688k ratings, 20k books) completed | DONE |
