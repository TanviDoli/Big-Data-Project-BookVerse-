# BookVerse — Requirements Traceability Matrix

Authoritative source: `BOOKVERSE_MASTER_SPEC.md` (unchanged).

| ID | Requirement (Spec §) | Planned Component | Verification | Status |
|---|---|---|---|---|
| R-01 | Autonomous workspace/hardware audit & tracking files (§1, §4) | `AGENTS.md`, `PROJECT_STATUS.md`, `IMPLEMENTATION_PLAN.md`, `REQUIREMENTS_TRACEABILITY.md`, `EXPERIMENT_LOG.md` | Files created, verified hardware recorded | DONE |
| R-02 | Referenced paper verified accurately; new-user extension documented (§2) | `docs/ACADEMIC_REPORT.md` | Cross-checked DOI `10.31449/inf.v48i5.5255` | IN PROGRESS |
| R-03 | Locate & audit 6 Goodreads files, ID maps, schema, missing/duplicates (§5) | `ml/preprocessing/spark_audit.py` | Actual Spark audit report JSON/MD | PENDING |
| R-04 | Spark DataFrame cleaning, explicit 1–5 ratings, partitioned Parquet (§5) | `ml/preprocessing/spark_prepare.py` | Parquet outputs + row counts | PENDING |
| R-05 | Leakage-safe train/val/test manifests, work-grouped cold books & cold users (§6) | `ml/datasets/splits.py` | Automated leakage assertions pass | PENDING |
| R-06 | Actual Spark MLlib explicit ALS training, tuning, persistence, NaN coverage (§7) | `ml/als/train_als.py` | Saved Spark ALS model + factor Parquet + metrics | PENDING |
| R-07 | NLP text preprocessing + TF-IDF + Word2Vec + MiniLM (384-d) (§8) | `ml/nlp/` | Saved vectorizers/models/embeddings + checkpoints | PENDING |
| R-08 | Book embedding -> ALS factor mapping (Ridge + MLP comparison) (§9) | `ml/mappings/train_item_mapping.py` | Validation metrics + saved best mapper | PENDING |
| R-09 | User preference -> ALS factor mapping (Ridge + MLP + regimes) (§10) | `ml/mappings/train_user_mapping.py` | Validation metrics + saved best mapper | PENDING |
| R-10 | Regularized least-squares fold-in `solve(Q^T Q + λI, Q^T r)` (§10) | `ml/serving/fold_in.py` & `backend/app/services/factors.py` | Unit tests + live API rating update | PENDING |
| R-11 | Four-scenario scoring (W/W, W/C, C/W, C/C) in shared versioned space (§3) | `ml/serving/scorer.py`, `ml/evaluation/evaluate_all.py` | Unit tests + eval report | PENDING |
| R-12 | Baselines (Popularity, Pure ALS, TF-IDF, W2V, MiniLM, ALS+NLP) + Recall/NDCG@5/10/20 + coverage (§16) | `ml/evaluation/evaluate_all.py` | Actual evaluation JSON/CSV/charts | PENDING |
| R-13 | Latency benchmarks (MongoDB, inference, scoring, API, login-to-rec) (§16) | `ml/evaluation/benchmark_latency.py` | Actual latency report JSON/MD | PENDING |
| R-14 | Real local MongoDB feature store (all 16 collections + indexes) (§13) | `backend/app/db/`, `scripts/import_to_mongodb.py` | Collection counts, index check, CRUD tests | PENDING |
| R-15 | FastAPI backend, Argon2id, HttpOnly JWT, RBAC, zero default accounts (§14) | `backend/app/` | API & security pytest suite | PENDING |
| R-16 | Live new-book ingestion (pending/processing/ready/failed, retry, no ALS retrain) (§12) | `backend/app/services/ingestion.py` | Integration + E2E test | PENDING |
| R-17 | Frontend: Landing, Auth, Onboarding, Home (new + Explore), Details, Library, Profile, Admin (§15) | `frontend/` | Playwright E2E + browser screenshots | PENDING |
| R-18 | Dark (#101018/#191923/#7955DC/#A78BFA) & Light themes, responsive (§15) | `frontend/` | Visual browser inspection (desktop/tablet/mobile) | PENDING |
| R-19 | No research dashboard, no cold-start simulator, no hardcoded recs/fake scores (§15) | `frontend/`, `backend/` | Code & UI audit | PENDING |
| R-20 | Documentation, Mermaid diagrams, startup & demo scripts (§17, §20) | `docs/`, `scripts/`, `README.md` | Verified launch script & docs | PENDING |
| R-21 | Progressive scaling (dev -> larger profile) & optimization (§18) | `ml/experiments/` | Experiment log entries | PENDING |
