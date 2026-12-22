# BookVerse — Cold-Start-Robust Hybrid ALS Recommendation Platform (BD-27)

BookVerse is a full-stack personalized book discovery platform built on Apache Spark (PySpark MLlib ALS), multi-paradigm NLP content embeddings (TF-IDF + SVD, Word2Vec, Sentence-BERT `all-MiniLM-L6-v2`), supervised latent-factor mapping networks (Ridge & PyTorch MLP), MongoDB operational feature storage, FastAPI, and React + TypeScript + Tailwind CSS.

## Key Academic & Engineering Features
- **Four-Scenario Cold-Start Architecture** in one shared, versioned ALS latent space:
  - Warm × Warm: `p_u · q_i`
  - Warm × Cold (new book): `p_u · f_item(x_i)`
  - Cold × Warm (new user): `f_user(z_u) · q_i`
  - Cold × Cold (both new): `f_user(z_u) · f_item(x_i)`
- **Apache Spark 3.5.5 Preprocessing & Explicit ALS** over the 6 UCSD Goodreads files (explicit 1–5 ratings, zero-rating implicit interactions tracked separately, work-grouped cold-book holdouts, automated zero-leakage assertions).
- **Real-Time User Fold-In**: Regularized least-squares `solve(Q^T Q + λI, Q^T r)` once a registered user rates `≥ 5` warm books.
- **MongoDB 8.0 Feature Store**: All 16 required collections with unique, compound, text-search, and TTL indexes.
- **Zero Default Registered Accounts**: Admin access is granted exclusively via `scripts/promote_admin.py` for an already registered account.
- **Live New-Book Ingestion**: Admin book additions run NLP embedding + `f_item(x_i)` factor mapping in the background without retraining ALS.

## Verified Hardware Environment (this machine)
- Windows 11 Home Single Language (64-bit)
- Intel Core i7-1355U (10 cores / 12 threads), 13.55 GB RAM
- Intel Iris Xe Graphics (CPU fallback for PyTorch & Sentence-BERT)
- Storage: `C:` ~22 GB free, `D:` ~212 GB free (`D:\BookVerseData` holds MongoDB data, Spark temp, and HF caches)
- OpenJDK 11.0.0.2 + Python 3.10.11 + Node v24.18.0

## Quick Start (using trained artifacts)
```powershell
.\scripts\start_bookverse.ps1
```
- Frontend: http://localhost:5173
- Backend API Docs: http://127.0.0.1:8000/docs
- Health/Readiness: http://127.0.0.1:8000/api/ready

## Full ML Pipeline Commands
```powershell
# 1. Spark preprocessing & audit (smoke / dev / standard)
.venv\Scripts\python.exe -m ml.preprocessing.spark_prepare --profile dev

# 2. Leakage-safe train / val / test splits
.venv\Scripts\python.exe -m ml.datasets.splits --profile dev

# 3. Spark MLlib explicit ALS training & validation grid search
.venv\Scripts\python.exe -m ml.als.train_als --profile dev

# 4. NLP embeddings (TF-IDF+SVD, Word2Vec, Sentence-BERT MiniLM)
.venv\Scripts\python.exe -m ml.nlp.build_embeddings --profile dev

# 5. Item embedding -> ALS factor mapping (Ridge vs MLP)
.venv\Scripts\python.exe -m ml.mappings.train_item_mapping --profile dev

# 6. User preference -> ALS factor mapping (Ridge vs MLP)
.venv\Scripts\python.exe -m ml.mappings.train_user_mapping --profile dev

# 7. Untouched test evaluation (all 4 scenarios + baselines + figures + manifest)
.venv\Scripts\python.exe -m ml.evaluation.evaluate_all --profile dev

# 8. Import features into MongoDB feature store (zero default users)
.venv\Scripts\python.exe -m scripts.import_to_mongodb --profile dev

# 9. Latency & scalability benchmark
.venv\Scripts\python.exe -m ml.evaluation.benchmark_latency --profile dev
```

## Explicit Admin Promotion (no default admin exists)
1. Sign up normally in the BookVerse web UI.
2. Promote your registered email locally:
```powershell
.venv\Scripts\python.exe -m scripts.promote_admin --email your@email.com
```

## Running Tests
```powershell
.venv\Scripts\python.exe -m pytest tests/unit -v
.venv\Scripts\python.exe -m pytest tests/integration -v
```

## Troubleshooting
- **PySpark on Windows (`JAVA_HOME` / `winutils.exe`):** Configured automatically by `ml/config.py` using OpenJDK 11 and `tools/hadoop/bin/{winutils.exe,hadoop.dll}`.
- **PowerShell `npm` script policy:** Use `npm.cmd` instead of `npm`.
- **Disk space on `C:`:** Heavy writable runtime data (`mongodb/`, `spark_tmp/`, `hf_cache/`, `pip_cache/`) lives in `D:\BookVerseData`.
- **No CUDA GPU:** CPU fallback is automatic and documented; embeddings checkpoint every chunk so interrupted runs resume cleanly.

## Documentation & Reports
- Authoritative spec: `BOOKVERSE_MASTER_SPEC.md` (unchanged)
- Academic report & Mermaid diagrams: `docs/ACADEMIC_REPORT.md`
- Tracking files: `AGENTS.md`, `PROJECT_STATUS.md`, `IMPLEMENTATION_PLAN.md`, `REQUIREMENTS_TRACEABILITY.md`, `EXPERIMENT_LOG.md`
- Evaluation reports & figures: `reports/dataset_audit/`, `reports/evaluation/`, `reports/latency/`, `reports/figures/`, `reports/screenshots/`
