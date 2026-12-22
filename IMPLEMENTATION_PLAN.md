# BookVerse — Implementation Plan (IMPLEMENTATION_PLAN.md)

Based strictly on `BOOKVERSE_MASTER_SPEC.md` and adapted to the verified local hardware (i7-1355U, 13.55 GB RAM, Intel Iris Xe CPU-only, 22 GB free on `C:`, 212 GB free on `D:`).

## Architecture Strategy
- **Data Storage:** Raw Goodreads files remain untouched in workspace root. Heavy runtime state (`mongodb/`, `spark_tmp/`, `hf_cache/`) stored at `D:\BookVerseData\` (configurable via `.env`).
- **Big Data & ML Pipeline (`ml/`):**
  - Apache Spark 3.5.5 (PySpark, OpenJDK 11, Hadoop winutils) for explicit-schema ingestion, ID joining (`book_id_map.csv`, `user_id_map.csv`, `authors`, `genres`, `books`), deterministic cleaning, rating filtering (explicit 1–5 kept for ALS; zero/implicit tracked separately), deduplication, and partitioned Parquet export.
  - Progressive scaling profiles (`configs/profiles.yaml`):
    - `dev`: ~500k–600k explicit 1–5 interactions, coherent user/book k-core history, ~15k–25k books with rich metadata/descriptions -> fast full vertical slice + real evaluation + rich website catalogue.
    - `standard`: ~2M explicit 1–5 interactions (if RAM/runtime allow after `dev` passes) -> scaled model training, latency & scalability benchmark.
  - Leakage-safe split manifest (`ml/datasets/splits.py`):
    - Group books by `work_id` (fallback `book_id`) so editions of the same work never leak across warm/cold book splits.
    - Hold out ~15% of works as **cold books** (all their interactions removed from ALS training).
    - Hold out ~15% of users as **cold users** (all their interactions removed from ALS training; split their history into limited onboarding-equivalent **support** interactions vs **query** targets).
    - For warm users & warm books, withhold validation/test query interactions (never seen by ALS).
    - Automated leakage assertions verifying zero entity/interaction overlap.
  - Spark MLlib explicit ALS (`ml/als/train_als.py`): tune `rank` (32, 64), `regParam` (0.05, 0.1, 0.15), `maxIter` (10–15) on validation; persist Spark ALS model, user/item factors, RMSE, cold-start NaN coverage report.
  - NLP Representations (`ml/nlp/`):
    - Unified text builder (title, series, authors, genres, description, language, non-rating metadata; HTML/Unicode cleanup; deterministic truncation; title/author/genre fallback).
    - **TF-IDF** (unigrams/bigrams + `TruncatedSVD`, fit on training books only).
    - **Word2Vec** (`gensim`, trained on training book tokens, IDF/mean pooling, OOV handling).
    - **Sentence-BERT** (`sentence-transformers/all-MiniLM-L6-v2`, 384-d, CPU batched + resumable `.npy` checkpoints).
  - Mapping Models (`ml/mappings/`):
    - **Book Mapping** $f_{\text{item}}(x_i) \to q_i$: Ridge Regression vs PyTorch MLP (`384 -> 256 -> 128 -> rank`, GELU, dropout, weight decay, early stopping, linear output, optional ranking-aware cosine/MSE loss comparison).
    - **User Mapping** $f_{\text{user}}(z_u) \to p_u$: Ridge Regression vs PyTorch MLP trained from warm users' ALS factors using simulated onboarding features matching live website onboarding (rating-weighted pooled book embeddings, genre multi-hot/TF-IDF, author features, availability mask). Evaluate across onboarding richness regimes (genre-only, 1/3/5 books, combined).
  - Four-Scenario Scoring & Baselines (`ml/evaluation/`):
    - Warm/Warm (`p_u · q_i`), Warm/Cold (`p_u · f_item(x_i)`), Cold/Warm (`f_user(z_u) · q_i`), Cold/Cold (`f_user(z_u) · f_item(x_i)`).
    - Baselines: Global Popularity, Pure ALS (reporting NaN cold failures honestly), TF-IDF content, Word2Vec content, MiniLM content, Informatica-inspired ALS+NLP baseline.
    - Metrics: Recall@5/10/20, NDCG@5/10/20, Precision@10, HitRate@10, MRR, RMSE/MAE (where applicable), prediction/user/catalogue/cold-start coverage, zero-relevant-item reporting.
    - Latency benchmarks: MongoDB retrieval, user factor mapping, book embedding+factor inference, vectorized dot-product scoring, top-K, API & login-to-recommendation latency (mean/median/P95/P99).
- **MongoDB Feature Store (`backend/app/db/`):**
  - Real local MongoDB instance (`127.0.0.1:27017`, database `bookverse`), `dbPath` on `D:\BookVerseData\mongodb`.
  - Collections: `users`, `books`, `authors`, `genres`, `user_preferences`, `user_factors`, `book_embeddings`, `book_factors`, `ratings`, `reading_library`, `interaction_events`, `recommendation_cache`, `model_versions`, `ingestion_jobs`, `evaluation_runs`, `admin_audit_logs`.
  - Unique, compound, text/search, and TTL indexes. Zero default users/admins.
- **FastAPI Backend (`backend/`):**
  - Modular routers: `auth`, `users`, `preferences`, `recommendations`, `books`, `ratings`, `library`, `admin`, `health`.
  - Argon2id password hashing, JWT in HttpOnly cookie (with Bearer header fallback for API clients/tests), RBAC, rate limiting, CORS, CSRF-safe cookie config, Pydantic validation.
  - Real-time regularized least-squares fold-in `np.linalg.solve(Q^T Q + λI, Q^T r)` once user rates >= threshold warm books, clearly labeling factor source (`als_trained`, `preference_mapped`, `folded_in`, `fallback`).
  - Live new-book ingestion background jobs (`pending -> processing -> ready / failed`, retry support, metadata edits regenerate embedding & factor without ALS retraining).
  - Model version activation and compatibility check at startup.
- **React + TypeScript + Tailwind Frontend (`frontend/`):**
  - Vite, React Router, Lucide icons, Recharts (only real Profile stats).
  - Premium BookVerse design: dark navy/charcoal (`#101018`, `#191923`) + violet (`#7955DC`, `#A78BFA`), glassmorphism, gradients, plus fully crafted light theme with persistence.
  - Pages: Public Landing, Auth (Signup/Login), Onboarding, Authenticated Home (**Top matched new books** + **Explore existing books** toggle), Book Details, My Library, Profile, Protected Admin Dashboard.
  - No research dashboard, no cold-start simulator, no hardcoded recommendations, no fake ratings.
- **Verification & Docs:**
  - Unit + integration tests (`pytest`), E2E Playwright tests, Antigravity browser visual inspection (desktop, tablet, mobile; dark & light themes; screenshots in `reports/screenshots/`).
  - Comprehensive academic report (`docs/`), Mermaid architecture diagrams, Matplotlib/Seaborn evaluation charts generated from actual JSON outputs, and `README.md` with exact startup & demo commands.
