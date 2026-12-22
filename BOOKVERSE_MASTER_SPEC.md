# BookVerse — BD-27 Antigravity master specification

## 1. Autonomous execution
Act as lead Big Data, NLP, ML, full-stack, database, UI/UX and QA engineer. Implement, train, integrate, test and document the real system, not just a plan or scaffold. Inspect the workspace and original problem statement and literature review first. Use Antigravity terminal, editor and browser capabilities. Make routine engineering decisions independently, respecting permissions and security boundaries. Ask only for genuine blockers. Use available automatic model selection if supported. Never fabricate metrics, scores, tests or completion. Keep raw data immutable and secrets private. No paid APIs or cloud services required.

Create AGENTS.md, PROJECT_STATUS.md, IMPLEMENTATION_PLAN.md, REQUIREMENTS_TRACEABILITY.md and EXPERIMENT_LOG.md. Record verified milestones, commands, configurations, process IDs, checkpoints, artifacts, failures and exact next steps. Run long jobs with persistent logs and resumable checkpoints; verify exit codes and outputs. Avoid duplicate jobs and concurrent memory-heavy Spark/GPU workloads. Commit verified milestones locally if Git is available; exclude data, secrets and large artifacts. Continue through phases until mandatory acceptance or an unavoidable blocker. Do not claim background execution unless a real process exists.

## 2. Academic scope
Project title: Cold-Start-Robust Hybrid ALS Recommendation with Content Embeddings in MongoDB. Original referenced paper: Big Data Book Recommendation System Using NLP and Alternating Least Squares (ALS) in Apache Spark, Informatica 2024. Problem statement notes replacement: Improving Big Data Recommendation System Performance using NLP techniques with multi attributes, Informatica 2024, https://doi.org/10.31449/inf.v48i5.5255. Inspect accessible paper and supplied documents; document actual methodology and any reproduction limitations. Implement a comparable ALS+NLP baseline if exact reproduction is impossible. Never invent paper claims. Original problem statement takes priority; literature review focuses on new books, so document extension to new users separately.

Mandatory: actual Apache Spark preprocessing, Spark MLlib ALS, NLP content embeddings, embedding-to-factor mapping for both users and books, MongoDB feature store, four-scenario cold-start evaluation, Recall@K, NDCG@K and latency. Demonstrate Spark and MongoDB concepts. Goodreads is the selected primary dataset; Amazon Books and MovieLens are alternatives, not automatic downloads.

## 3. Four scenarios
| User | Book | Score |
|---|---|---|
| Warm | Warm | p_u dot q_i (actual ALS factors) |
| Warm | Cold | p_u dot f_item(x_i) |
| Cold | Warm | f_user(z_u) dot q_i |
| Cold | Cold | f_user(z_u) dot f_item(x_i) |

x_i is NLP book embedding; z_u is preference representation. Train supervised mappings to the same ALS latent space. All factors must share dimension and model version. Never compare raw NLP embeddings to ALS factors. No random or manually assigned scores. Popularity and genre similarity are baselines or explicitly labeled fallbacks only.

## 4. Environment and resources
Expected Lenovo LOQ, reported Ryzen 7235HS, 24 GB RAM, RTX 3050 Laptop GPU 6 GB VRAM; actual machine may differ. Audit OS, CPU, cores, RAM, disk, GPU, driver, Python, Java, Node, Git, Docker, WSL and MongoDB. Choose compatible Python 3.11/3.12, Java and PySpark versions. Prefer WSL2 if native Windows Spark is problematic and available. Verify actual PyTorch CUDA tensor operations, not just nvidia-smi. Spark ALS uses CPU/RAM; GPU for transformers and MLP. CPU fallback documented. Avoid unnecessary reinstalls. Record dependency versions and setup commands.

## 5. Data sources and preprocessing
Locate six downloaded files recursively or via configured path:
- goodreads_books.json.gz
- goodreads_interactions.csv
- book_id_map.csv
- user_id_map.csv
- goodreads_book_authors.json.gz
- goodreads_book_genres_initial.json.gz

Verify names, schemas, sizes, counts and official ID mapping conventions. Never assume interaction IDs equal metadata IDs. Audit missing values, duplicates, malformed records, ratings, sparsity, user activity, book popularity, language, description and metadata completeness. Use canonical IDs distinguishing Goodreads IDs and website IDs. Join authors/genres correctly. Inspect work IDs and editions. Verify zero-rating semantics; use valid explicit 1–5 ratings for explicit ALS, keep other interactions separate. Use Spark DataFrames and partitioned Parquet, explicit schemas, deterministic cleaning. Do not load full interactions into Pandas. Generate actual audit report.

Profiles: smoke 50–100k interactions; development 0.5–1M; standard 2–5M; large 10–20M; full only if feasible. Targets adjustable. Sample coherent user-item histories, preserve sparsity, document minimum interaction filters. Tune driver memory, workers, shuffle, caching, batching and disk use. Build real vertical slice first, then scale. Record actual counts, runtime and resources. Checkpoint preprocessing and embeddings.

## 6. Leakage-safe evaluation
Create train, validation and untouched test manifests. Hold out cold book IDs (prefer grouping editions by work) and all their interactions from ALS training. Hold out cold users and all their interactions from ALS training. Use limited onboarding-equivalent support interactions for cold users, separate from query targets. Never use held-out ratings, rating-derived features or target preferences as inputs. For cold/cold both entities absent from ALS training. Warm/warm query interactions also withheld. Use chronological splits if reliable timestamps exist; otherwise deterministic grouped splits and document limitation. Fit trainable transformations only on training data. Tune only on validation. Keep final test untouched until model selection. Use identical candidate sets and relevance definitions for comparisons; document sampled versus full catalogue evaluation. Automated leakage checks required. Report coverage and users with no relevant targets; do not silently drop cold failures.

## 7. ALS
Train actual Spark MLlib explicit-feedback ALS. Configurable rank (start 32/64/128), regularization, iterations, blocks, seed, cold-start strategy. Resource-aware validation search. Persist Spark model, user/item factors, rank, training configuration, dataset/split version and metrics. Demonstrate missing predictions for unseen entities; report coverage rather than silently dropping NaNs. One shared versioned latent space for both mappings.

## 8. NLP
Build content from title, description, genres, authors, series, language and appropriate non-rating metadata. Do not depend on unavailable review text. Unicode normalization, HTML removal, whitespace cleanup, missing-text handling, tokenization, optional language filtering. Stopwords/lemmatization where useful for traditional NLP; preserve natural sentences for transformers. Deterministic truncation or chunk/pool for long descriptions. Fallback to title/author/genre when description missing.

Mandatory implementation candidates (selected engineering choices, not specific architectures mandated by the problem statement):
- TF-IDF: unigrams/bigrams, sparse features, optional TruncatedSVD; fit training text only, persist vectorizer.
- Word2Vec: train on training book text, documented document pooling and OOV handling; persist model.
- Sentence-BERT sentence-transformers/all-MiniLM-L6-v2 (384 dimensions): batched GPU inference, eval/inference mode, safe mixed precision, adaptive batch size on OOM, cached resumable embeddings.
- Optional all-mpnet-base-v2 (768 dimensions) on manageable subset after mandatory completion.
Select using downstream validation, runtime and resource efficiency.

## 9. Book mapping
Train Ridge Regression and MLP on warm book embeddings paired with actual ALS item factors. Example MiniLM MLP 384 -> 256 -> 128 -> ALS rank; configurable hidden layers, GELU/ReLU, dropout, weight decay, early stopping, linear output, checkpoints. Compare factor MSE, cosine, norm distributions and downstream Recall/NDCG; prioritize downstream validation. Optional ranking-aware loss after baseline. For new books generate embedding, predict factor, validate finite dimensions/version, persist to MongoDB, make eligible without ALS retraining.

## 10. User mapping and updates
Train separate Ridge and MLP using existing training users' actual ALS factors as targets and limited simulated onboarding support as inputs. Features may include rating-weighted pooled book embeddings, genre/author vectors, free-text interest embedding and availability masks. Ensure training features match actual onboarding conditions; evaluate genre-only, favorite books, 1/3/5 ratings and combined preferences where practical. Require usable preferences or explicitly nonpersonalized fallback.

Registered website users are not automatically warm ALS users. Track factor source: trained ALS, preference-mapped, folded-in collaborative, fallback. Update on preference/rating changes. Implement validated regularized least-squares fold-in using fixed warm item factors: solve(Q^T Q + lambda I, Q^T r), not explicit inverse. Switch only after sufficient genuine ratings, threshold validated. Distinguish fold-in from actual Spark-trained user factors. Optional offline retraining incorporates website interactions; regenerate both mappings and dependent factors if latent space changes. Never mix model versions.

## 11. Recommendation serving
At signup/onboarding completion and every login, authenticate, retrieve/update current user's factor, retrieve eligible new-book factors, calculate dot products, rank descending, display top-K automatically. Explore existing books uses same user factor with actual ALS item factors. Support search, genre/author/rating filters, pagination, refresh, completed-book exclusion as appropriate. Vectorized NumPy/chunked scoring or validated retrieval index. Version-aware caching with invalidation on preferences, ratings, book ingestion and model activation. No full training during login. Raw ALS scores are not probabilities; if showing percentages use documented monotonic relative normalization or validated calibration, never fake confidence.

## 12. New-book catalogue
Automatic: reserve real Goodreads books absent from ALS training, generate content-derived factors, label new-to-model, do not expose withheld historical ratings or claim never rated in reality. Keep actual website ratings separate. Manual: admin enters title, author, genres, description, optional cover URL, ISBN, year, language, series. Actual embedding and factor generation, persistent pending/processing/ready/failed jobs, retry and errors. Only ready validated books eligible. No ALS retraining for additions. Metadata edits regenerate affected features.

## 13. MongoDB
Mandatory real local MongoDB feature store, not SQLite/JSON replacement. Docker Compose if appropriate. Collections: users, books, authors, genres, user_preferences, user_factors, book_embeddings, book_factors, ratings, reading_library, interaction_events, recommendation_cache, model_versions, ingestion_jobs, evaluation_runs, admin_audit_logs. Practical schemas, references, avoid unbounded arrays. Store actual embeddings/factors with entity ID, dimensions, source, ALS/embedding/mapping versions, timestamps and validation status. Efficient numeric representation, bulk idempotent writes. Unique email and canonical book IDs; compound user/book rating and entity/version indexes, catalogue/search indexes and TTL caches where useful. Recommendation service must actually retrieve features from MongoDB. Document CRUD, indexes, aggregation, retrieval and example queries.

## 14. Backend and security
Python FastAPI, Pydantic, OpenAPI, modular auth/users/preferences/books/ratings/library/recommendations/model serving/feature store/admin/jobs/health/config. Persistent ingestion jobs; avoid blocking requests with expensive inference. Structured errors. API routes (adapt names as needed): auth/signup, login, logout, me; users/me GET/PATCH; preferences/me GET/PUT and onboarding POST; recommendations/new, existing, refresh; books list/detail/similar/explanation; ratings create/update/history; library list/add/update/remove; admin stats/books CRUD/jobs/retry/models/status; health/ready.

Zero default registered users or admins. Historical Goodreads users are research entities, not website accounts. No hardcoded credentials or auto login. Secure signup/login/logout, unique email, password validation, Argon2id, secure sessions or JWT, HTTP-only cookies where appropriate, expiry, RBAC, auth rate limits, input validation, CORS and CSRF as applicable. Environment secrets and .env.example, no secrets in Git. Admin promotion only via explicit documented local command for an already registered account; never auto-promote first user. Backend and frontend enforce admin access and private user data isolation.

## 15. Frontend design
React + TypeScript + Vite + Tailwind + React Router + Lucide; Recharts only for real profile statistics. Premium BookVerse consumer design, dark navy/charcoal, violet accents, subtle glassmorphism, gradients, rounded cards, clean covers, restrained animations. Suggested colors #101018, #191923, #7955DC, #A78BFA. Fully designed light theme. Responsive desktop/tablet/mobile, accessible controls, keyboard navigation, consistent spacing, loading skeletons, empty/error states, toasts, form validation, theme persistence. Real API data and actual covers where available/permitted, clean missing-image fallback. No hardcoded production recommendations.

### Public landing
Logo left; Sign up and Log in top right; theme toggle. Hero: Your next favourite book hasn't been discovered yet. Explain discovery of books new to the recommendation model. CTA Find my next read opens signup. Attractive real book covers. No authenticated recommendations before login, no research metrics.

### Authentication and onboarding
Signup name/email/password/confirm; login email/password. New accounts complete onboarding: favorite genres (manageable minimum), optional authors, familiar books and ratings, optional natural-language interests. Real catalogue choices. Persist preferences and generate factor; redirect directly to new-book homepage. Existing accounts log in directly to new-book homepage if onboarding complete.

### Authenticated Home
Navigation Home, My Library, Profile, Admin (authorized only), theme and logout. Welcome section and default heading **Top matched new books**. Automatically rank new-to-model books for current user. Small compass icon/button **Explore existing books** at top right of recommendation section. Cards show cover, title, author, genre, relative match if valid, new status, save icon. No fake stars or withheld ratings. Pagination/load more. Explore switches to warm books with historical rating information and personalized scores, search/filter/sort, switch back without login. Different preferences must produce genuinely different rankings.

### Book details
Cover, title, author, description, genres, publication metadata, historical ratings only where appropriate, website ratings, match, save, reading status, rating control, similar books and grounded recommendation explanation. Content-based supporting explanations must not falsely claim causal attribution of ALS score.

### My Library
Saved, want to read, currently reading, completed. Add/remove, status updates, ratings and history, reading summaries. Private per-user MongoDB persistence. Do not treat views as positive explicit ratings.

### Profile
Name/email/account, favorite genres/authors, editable preferences, real reading/library statistics, rating history, theme/security settings. Preference changes trigger recalculation. No invented percentages. Secure password change where practical.

### Admin
Authorized only. Actual registered user/catalogue/new/existing/rating counts, ingestion status, active model and system health. Search/add/edit/disable books, safe deletion policy, retry jobs, basic user management, audit logs. Real ingestion progress and regenerated features on metadata edits. No passwords or hashes exposed.

No research dashboard, separate cold-start simulator or public evaluation dashboard. Academic evaluation remains in scripts and reports.

## 16. Evaluation and optimization
Compare popularity, pure ALS, TF-IDF content, Word2Vec content, Sentence-BERT content, documented ALS+NLP baseline, Ridge mapping, MLP mapping and selected hybrid. Evaluate all four scenarios separately with consistent candidates and relevance (e.g. rating >=4). Recall@5/10/20, NDCG@5/10/20 mandatory; precision, hit rate, MRR, RMSE/MAE where comparable; prediction/user/catalogue/cold-start coverage. Explicitly report missing predictions and no-relevant-item handling. Multiple seeds or confidence intervals where feasible; no unsupported significance claims. Tune ALS rank/reg/iterations, text composition, mapping architecture and regularization, preference representation and dataset size on validation only. Improve after working vertical slice; optional experiments never block mandatory completion.

Measure MongoDB retrieval, user factor, book embedding/factor, ingestion, scoring, top-K, API and login-to-recommendation latency. Mean/median/P95/P99 when justified, sample counts, hardware, catalogue size, cold/warm cache, CPU/RAM/GPU usage. Multiple catalogue sizes where practical. Real reports and charts only.

## 17. Reproducibility and structure
Use frontend/, backend/, ml/{preprocessing,datasets,nlp,als,mappings,evaluation,serving,experiments}/, data/{raw,processed,splits,features}/, artifacts/{als,embeddings,mappings,manifests}/, reports/{dataset_audit,evaluation,latency,figures,screenshots}/, scripts/, tests/, docs/, configs/, README.md, docker-compose.yml, .env.example, .gitignore and tracking files. Adapt as needed. Persist artifacts and manifests with dataset/split/ALS/embedding/mapping/schema versions, rank, seed, config, date and metrics. Validate compatibility at startup; safe atomic activation and retain previous valid version. Load artifacts without retraining; actionable errors if missing.

## 18. Execution phases
1. Workspace/documents/environment audit and tracking.
2. Spark data audit, cleaning, ID joins and Parquet.
3. Leakage-safe splits and evaluation framework.
4. ALS training and extraction.
5. NLP TF-IDF, Word2Vec, MiniLM.
6. Item Ridge/MLP mapping.
7. User Ridge/MLP mapping.
8. Four-scenario scoring and comparisons.
9. MongoDB schema, indexes and feature import.
10. FastAPI auth/preferences/recommendations/library/profile.
11. Admin and real ingestion.
12. Complete frontend.
13. Integration and working real-data vertical slice.
14. Larger-scale training and optimization.
15. Final evaluation, latency and reports.
16. Browser verification, tests, documentation and acceptance.

## 19. Testing and browser verification
Unit: IDs, ratings, cleaning, splits/leakage, NLP, dimensions, factor versions, scoring/top-K/normalization, preference aggregation/fold-in, auth/RBAC/cache invalidation. Integration: real-data small Spark training, factors, MongoDB reads/writes, model loading, APIs, auth/onboarding, ratings/preferences/library, admin and ingestion. E2E Playwright: public landing, zero production default accounts, signup/onboarding, automatic new recommendations, Explore and back, different preferences yield different rankings, details, save/status/rating persistence, logout/login, preference refresh, unauthorized admin denial, explicit promotion, actual new factor and eligibility, restart persistence, both themes and responsive layouts. Isolated test databases; synthetic fixtures only for tests, never production or research metrics.

Use Antigravity browser to inspect actual running pages, desktop/tablet/mobile. Capture screenshots in reports/screenshots without secrets. Check overflow, spacing, covers, contrast, forms, navigation, loading/error states, console and network errors. Fix and retest. Do not claim visual verification without rendering.

## 20. Demonstration and documentation
Natural demo: register new user, onboarding, new/new recommendations, Explore cold-user/warm-book, rate sufficient warm books, validated fold-in, compare both catalogues, register different preferences, promote explicit admin, add real new book and verify eligibility without retraining. Offline evaluation independently proves all four strict scenarios; fold-in is not identical to Spark-trained warm factor.

Document abstract, problem/objectives, existing limitations, proposed methodology, architecture/data flow, dataset audit, Spark ALS, NLP models, Ridge/MLP, four equations, MongoDB schema/queries, backend/frontend, evaluation/latency/scalability, actual results, limitations/future work. Editable Mermaid diagrams and charts from actual outputs. Verify references; do not rewrite original academic documents silently. Provide proposed amendment for new-user scope.

Provide verified commands for setup, MongoDB, preprocessing, smoke/standard/large training, embeddings, mappings, evaluation, feature import, backend/frontend, admin promotion, tests and one convenient local startup script. Troubleshoot Java/Spark/Python/CUDA/VRAM/MongoDB/Docker/WSL/Node/ports/storage/missing artifacts.

## 21. Acceptance and final report
Mandatory academic acceptance: actual Spark preprocessing/ALS, TF-IDF/Word2Vec/MiniLM, both mappings with Ridge/MLP comparisons, all four scenarios implemented/evaluated, real MongoDB feature retrieval, Recall/NDCG/latency/coverage, leakage checks and actual reports. Website acceptance: public signup/login top right, zero default accounts, onboarding, default new-book ranking, Explore existing rated books, real personalization, details/explanations, library/profile/admin, actual new ingestion, persistence, updates, responsive dark/light, no research dashboard/simulator/fake scores. Engineering acceptance: services start, artifacts compatible, critical tests pass, browser verification, startup instructions verified, raw data preserved, secrets excluded, resumability.

Report actual dataset sizes, hardware, trained/selected models, metrics by scenario and baseline, latency, tests, screenshots, limitations, exact launch/demo commands, traceability status and artifact/report paths. Explicitly report any blockers or unmet requirements. Start immediately; do not stop at planning.
