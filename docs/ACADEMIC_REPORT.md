# BookVerse — Academic Report (BD-27)

**Title:** Cold-Start-Robust Hybrid ALS Recommendation with Content Embeddings in MongoDB  
**Dataset:** UCSD Book Graph (Goodreads) — 6 raw source files  
**Referenced Literature:** Omar, H. K., Frikha, M., & Jumaa, A. K. (2024), *"Improving Big Data Recommendation System Performance using NLP techniques with multi attributes"*, *Informatica*, Vol. 48, No. 5. DOI: [10.31449/inf.v48i5.5255](https://doi.org/10.31449/inf.v48i5.5255).

> **Note on academic scope & provenance:** No separate academic problem statement or PDF copy of the literature review was present inside the local workspace; bibliographic metadata above was verified via publisher search. The original literature review focuses on mitigating item cold-start (new books). BookVerse **extends** this formulation to **both** cold books *and* cold users by mapping onboarding preference representations into the exact same ALS latent factor space (see Proposed Scope Amendment below).

---

## 1. Proposed Scope Amendment (New-User Cold Start)
While the core problem statement centers on recommending newly introduced books (warm user × cold book), real-world deployment on a consumer web platform requires recommending books to newly registered accounts who have zero collaborative interaction history. Therefore, BookVerse generalizes the latent-space projection to two symmetric supervised mappings sharing one versioned ALS rank-$d$ coordinate system:

| User State | Book State | Prediction Score | Latent Vector Sources |
|---|---|---|---|
| **Warm** | **Warm** | $\hat{r}_{ui} = p_u^\top q_i$ | Spark ALS $p_u$, Spark ALS $q_i$ |
| **Warm** | **Cold (New Book)** | $\hat{r}_{ui} = p_u^\top f_{\text{item}}(x_i)$ | Spark ALS $p_u$, mapped NLP $f_{\text{item}}(x_i)$ |
| **Cold (New User)** | **Warm** | $\hat{r}_{ui} = f_{\text{user}}(z_u)^\top q_i$ | Mapped onboarding $f_{\text{user}}(z_u)$, Spark ALS $q_i$ |
| **Cold (New User)** | **Cold (New Book)** | $\hat{r}_{ui} = f_{\text{user}}(z_u)^\top f_{\text{item}}(x_i)$ | Mapped onboarding $f_{\text{user}}(z_u)$, mapped NLP $f_{\text{item}}(x_i)$ |

Furthermore, once a website user records $\ge 5$ explicit ratings on warm ALS books, the live backend updates their vector using validated **regularized least-squares fold-in**:
$$p_u = (Q^\top Q + \lambda I)^{-1} Q^\top r$$
solved numerically via `np.linalg.solve(Q^T Q + λI, Q^T r)` (never an explicit matrix inverse). Offline evaluation strictly distinguishes `f_user` preference mapping from RLS fold-in and from Spark-trained warm factors.

---

## 2. System Architecture

```mermaid
flowchart LR
    subgraph Raw["Immutable Goodreads Raw Files"]
        A1["goodreads_interactions.csv (4.0 GB)"]
        A2["goodreads_books.json (8.6 GB)"]
        A3["authors / genres / ID maps"]
    end

    subgraph Spark["Apache Spark 3.5.5 (PySpark)"]
        B1["Explicit-Schema Ingestion & ID Join"]
        B2["Cleaning, Dedup & k-Core Filtering"]
        B3["Work-Grouped Leakage-Safe Splits"]
        B4["Spark MLlib Explicit ALS (rank d)"]
    end

    subgraph NLP["NLP & Supervised Mappers"]
        C1["TF-IDF + SVD"]
        C2["Word2Vec (IDF pool)"]
        C3["Sentence-BERT MiniLM (384-d)"]
        C4["Item Mapper f_item (Ridge / MLP)"]
        C5["User Mapper f_user (Ridge / MLP)"]
    end

    subgraph Store["MongoDB 8.0 Feature Store (16 collections)"]
        D1["books, authors, genres"]
        D2["book_embeddings & book_factors"]
        D3["users, user_preferences, user_factors"]
        D4["ratings, reading_library, ingestion_jobs"]
    end

    subgraph Web["Full-Stack Application"]
        E1["FastAPI + Argon2id + HttpOnly JWT"]
        E2["React + TypeScript + Tailwind UI"]
    end

    Raw --> B1 --> B2 --> B3 --> B4
    B2 --> C1 & C2 & C3
    B4 --> C4 & C5
    C1 & C2 & C3 --> C4 & C5
    C4 & C5 --> D2
    B4 --> D2
    B2 --> D1
    Store <--> E1 <--> E2
```

---

## 3. Empirical Results & Verification (`dev` Profile — 688,064 Explicit Ratings, 20,000 Books)

### Dataset Audit (`reports/dataset_audit/audit_dev.json`)
- **Scanned:** `2,500,000` interactions (`1,316,141` zero-rating implicit excluded from explicit ALS; `1,183,859` explicit 1–5 ratings).
- **Cleaned k-Core Subset:** `688,064` explicit ratings, `4,843` users, `20,000` books (`18,929` unique `work_id`s), `8,598` authors, `99.2896%` sparsity.
- **Metadata Completeness:** `97.25%` with descriptions ($\ge 20$ chars), `68.99%` with valid non-placeholder covers, `100%` with genres/authors.

### Spark MLlib Explicit ALS & Mapping Selection
- **Spark ALS (`ml/als/train_als.py`):** Grid search over `rank ∈ {32, 64}` × `regParam ∈ {0.05, 0.1, 0.15}` (mean-centered ratings `μ = 3.9558`). Selected **`rank = 64, regParam = 0.1`** (`val_RMSE = 0.8563`, `val_MAE = 0.6738`).
- **Pure ALS Cold-Start Audit:** `0.00%` coverage (`44,813` NaN failures on `warm_cold_val`, `38,998` NaN failures on `cold_warm_val`).
- **Item Mapper (`f_item`):** Selected **`tfidf_svd (256-d) + MLP (MSE)`** (`val_MSE = 0.0237`, `cos = 0.3325`, `WC_val NDCG@10 = 0.0671`) over Ridge (`0.0511`), Word2Vec+MLP (`0.0571`), and MiniLM+MLP (`0.0220`).
- **User Mapper (`f_user`):** Selected **`Ridge (alpha=1000.0)`** (`val_MSE = 0.0256`, `cos = 0.3067`, `CW5_val NDCG@10 = 0.0504`) over MLP (`0.0395`).

### Four-Scenario Untouched Test Results (`reports/evaluation/eval_dev.md`)
| Scenario | Model | Recall@10 | NDCG@10 | HitRate@10 | Coverage |
|---|---|---:|---:|---:|---:|
| `warm_warm` | `bookverse_hybrid` (ALS) | 0.0044 | 0.0035 | 2.31% | 100.00% |
| `warm_cold` | `pure_als` | 0.0000 | 0.0000 | 0.00% | 0.00% |
| `warm_cold` | `bookverse_hybrid` (`p_u · f_item`) | 0.0279 | 0.0326 | 15.48% | 100.00% |
| `cold_warm` | `pure_als` | 0.0000 | 0.0000 | 0.00% | 0.00% |
| `cold_warm` | `bookverse_hybrid` (`f_user · q_i`) | 0.0087 | 0.0488 | 28.10% | 100.00% |
| `cold_cold` | `pure_als` | 0.0000 | 0.0000 | 0.00% | 0.00% |
| `cold_cold` | `bookverse_hybrid` (`f_user · f_item`) | 0.0152 | 0.0176 | 9.56% | 100.00% |

### Latency & Scalability (`reports/latency/latency_dev.md`)
- **Vectorized Scoring + Top-20:** `0.046 ms` (1k books) → `0.101 ms` (5k) → `0.185 ms` (10k) → `0.225 ms` (20k books, P95 `0.309 ms`).
- **New-Book Embed + `f_item` (CPU):** `14.35 ms` mean (`P95 = 15.65 ms`).
- **User Preference `f_user` (CPU):** `0.27 ms` mean (`P95 = 0.32 ms`).
- **MongoDB Bulk Fetch (`3,002` new-book factors):** `32.74 ms` mean (`P95 = 36.59 ms`).
- **Evaluation Figures:** `reports/figures/scenario_comparison_dev.png`, `reports/figures/cold_user_regimes_dev.png`.

---

## 4. MongoDB Operational Schema & Example Queries
Database: `bookverse` (16 collections: `users`, `books`, `authors`, `genres`, `user_preferences`, `user_factors`, `book_embeddings`, `book_factors`, `ratings`, `reading_library`, `interaction_events`, `recommendation_cache`, `model_versions`, `ingestion_jobs`, `evaluation_runs`, `admin_audit_logs`).

Example aggregation (reading status breakdown for a user):
```js
db.reading_library.aggregate([
  { $match: { user_id: "<user_id>" } },
  { $group: { _id: "$status", count: { $sum: 1 } } }
]);
```

Example indexed feature retrieval for new-book scoring:
```js
db.book_factors.find(
  { model_version: "<active_version>", catalogue_type: "new", validation_status: "valid" },
  { _id: 0, book_id: 1, vector: 1 }
);
```

---

## 5. Known Limitations & Hardware Constraints
- **No NVIDIA CUDA GPU detected:** Trained on Intel Core i7-1355U (10c/12t), 13.55 GB RAM, Intel Iris Xe Graphics using CPU PyTorch fallback.
- **No reliable timestamps in `goodreads_interactions.csv`:** Used deterministic work-grouped cold-book splits and user-stratified splits instead of chronological splits.
- **Relative match scaling:** Raw ALS inner products are unbounded; displayed percentages use monotonic percentile scaling strictly for UX readability and are never interpreted as calibrated probabilities.
