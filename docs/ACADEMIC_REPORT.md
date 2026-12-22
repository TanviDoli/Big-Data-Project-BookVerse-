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

## 3. Empirical Results & Verification
_Populated strictly from verified execution reports in `reports/` after training completes:_
- Dataset audit: see `reports/dataset_audit/`
- Evaluation metrics (all 4 scenarios & baselines): see `reports/evaluation/`
- Latency & scalability benchmarks: see `reports/latency/`
- Figures: see `reports/figures/`
- Browser screenshots: see `reports/screenshots/`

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
