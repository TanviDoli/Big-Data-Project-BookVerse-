"""NLP multi-attribute text embedding pipeline: TF-IDF + SVD, Word2Vec, Sentence-BERT MiniLM.

Strictly leakage-safe:
- TF-IDF vectorizer, TruncatedSVD, and Word2Vec are fit ONLY on warm training books.
- Cold books are transformed using the frozen fitted models.
- Sentence-BERT (`all-MiniLM-L6-v2`, 384-d) runs in resumable CPU batches with checkpointing.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from ml.config import get_artifacts_dir, get_data_dir, get_splits_dir, load_config
from ml.nlp.text_prep import build_book_document, tokenize_for_traditional


def _load_book_texts(profile: str, max_chars: int) -> pd.DataFrame:
    data_dir = get_data_dir(profile)
    splits_dir = get_splits_dir(profile)
    books = pd.read_parquet(data_dir / "books.parquet")
    roles = pd.read_parquet(splits_dir / "book_roles.parquet", columns=["book_id", "split_role"])
    books["book_id"] = books["book_id"].astype(str)
    roles["book_id"] = roles["book_id"].astype(str)
    df = books.merge(roles, on="book_id", how="inner").sort_values("book_id").reset_index(drop=True)

    docs = []
    for row in df.itertuples(index=False):
        authors = list(row.author_names) if row.author_names is not None else []
        genres = list(row.genre_names) if row.genre_names is not None else []
        series = list(row.series) if row.series is not None else []
        docs.append(
            build_book_document(
                title=row.title or "",
                authors=authors,
                genres=genres,
                description=row.description or "",
                series=series,
                language_code=row.language_code or "",
                publisher=row.publisher or "",
                max_chars=max_chars,
            )
        )
    df["nlp_text"] = docs
    return df


def _build_tfidf(df: pd.DataFrame, train_mask: np.ndarray, art_dir: Path, ncfg: dict, force: bool) -> dict:
    out_emb = art_dir / "tfidf_svd_embeddings.npy"
    out_vec = art_dir / "tfidf_vectorizer.joblib"
    out_svd = art_dir / "tfidf_svd.joblib"
    if out_emb.exists() and out_vec.exists() and out_svd.exists() and not force:
        emb = np.load(out_emb)
        print(f"[nlp:tfidf] Loaded cached {emb.shape}")
        return {"dim": int(emb.shape[1]), "cached": True}

    t0 = time.time()
    max_feat = int(ncfg["tfidf_max_features"])
    svd_dim = int(ncfg["tfidf_svd_dim"])

    vec = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=max_feat,
        min_df=2,
        sublinear_tf=True,
        stop_words="english",
        dtype=np.float32,
    )
    train_texts = df.loc[train_mask, "nlp_text"].tolist()
    X_train_sparse = vec.fit_transform(train_texts)
    X_all_sparse = vec.transform(df["nlp_text"].tolist())

    actual_svd_dim = min(svd_dim, X_train_sparse.shape[1] - 1, X_train_sparse.shape[0] - 1)
    svd = TruncatedSVD(n_components=actual_svd_dim, random_state=42)
    svd.fit(X_train_sparse)
    X_svd = svd.transform(X_all_sparse).astype(np.float32)
    X_svd = normalize(X_svd, norm="l2").astype(np.float32)

    joblib.dump(vec, out_vec)
    joblib.dump(svd, out_svd)
    np.save(out_emb, X_svd)
    # Save explained variance ratio
    evr = float(svd.explained_variance_ratio_.sum())
    rt = round(time.time() - t0, 2)
    print(f"[nlp:tfidf] Built {X_svd.shape}, vocab={len(vec.vocabulary_):,}, SVD EVR={evr:.3f} ({rt}s)")
    return {"dim": int(X_svd.shape[1]), "vocab_size": len(vec.vocabulary_), "explained_variance": round(evr, 4), "runtime_seconds": rt}


def _build_word2vec(df: pd.DataFrame, train_mask: np.ndarray, art_dir: Path, ncfg: dict, force: bool) -> dict:
    out_emb = art_dir / "word2vec_embeddings.npy"
    out_model = art_dir / "word2vec.model"
    out_idf = art_dir / "word2vec_idf.joblib"
    if out_emb.exists() and out_model.exists() and not force:
        emb = np.load(out_emb)
        print(f"[nlp:word2vec] Loaded cached {emb.shape}")
        return {"dim": int(emb.shape[1]), "cached": True}

    t0 = time.time()
    dim = int(ncfg["word2vec_dim"])
    epochs = int(ncfg["word2vec_epochs"])

    all_tokens = [tokenize_for_traditional(t) for t in df["nlp_text"].tolist()]
    train_tokens = [toks for toks, m in zip(all_tokens, train_mask) if m and len(toks) > 0]

    # Compute document frequency on training books ONLY for IDF-weighted pooling
    doc_freq: dict[str, int] = {}
    n_train_docs = len(train_tokens)
    for toks in train_tokens:
        for tok in set(toks):
            doc_freq[tok] = doc_freq.get(tok, 0) + 1
    idf_map = {tok: float(np.log((n_train_docs + 1.0) / (df_cnt + 1.0)) + 1.0) for tok, df_cnt in doc_freq.items()}

    w2v = Word2Vec(
        sentences=train_tokens,
        vector_size=dim,
        window=6,
        min_count=2,
        workers=4,
        sg=1,
        epochs=epochs,
        seed=42,
    )

    mat = np.zeros((len(all_tokens), dim), dtype=np.float32)
    oov_docs = 0
    for idx, toks in enumerate(all_tokens):
        vecs = []
        weights = []
        for tok in toks:
            if tok in w2v.wv:
                vecs.append(w2v.wv[tok])
                weights.append(idf_map.get(tok, 1.0))
        if vecs:
            w = np.asarray(weights, dtype=np.float32)[:, None]
            mat[idx] = (np.asarray(vecs, dtype=np.float32) * w).sum(axis=0) / max(1e-8, w.sum())
        else:
            oov_docs += 1
    mat = normalize(mat, norm="l2").astype(np.float32)

    w2v.save(str(out_model))
    joblib.dump(idf_map, out_idf)
    np.save(out_emb, mat)
    rt = round(time.time() - t0, 2)
    print(f"[nlp:word2vec] Built {mat.shape}, vocab={len(w2v.wv):,}, OOV docs={oov_docs} ({rt}s)")
    return {"dim": dim, "vocab_size": len(w2v.wv), "oov_docs": oov_docs, "runtime_seconds": rt}


def _build_minilm(df: pd.DataFrame, art_dir: Path, ncfg: dict, force: bool) -> dict:
    out_emb = art_dir / "minilm_embeddings.npy"
    ckpt_emb = art_dir / "_minilm_checkpoint.npy"
    ckpt_meta = art_dir / "_minilm_checkpoint.json"
    model_name = ncfg["minilm_model"]
    batch_size = int(ncfg["minilm_batch_size"])
    expected_dim = int(ncfg["minilm_dim"])

    if out_emb.exists() and not force:
        emb = np.load(out_emb)
        if emb.shape[0] == len(df):
            print(f"[nlp:minilm] Loaded cached {emb.shape}")
            return {"dim": int(emb.shape[1]), "model": model_name, "cached": True}

    hf_home = os.getenv("HF_HOME", "D:/BookVerseData/hf_cache")
    Path(hf_home).mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = hf_home
    os.environ["TRANSFORMERS_CACHE"] = hf_home

    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[nlp:minilm] Loading {model_name} on device={device}, batch_size={batch_size}, n_books={len(df):,}")
    model = SentenceTransformer(model_name, device=device)
    model.eval()

    texts = df["nlp_text"].tolist()
    n = len(texts)
    start_idx = 0
    if ckpt_emb.exists() and ckpt_meta.exists() and not force:
        meta = json.loads(ckpt_meta.read_text(encoding="utf-8"))
        if meta.get("total") == n and meta.get("model") == model_name:
            arr = np.load(ckpt_emb)
            start_idx = int(meta.get("done", 0))
            print(f"[nlp:minilm] Resuming from checkpoint {start_idx:,}/{n:,}")
        else:
            arr = np.zeros((n, expected_dim), dtype=np.float32)
    else:
        arr = np.zeros((n, expected_dim), dtype=np.float32)

    t0 = time.time()
    chunk = max(batch_size * 8, 512)
    for i in range(start_idx, n, chunk):
        j = min(n, i + chunk)
        with torch.inference_mode():
            emb = model.encode(
                texts[i:j],
                batch_size=batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            ).astype(np.float32)
        arr[i:j] = emb
        np.save(ckpt_emb, arr)
        ckpt_meta.write_text(json.dumps({"model": model_name, "total": n, "done": j}), encoding="utf-8")
        elapsed = time.time() - t0
        done_since = j - start_idx
        rate = done_since / max(0.01, elapsed)
        eta = (n - j) / max(0.01, rate)
        print(f"[nlp:minilm] Encoded {j:,}/{n:,} ({100.0*j/n:.1f}%) | {rate:.1f} books/s | ETA {eta:.1f}s")

    assert np.isfinite(arr).all(), "Non-finite values in MiniLM embeddings!"
    np.save(out_emb, arr)
    if ckpt_emb.exists():
        ckpt_emb.unlink()
    if ckpt_meta.exists():
        ckpt_meta.unlink()
    rt = round(time.time() - t0, 2)
    return {"dim": int(arr.shape[1]), "model": model_name, "device": device, "runtime_seconds": rt}


def build_embeddings(profile: str, skip_minilm: bool = False, force: bool = False) -> dict:
    t0 = time.time()
    cfg = load_config()
    ncfg = cfg["nlp"]
    art_dir = get_artifacts_dir(profile) / "embeddings"
    art_dir.mkdir(parents=True, exist_ok=True)

    df = _load_book_texts(profile, max_chars=int(ncfg["max_text_chars"]))
    train_mask = (df["split_role"] == "warm").to_numpy()
    print(f"[nlp:{profile}] Loaded {len(df):,} books ({int(train_mask.sum()):,} warm fit books).")

    # Persist ordered book_id index shared by all embedding matrices
    df[["book_id", "split_role"]].to_parquet(art_dir / "embedding_book_ids.parquet", index=False)

    tfidf_info = _build_tfidf(df, train_mask, art_dir, ncfg, force=force)
    w2v_info = _build_word2vec(df, train_mask, art_dir, ncfg, force=force)
    minilm_info = {"skipped": True}
    if not skip_minilm:
        minilm_info = _build_minilm(df, art_dir, ncfg, force=force)

    # Save genre & author vocab for user-preference vectorization (fit on warm books only)
    warm_books = df[df["split_role"] == "warm"]
    genre_counts: dict[str, int] = {}
    author_counts: dict[str, int] = {}
    for row in warm_books.itertuples(index=False):
        if row.genre_names is not None:
            for g in row.genre_names:
                genre_counts[str(g)] = genre_counts.get(str(g), 0) + 1
        if row.author_names is not None:
            for a in row.author_names:
                author_counts[str(a)] = author_counts.get(str(a), 0) + 1

    top_genres = sorted(genre_counts.keys(), key=lambda g: -genre_counts[g])
    top_authors = sorted([a for a, c in author_counts.items() if c >= 2], key=lambda a: -author_counts[a])[:500]
    (art_dir / "preference_vocab.json").write_text(
        json.dumps({"genres": top_genres, "top_authors": top_authors}, indent=2), encoding="utf-8"
    )

    meta = {
        "profile": profile,
        "embedding_version": f"nlp_{profile}_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "total_runtime_seconds": round(time.time() - t0, 2),
        "num_books": len(df),
        "num_warm_fit_books": int(train_mask.sum()),
        "avg_text_chars": round(float(df["nlp_text"].str.len().mean()), 1),
        "tfidf": tfidf_info,
        "word2vec": w2v_info,
        "minilm": minilm_info,
        "num_genres_vocab": len(top_genres),
        "num_top_authors_vocab": len(top_authors),
    }
    (art_dir / "embeddings_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main():
    parser = argparse.ArgumentParser(description="Build TF-IDF, Word2Vec, and MiniLM book embeddings.")
    parser.add_argument("--profile", default="dev", choices=["smoke", "dev", "standard"])
    parser.add_argument("--skip-minilm", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    build_embeddings(args.profile, skip_minilm=args.skip_minilm, force=args.force)


if __name__ == "__main__":
    main()
