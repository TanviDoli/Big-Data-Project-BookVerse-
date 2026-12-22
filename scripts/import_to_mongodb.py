"""Bulk idempotent import of processed books, authors, genres, embeddings, factors,
model manifest, and evaluation run into MongoDB.

Guarantees:
- Imports ZERO user accounts or admins (zero default registered accounts!).
- Labels held-out Goodreads books strictly as `catalogue_type="new"` (new-to-model)
  and DOES NOT expose withheld historical ratings on new-to-model books.
- Warm ALS books are labeled `catalogue_type="existing"` with historical rating metadata.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from pymongo import UpdateOne

from backend.app.db.mongo import ensure_indexes, get_db
from ml.config import get_artifacts_dir, get_data_dir, get_reports_dir, get_splits_dir


def _bulk_upsert(collection, ops: list[UpdateOne], chunk: int = 1000) -> int:
    if not ops:
        return 0
    for i in range(0, len(ops), chunk):
        collection.bulk_write(ops[i : i + chunk], ordered=False)
    return len(ops)


def import_profile(profile: str, set_active: bool = True) -> dict:
    t0 = time.time()
    db = get_db()
    ensure_indexes(db)

    data_dir = get_data_dir(profile)
    splits_dir = get_splits_dir(profile)
    art_dir = get_artifacts_dir(profile)
    man_path = art_dir / "manifests" / "model_manifest.json"
    if not man_path.exists():
        raise FileNotFoundError(f"Missing model manifest at {man_path}. Run evaluation first.")

    manifest = json.loads(man_path.read_text(encoding="utf-8"))
    model_version = manifest["model_version"]
    emb_version = manifest["embedding_version"]
    emb_name = manifest["item_embedding_name"]
    rank = int(manifest["rank"])
    now = datetime.now(timezone.utc)

    # Load books, authors, roles, embeddings, and hybrid item factors
    books_df = pd.read_parquet(data_dir / "books.parquet")
    authors_df = pd.read_parquet(data_dir / "authors.parquet")
    roles_df = pd.read_parquet(splits_dir / "book_roles.parquet", columns=["book_id", "split_role"])
    idx_df = pd.read_parquet(art_dir / "mappings" / "item_factors_index.parquet")
    emb_ids_df = pd.read_parquet(art_dir / "embeddings" / "embedding_book_ids.parquet")

    books_df["book_id"] = books_df["book_id"].astype(str)
    roles_df["book_id"] = roles_df["book_id"].astype(str)
    idx_df["book_id"] = idx_df["book_id"].astype(str)
    emb_ids_df["book_id"] = emb_ids_df["book_id"].astype(str)

    emb_mat = np.load(art_dir / "embeddings" / f"{emb_name}_embeddings.npy").astype(np.float32)
    hybrid_Q = np.load(art_dir / "mappings" / "hybrid_item_factors_all.npy").astype(np.float32)
    assert emb_mat.shape[0] == len(emb_ids_df) == len(idx_df) == hybrid_Q.shape[0], "Embedding/factor row mismatch!"

    emb_row_map = {b: i for i, b in enumerate(emb_ids_df["book_id"].tolist())}
    fac_row_map = {b: i for i, b in enumerate(idx_df["book_id"].tolist())}
    fac_src_map = dict(zip(idx_df["book_id"].tolist(), idx_df["factor_source"].tolist()))
    role_map = dict(zip(roles_df["book_id"].tolist(), roles_df["split_role"].tolist()))

    # 1. Authors
    author_ops = []
    for r in authors_df.itertuples(index=False):
        aid = str(r.author_id)
        author_ops.append(
            UpdateOne(
                {"author_id": aid},
                {
                    "$set": {
                        "author_id": aid,
                        "name": str(r.name),
                        "historical_avg_rating": float(r.average_rating) if pd.notna(r.average_rating) else None,
                        "historical_ratings_count": int(r.ratings_count) if pd.notna(r.ratings_count) else 0,
                        "updated_at": now,
                    }
                },
                upsert=True,
            )
        )
    n_authors = _bulk_upsert(db.authors, author_ops)

    # 2. Books + Genres counts + Embeddings + Factors
    genre_counts: dict[str, int] = {}
    book_ops, bemb_ops, bf_ops = [], [], []
    n_new, n_existing = 0, 0

    for r in books_df.itertuples(index=False):
        bid = str(r.book_id)
        if bid not in fac_row_map or bid not in emb_row_map:
            continue
        split_role = role_map.get(bid, "warm")
        is_new = split_role != "warm"
        catalogue_type = "new" if is_new else "existing"
        if is_new:
            n_new += 1
        else:
            n_existing += 1

        genres = [str(g) for g in (r.genre_names if r.genre_names is not None else [])]
        for g in genres:
            genre_counts[g] = genre_counts.get(g, 0) + 1
        authors = [str(a) for a in (r.author_names if r.author_names is not None else [])]
        author_ids = [str(a) for a in (r.author_ids if r.author_ids is not None else [])]
        series = [str(s) for s in (r.series if r.series is not None else [])]
        img = str(r.image_url) if pd.notna(r.image_url) else ""
        has_valid_cover = bool(r.has_valid_cover) and img.startswith("http") and "nophoto" not in img.lower()

        book_doc = {
            "book_id": bid,
            "goodreads_book_id": bid,
            "work_id": str(r.work_id) if pd.notna(r.work_id) else bid,
            "title": str(r.title),
            "description": str(r.description) if pd.notna(r.description) else "",
            "authors": authors,
            "author_ids": author_ids,
            "genres": genres,
            "series": series,
            "isbn": str(r.isbn) if pd.notna(r.isbn) else "",
            "isbn13": str(r.isbn13) if pd.notna(r.isbn13) else "",
            "publication_year": int(r.publication_year) if pd.notna(r.publication_year) and r.publication_year > 0 else None,
            "publisher": str(r.publisher) if pd.notna(r.publisher) else "",
            "language_code": str(r.language_code) if pd.notna(r.language_code) else "",
            "num_pages": int(r.num_pages) if pd.notna(r.num_pages) and r.num_pages > 0 else None,
            "format": str(r.format) if pd.notna(r.format) else "",
            "cover_url": img if has_valid_cover else "",
            "has_valid_cover": has_valid_cover,
            "goodreads_url": str(r.goodreads_url) if pd.notna(r.goodreads_url) else "",
            "catalogue_type": catalogue_type,
            "origin": "goodreads",
            "status": "ready",
            "is_active": True,
            # CRITICAL: DO NOT expose withheld historical ratings on new-to-model books!
            "historical_avg_rating": None if is_new else (float(r.historical_avg_rating) if pd.notna(r.historical_avg_rating) else None),
            "historical_ratings_count": 0 if is_new else (int(r.historical_ratings_count) if pd.notna(r.historical_ratings_count) else 0),
            "website_avg_rating": None,
            "website_ratings_count": 0,
            "split_role": split_role,
            "updated_at": now,
        }
        book_ops.append(
            UpdateOne({"book_id": bid}, {"$set": book_doc, "$setOnInsert": {"created_at": now}}, upsert=True)
        )

        # Store actual embedding vector as compact float list (rounded to 6 decimals -> smaller BSON)
        evec = [round(float(x), 6) for x in emb_mat[emb_row_map[bid]]]
        bemb_ops.append(
            UpdateOne(
                {"book_id": bid, "embedding_version": emb_version, "model_name": emb_name},
                {
                    "$set": {
                        "book_id": bid,
                        "embedding_version": emb_version,
                        "model_name": emb_name,
                        "dim": len(evec),
                        "vector": evec,
                        "validation_status": "valid",
                        "updated_at": now,
                    }
                },
                upsert=True,
            )
        )

        fvec = [round(float(x), 6) for x in hybrid_Q[fac_row_map[bid]]]
        bf_ops.append(
            UpdateOne(
                {"book_id": bid, "model_version": model_version},
                {
                    "$set": {
                        "book_id": bid,
                        "model_version": model_version,
                        "als_version": manifest["als_version"],
                        "embedding_version": emb_version,
                        "mapping_version": manifest["item_mapping_version"],
                        "catalogue_type": catalogue_type,
                        "source": fac_src_map[bid],
                        "rank": rank,
                        "vector": fvec,
                        "norm": round(float(np.linalg.norm(hybrid_Q[fac_row_map[bid]])), 5),
                        "validation_status": "valid",
                        "updated_at": now,
                    }
                },
                upsert=True,
            )
        )

    n_books = _bulk_upsert(db.books, book_ops, chunk=500)
    n_bemb = _bulk_upsert(db.book_embeddings, bemb_ops, chunk=400)
    n_bf = _bulk_upsert(db.book_factors, bf_ops, chunk=500)

    genre_ops = [
        UpdateOne(
            {"name": g},
            {"$set": {"name": g, "book_count": int(cnt), "updated_at": now}},
            upsert=True,
        )
        for g, cnt in genre_counts.items()
    ]
    n_genres = _bulk_upsert(db.genres, genre_ops)

    # 3. Register model version atomically
    if set_active:
        db.model_versions.update_many({"is_active": True}, {"$set": {"is_active": False}})
    db.model_versions.update_one(
        {"model_version": model_version},
        {"$set": {**manifest, "is_active": set_active, "imported_at": now}},
        upsert=True,
    )

    # 4. Store evaluation report metadata in evaluation_runs
    eval_path = get_reports_dir() / "evaluation" / f"eval_{profile}.json"
    if eval_path.exists():
        ev = json.loads(eval_path.read_text(encoding="utf-8"))
        db.evaluation_runs.update_one(
            {"run_id": f"eval_{model_version}"},
            {
                "$set": {
                    "run_id": f"eval_{model_version}",
                    "model_version": model_version,
                    "profile": profile,
                    "evaluated_at": ev["evaluated_at"],
                    "test_summary": manifest["test_summary"],
                    "scenarios": ev["scenarios"],
                    "imported_at": now,
                }
            },
            upsert=True,
        )

    # Ensure active manifest pointer matches
    if set_active:
        active_p = art_dir.parent / "manifests" / "active_manifest.json"
        active_p.parent.mkdir(parents=True, exist_ok=True)
        active_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Verify zero default users touched
    summary = {
        "model_version": model_version,
        "profile": profile,
        "books_imported": n_books,
        "existing_warm_books": n_existing,
        "new_cold_books": n_new,
        "authors_imported": n_authors,
        "genres_imported": n_genres,
        "embeddings_imported": n_bemb,
        "factors_imported": n_bf,
        "registered_users_count": db.users.count_documents({}),
        "runtime_seconds": round(time.time() - t0, 2),
    }
    print(f"[mongo_import] DONE: {json.dumps(summary, indent=2)}")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Import processed BookVerse artifacts into MongoDB.")
    parser.add_argument("--profile", default="dev", choices=["smoke", "dev", "standard"])
    args = parser.parse_args()
    import_profile(args.profile)


if __name__ == "__main__":
    main()
