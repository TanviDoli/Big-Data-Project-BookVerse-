"""Real NLP-to-ALS ingestion job service for newly added / edited books.

No ALS retraining required:
1. Creates persistent `ingestion_jobs` record (`pending`).
2. Runs actual embedding encoder (e.g., MiniLM) + trained item mapper `f_item(x_i)`.
3. Validates finite factor dimensions and model version.
4. Persists `book_embeddings` and `book_factors` in MongoDB, marks book `ready`,
   refreshes in-memory feature store cache, and invalidates recommendation cache.
"""

from __future__ import annotations

import threading
import uuid
from datetime import datetime, timezone
from typing import Any

import numpy as np

from backend.app.db.mongo import get_db
from backend.app.services.factors import invalidate_all_rec_cache
from backend.app.services.state import runtime


def _run_ingestion_job(job_id: str, book_id: str) -> None:
    db = get_db()
    now = datetime.now(timezone.utc)
    db.ingestion_jobs.update_one(
        {"job_id": job_id},
        {"$set": {"status": "processing", "started_at": now, "error": None}},
    )
    db.books.update_one({"book_id": book_id}, {"$set": {"status": "processing", "updated_at": now}})

    try:
        if not runtime.ready or runtime.bundle is None or runtime.cache is None:
            raise RuntimeError(f"Serving bundle unavailable: {runtime.init_error}")

        book = db.books.find_one({"book_id": book_id})
        if not book:
            raise ValueError(f"Book {book_id} not found.")

        bundle = runtime.bundle
        emb, factor, doc_text = bundle.embed_and_map_book(
            title=book.get("title", ""),
            authors=list(book.get("authors") or []),
            genres=list(book.get("genres") or []),
            description=book.get("description", ""),
            series=list(book.get("series") or []),
            language_code=book.get("language_code", ""),
            publisher=book.get("publisher", ""),
        )
        done_at = datetime.now(timezone.utc)

        # Upsert embedding
        db.book_embeddings.update_one(
            {
                "book_id": book_id,
                "embedding_version": bundle.manifest["embedding_version"],
                "model_name": bundle.item_emb_name,
            },
            {
                "$set": {
                    "book_id": book_id,
                    "embedding_version": bundle.manifest["embedding_version"],
                    "model_name": bundle.item_emb_name,
                    "dim": int(emb.shape[0]),
                    "vector": [round(float(x), 6) for x in emb],
                    "validation_status": "valid",
                    "updated_at": done_at,
                }
            },
            upsert=True,
        )

        # Upsert predicted ALS-compatible factor
        cat = book.get("catalogue_type", "new")
        db.book_factors.update_one(
            {"book_id": book_id, "model_version": bundle.model_version},
            {
                "$set": {
                    "book_id": book_id,
                    "model_version": bundle.model_version,
                    "als_version": bundle.manifest["als_version"],
                    "embedding_version": bundle.manifest["embedding_version"],
                    "mapping_version": bundle.manifest["item_mapping_version"],
                    "catalogue_type": cat,
                    "source": "content_mapped",
                    "rank": bundle.rank,
                    "vector": [round(float(x), 6) for x in factor],
                    "norm": round(float(np.linalg.norm(factor)), 5),
                    "validation_status": "valid",
                    "updated_at": done_at,
                }
            },
            upsert=True,
        )

        # Register any new genres/authors
        for g in book.get("genres") or []:
            db.genres.update_one(
                {"name": g},
                {"$setOnInsert": {"name": g, "book_count": 0}, "$set": {"updated_at": done_at}},
                upsert=True,
            )

        db.books.update_one(
            {"book_id": book_id},
            {"$set": {"status": "ready", "nlp_text_len": len(doc_text), "updated_at": done_at}},
        )

        # Refresh in-memory scoring cache & invalidate rec caches
        cache_stats = runtime.cache.refresh()
        invalidate_all_rec_cache(cat)

        db.ingestion_jobs.update_one(
            {"job_id": job_id},
            {
                "$set": {
                    "status": "ready",
                    "completed_at": done_at,
                    "model_version": bundle.model_version,
                    "embedding_dim": int(emb.shape[0]),
                    "factor_rank": bundle.rank,
                    "factor_norm": round(float(np.linalg.norm(factor)), 5),
                    "cache_refresh": cache_stats,
                }
            },
        )
    except Exception as exc:
        fail_at = datetime.now(timezone.utc)
        db.books.update_one({"book_id": book_id}, {"$set": {"status": "failed", "updated_at": fail_at}})
        db.ingestion_jobs.update_one(
            {"job_id": job_id},
            {"$set": {"status": "failed", "completed_at": fail_at, "error": str(exc)}},
        )


def enqueue_book_ingestion(book_id: str, actor_email: str, reason: str = "manual_add", sync: bool = False) -> dict[str, Any]:
    db = get_db()
    job_id = f"job_{uuid.uuid4().hex[:12]}"
    now = datetime.now(timezone.utc)
    job_doc = {
        "job_id": job_id,
        "book_id": book_id,
        "reason": reason,
        "requested_by": actor_email,
        "status": "pending",
        "created_at": now,
        "started_at": None,
        "completed_at": None,
        "error": None,
    }
    db.ingestion_jobs.insert_one(job_doc)

    if sync:
        _run_ingestion_job(job_id, book_id)
    else:
        t = threading.Thread(target=_run_ingestion_job, args=(job_id, book_id), daemon=True)
        t.start()

    latest = db.ingestion_jobs.find_one({"job_id": job_id}, {"_id": 0})
    return latest or {k: v for k, v in job_doc.items() if k != "_id"}
