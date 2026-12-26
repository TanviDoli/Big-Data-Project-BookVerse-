"""User latent factor computation, persistence in MongoDB, fold-in updates, and cache invalidation."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np

from backend.app.core.config import settings
from backend.app.db.mongo import get_db
from backend.app.services.state import runtime
from ml.serving.fold_in import fold_in_user_factor


def invalidate_user_rec_cache(user_id: str) -> None:
    get_db().recommendation_cache.delete_many({"user_id": user_id})


def invalidate_all_rec_cache(catalogue_type: str | None = None) -> None:
    q = {"catalogue_type": catalogue_type} if catalogue_type else {}
    get_db().recommendation_cache.delete_many(q)


def compute_and_store_user_factor(user_id: str) -> dict[str, Any]:
    """Compute current user's ALS-compatible factor from MongoDB preferences + ratings.

    Policy (per spec §10):
    - If user has >= FOLD_IN_MIN_RATINGS explicit ratings on warm ALS books, compute
      validated regularized least-squares fold-in `solve(Q^T Q + λI, Q^T r)` with
      `source="folded_in"`.
    - Otherwise, if user has usable preferences (genres, rated/favorite books, or interest text),
      map via trained `f_user(z_u)` with `source="preference_mapped"`.
    - Otherwise, store a clearly labeled `source="fallback"` zero vector so the user is not
      falsely labeled personalized.
    """
    if not runtime.ready or runtime.bundle is None or runtime.cache is None:
        raise RuntimeError(f"ML serving bundle not ready: {runtime.init_error}")

    db = get_db()
    bundle = runtime.bundle
    mv = bundle.model_version
    now = datetime.now(timezone.utc)

    prefs = db.user_preferences.find_one({"user_id": user_id}) or {}
    fav_genres: list[str] = list(prefs.get("favorite_genres") or [])
    fav_authors: list[str] = list(prefs.get("favorite_authors") or [])
    interest_text: str = str(prefs.get("interest_text") or "").strip()

    # Load actual user explicit ratings from MongoDB
    rating_docs = list(db.ratings.find({"user_id": user_id}, {"_id": 0, "book_id": 1, "rating": 1}))
    rated_pairs: list[tuple[str, float]] = [(str(d["book_id"]), float(d["rating"])) for d in rating_docs]

    # Include onboarding favorite books (with default implicit positive weight 4.5 only if not explicitly rated)
    rated_ids = {b for b, _ in rated_pairs}
    for fbook in prefs.get("favorite_books") or []:
        bid = str(fbook)
        if bid not in rated_ids:
            rated_pairs.append((bid, 4.5))
            rated_ids.add(bid)

    # Check if eligible for validated RLS fold-in on ACTUAL explicit warm-book ratings
    warm_rated_q = []
    warm_rated_r = []
    with runtime.cache.lock:
        for d in rating_docs:
            bid = str(d["book_id"])
            if bid in runtime.cache.warm_factor_map:
                warm_rated_q.append(runtime.cache.warm_factor_map[bid])
                warm_rated_r.append(float(d["rating"]))

    source = "fallback"
    vec: np.ndarray

    if len(warm_rated_q) >= settings.fold_in_min_ratings:
        train_mean = float(bundle.manifest.get("train_mean_rating", 0.0))
        vec = fold_in_user_factor(
            np.vstack(warm_rated_q),
            np.asarray([r - train_mean for r in warm_rated_r], dtype=np.float32),
            reg_lambda=settings.fold_in_lambda,
        )
        source = "folded_in"
    elif fav_genres or rated_pairs or interest_text or fav_authors:
        # Fetch needed book embeddings and genres directly from MongoDB
        need_bids = [b for b, _ in rated_pairs]
        emb_map: dict[str, np.ndarray] = {}
        bg_map: dict[str, list[str]] = {}
        if need_bids:
            for doc in db.book_embeddings.find(
                {
                    "book_id": {"$in": need_bids},
                    "embedding_version": bundle.manifest["embedding_version"],
                    "model_name": bundle.user_emb_name,
                },
                {"_id": 0, "book_id": 1, "vector": 1},
            ):
                emb_map[doc["book_id"]] = np.asarray(doc["vector"], dtype=np.float32)
            for doc in db.books.find({"book_id": {"$in": need_bids}}, {"_id": 0, "book_id": 1, "genres": 1}):
                bg_map[doc["book_id"]] = list(doc.get("genres") or [])

        combined_text = interest_text
        if fav_authors:
            auth_clause = "Favorite authors: " + ", ".join(fav_authors[:10]) + "."
            combined_text = f"{combined_text} {auth_clause}".strip()

        vec = bundle.map_user_preferences(
            book_emb_map=emb_map,
            book_genres_map=bg_map,
            rated_books=rated_pairs,
            favorite_genres=fav_genres,
            interest_text=combined_text or None,
        )
        source = "preference_mapped"
    else:
        vec = np.zeros(bundle.rank, dtype=np.float32)
        source = "fallback"

    if vec.shape != (bundle.rank,) or not np.isfinite(vec).all():
        raise ValueError("Computed user factor failed validation.")

    factor_doc = {
        "user_id": user_id,
        "model_version": mv,
        "als_version": bundle.manifest["als_version"],
        "embedding_version": bundle.manifest["embedding_version"],
        "mapping_version": bundle.manifest["user_mapping_version"],
        "source": source,
        "rank": bundle.rank,
        "warm_explicit_rating_count": len(warm_rated_q),
        "total_explicit_rating_count": len(rating_docs),
        "vector": [round(float(x), 6) for x in vec],
        "norm": round(float(np.linalg.norm(vec)), 5),
        "validation_status": "valid",
        "updated_at": now,
    }
    db.user_factors.update_one(
        {"user_id": user_id, "model_version": mv},
        {"$set": factor_doc},
        upsert=True,
    )
    invalidate_user_rec_cache(user_id)
    return factor_doc


def get_or_compute_user_factor(user_id: str) -> dict[str, Any]:
    if not runtime.ready or runtime.bundle is None:
        raise RuntimeError(f"ML serving bundle not ready: {runtime.init_error}")
    db = get_db()
    doc = db.user_factors.find_one(
        {"user_id": user_id, "model_version": runtime.bundle.model_version, "validation_status": "valid"},
        {"_id": 0},
    )
    if doc:
        return doc
    return compute_and_store_user_factor(user_id)


def cache_ttl_expiry() -> datetime:
    return datetime.now(timezone.utc) + timedelta(seconds=settings.rec_cache_ttl_seconds)
