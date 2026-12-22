"""Personalized recommendation serving endpoints backed directly by MongoDB feature store.

- `GET /api/recommendations/new`: Default authenticated homepage -> new-to-model books (`catalogue_type="new"`).
- `GET /api/recommendations/existing`: Explore existing books (`catalogue_type="existing"` with historical ratings).
- `POST /api/recommendations/refresh`: Recomputes current user factor & invalidates recommendation cache.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query

from backend.app.core.security import get_current_user
from backend.app.db.mongo import get_db
from backend.app.services.factors import (
    cache_ttl_expiry,
    compute_and_store_user_factor,
    get_or_compute_user_factor,
    invalidate_user_rec_cache,
)
from backend.app.services.state import runtime
from ml.serving.fold_in import normalize_relative_match, score_candidates

router = APIRouter(prefix="/api/recommendations", tags=["recommendations"])


def _serve_recommendations(
    user: dict[str, Any],
    catalogue_type: str,
    q: str,
    genre: str,
    author: str,
    sort: str,
    exclude_completed: bool,
    page: int,
    page_size: int,
    bypass_cache: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if not runtime.ready or runtime.bundle is None or runtime.cache is None:
        raise HTTPException(
            status_code=503,
            detail=f"Recommendation engine is not initialized: {runtime.init_error}",
        )

    db = get_db()
    uid = user["user_id"]
    mv = runtime.bundle.model_version

    # 1. Retrieve current user's ALS-compatible factor from MongoDB
    uf_doc = get_or_compute_user_factor(uid)
    user_vec = np.asarray(uf_doc["vector"], dtype=np.float32)

    # 2. Retrieve candidate book factors from MongoDB-backed feature store cache
    cand_ids, cand_mat = runtime.cache.snapshot(catalogue_type)
    if len(cand_ids) == 0:
        return {
            "items": [],
            "total": 0,
            "page": page,
            "page_size": page_size,
            "catalogue_type": catalogue_type,
            "model_version": mv,
            "factor_source": uf_doc.get("source"),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # 3. Check TTL cache for unfiltered ranking order (page 1..N)
    is_unfiltered = (not q.strip() and not genre.strip() and not author.strip() and sort == "match" and exclude_completed)
    ranked_ids: list[str]
    raw_scores: np.ndarray
    rel_matches: np.ndarray
    cache_hit = False

    if is_unfiltered and not bypass_cache:
        cached = db.recommendation_cache.find_one(
            {"user_id": uid, "catalogue_type": catalogue_type, "model_version": mv}
        )
        if cached and cached.get("ranked_ids") and cached.get("factor_updated_at") == uf_doc.get("updated_at"):
            ranked_ids = cached["ranked_ids"]
            raw_scores = np.asarray(cached["raw_scores"], dtype=np.float32)
            rel_matches = np.asarray(cached["rel_matches"], dtype=np.float32)
            cache_hit = True
        else:
            is_unfiltered = True  # fall through to compute & store cache

    if not cache_hit:
        # Vectorized inner-product scoring: p_u · q_i (or p_u · f_item(x_i))
        scores = score_candidates(user_vec, cand_mat)
        norm_matches = normalize_relative_match(scores)

        # Exclude completed books (and already-rated existing books? Keep rated visible only if not completed)
        completed_set: set[str] = set()
        if exclude_completed:
            completed_set = {
                d["book_id"]
                for d in db.reading_library.find({"user_id": uid, "status": "completed"}, {"_id": 0, "book_id": 1})
            }

        order = np.argsort(-scores)
        r_ids, r_sc, r_rm = [], [], []
        for idx in order:
            bid = cand_ids[int(idx)]
            if bid in completed_set:
                continue
            r_ids.append(bid)
            r_sc.append(float(scores[int(idx)]))
            r_rm.append(float(norm_matches[int(idx)]))

        ranked_ids = r_ids
        raw_scores = np.asarray(r_sc, dtype=np.float32)
        rel_matches = np.asarray(r_rm, dtype=np.float32)

        if is_unfiltered:
            db.recommendation_cache.update_one(
                {"user_id": uid, "catalogue_type": catalogue_type, "model_version": mv},
                {
                    "$set": {
                        "ranked_ids": ranked_ids[:300],
                        "raw_scores": [round(float(x), 5) for x in raw_scores[:300]],
                        "rel_matches": [round(float(x), 1) for x in rel_matches[:300]],
                        "factor_updated_at": uf_doc.get("updated_at"),
                        "expires_at": cache_ttl_expiry(),
                        "updated_at": datetime.now(timezone.utc),
                    }
                },
                upsert=True,
            )

    # Map book_id -> (score, rel_match)
    score_lookup = {bid: (float(raw_scores[i]), float(rel_matches[i])) for i, bid in enumerate(ranked_ids)}

    # Apply search / genre / author filters against MongoDB
    if q.strip() or genre.strip() or author.strip():
        fq: dict[str, Any] = {"book_id": {"$in": ranked_ids}, "catalogue_type": catalogue_type, "status": "ready", "is_active": {"$ne": False}}
        if genre.strip():
            fq["genres"] = genre.strip()
        if author.strip():
            fq["authors"] = {"$regex": author.strip(), "$options": "i"}
        if q.strip():
            fq["$or"] = [
                {"title": {"$regex": q.strip(), "$options": "i"}},
                {"authors": {"$regex": q.strip(), "$options": "i"}},
                {"genres": {"$regex": q.strip(), "$options": "i"}},
            ]
        allowed_set = {d["book_id"] for d in db.books.find(fq, {"_id": 0, "book_id": 1})}
        filtered_ids = [b for b in ranked_ids if b in allowed_set]
    else:
        filtered_ids = ranked_ids

    # Apply non-match sorts if requested on Explore view
    if sort in ("popular", "rating", "year"):
        meta_docs = list(
            db.books.find(
                {"book_id": {"$in": filtered_ids}},
                {"_id": 0, "book_id": 1, "historical_ratings_count": 1, "historical_avg_rating": 1, "publication_year": 1},
            )
        )
        mmap = {d["book_id"]: d for d in meta_docs}
        if sort == "popular" and catalogue_type == "existing":
            filtered_ids.sort(key=lambda b: -(mmap.get(b, {}).get("historical_ratings_count") or 0))
        elif sort == "rating" and catalogue_type == "existing":
            filtered_ids.sort(key=lambda b: -(mmap.get(b, {}).get("historical_avg_rating") or 0.0))
        elif sort == "year":
            filtered_ids.sort(key=lambda b: -(mmap.get(b, {}).get("publication_year") or 0))

    total = len(filtered_ids)
    start = (page - 1) * page_size
    page_ids = filtered_ids[start : start + page_size]

    # Hydrate full card metadata + user's library status & rating
    book_docs = {
        d["book_id"]: d
        for d in db.books.find(
            {"book_id": {"$in": page_ids}},
            {"_id": 0},
        )
    }
    lib_map = {
        d["book_id"]: d["status"]
        for d in db.reading_library.find({"user_id": uid, "book_id": {"$in": page_ids}}, {"_id": 0, "book_id": 1, "status": 1})
    }
    rat_map = {
        d["book_id"]: d["rating"]
        for d in db.ratings.find({"user_id": uid, "book_id": {"$in": page_ids}}, {"_id": 0, "book_id": 1, "rating": 1})
    }

    is_personalized = uf_doc.get("source") != "fallback"
    items = []
    for bid in page_ids:
        b = book_docs.get(bid)
        if not b:
            continue
        if b.get("catalogue_type") == "new":
            b["historical_avg_rating"] = None
            b["historical_ratings_count"] = 0
        raw_s, rel_m = score_lookup.get(bid, (0.0, 50.0))
        b["raw_score"] = round(raw_s, 4)
        b["relative_match"] = round(rel_m, 1) if is_personalized else None
        b["library_status"] = lib_map.get(bid)
        b["user_rating"] = rat_map.get(bid)
        items.append(b)

    return {
        "items": items,
        "total": total,
        "page": page,
        "page_size": page_size,
        "catalogue_type": catalogue_type,
        "model_version": mv,
        "factor_source": uf_doc.get("source", "fallback"),
        "warm_explicit_rating_count": uf_doc.get("warm_explicit_rating_count", 0),
        "is_personalized": is_personalized,
        "score_note": "Relative match is a monotonic within-catalogue scaling of raw ALS dot products (not a probability).",
        "cache_hit": cache_hit,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


@router.get("/new")
def recommend_new_books(
    q: str = Query(default="", max_length=120),
    genre: str = Query(default="", max_length=80),
    author: str = Query(default="", max_length=100),
    sort: str = Query(default="match", pattern="^(match|year)$"),
    exclude_completed: bool = Query(default=True),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=50),
    user: dict = Depends(get_current_user),
):
    return _serve_recommendations(user, "new", q, genre, author, sort, exclude_completed, page, page_size)


@router.get("/existing")
def recommend_existing_books(
    q: str = Query(default="", max_length=120),
    genre: str = Query(default="", max_length=80),
    author: str = Query(default="", max_length=100),
    sort: str = Query(default="match", pattern="^(match|popular|rating|year)$"),
    exclude_completed: bool = Query(default=False),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=50),
    user: dict = Depends(get_current_user),
):
    return _serve_recommendations(user, "existing", q, genre, author, sort, exclude_completed, page, page_size)


@router.post("/refresh")
def refresh_recommendations(user: dict = Depends(get_current_user)):
    invalidate_user_rec_cache(user["user_id"])
    fdoc = compute_and_store_user_factor(user["user_id"])
    return {
        "ok": True,
        "factor_source": fdoc["source"],
        "warm_explicit_rating_count": fdoc["warm_explicit_rating_count"],
        "model_version": fdoc["model_version"],
    }
