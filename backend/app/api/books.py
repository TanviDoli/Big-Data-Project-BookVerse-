"""Books endpoints: public hero showcase covers, catalogue search, details, similar books, explanation."""

from __future__ import annotations

from typing import Any

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query, Request

from backend.app.core.security import _extract_token, decode_access_token
from backend.app.db.mongo import get_db
from backend.app.services.state import runtime

router = APIRouter(prefix="/api/books", tags=["books"])


def _optional_user_id(request: Request) -> str | None:
    tok = _extract_token(request)
    if not tok:
        return None
    try:
        return decode_access_token(tok).get("sub")
    except Exception:
        return None


def _sanitize_book(doc: dict[str, Any]) -> dict[str, Any]:
    """Never expose withheld Goodreads historical ratings on new-to-model books."""
    out = dict(doc)
    out.pop("_id", None)
    if out.get("catalogue_type") == "new":
        out["historical_avg_rating"] = None
        out["historical_ratings_count"] = 0
    return out


@router.get("/showcase")
def public_showcase(limit: int = Query(default=12, ge=4, le=24)):
    """Public landing page cover showcase (NO personalized recommendations, NO research metrics)."""
    db = get_db()
    docs = list(
        db.books.find(
            {"has_valid_cover": True, "status": "ready", "is_active": {"$ne": False}, "catalogue_type": "existing"},
            {"_id": 0, "book_id": 1, "title": 1, "authors": 1, "genres": 1, "cover_url": 1},
        )
        .sort("historical_ratings_count", -1)
        .limit(limit)
    )
    return {"books": docs}


@router.get("")
def list_books(
    catalogue: str = Query(default="all", pattern="^(all|new|existing)$"),
    q: str = Query(default="", max_length=120),
    genre: str = Query(default="", max_length=80),
    author: str = Query(default="", max_length=100),
    sort: str = Query(default="title", pattern="^(title|year|popular)$"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=24, ge=1, le=60),
):
    db = get_db()
    query: dict[str, Any] = {"status": "ready", "is_active": {"$ne": False}}
    if catalogue in ("new", "existing"):
        query["catalogue_type"] = catalogue
    if genre.strip():
        query["genres"] = genre.strip()
    if author.strip():
        query["authors"] = {"$regex": author.strip(), "$options": "i"}
    if q.strip():
        query["$or"] = [
            {"title": {"$regex": q.strip(), "$options": "i"}},
            {"authors": {"$regex": q.strip(), "$options": "i"}},
            {"genres": {"$regex": q.strip(), "$options": "i"}},
        ]

    sort_spec = [("title", 1)]
    if sort == "year":
        sort_spec = [("publication_year", -1), ("title", 1)]
    elif sort == "popular" and catalogue != "new":
        sort_spec = [("historical_ratings_count", -1)]

    total = db.books.count_documents(query)
    skip = (page - 1) * page_size
    items = [_sanitize_book(d) for d in db.books.find(query).sort(sort_spec).skip(skip).limit(page_size)]
    return {"items": items, "total": total, "page": page, "page_size": page_size}


@router.get("/{book_id}")
def get_book_detail(book_id: str, request: Request):
    db = get_db()
    doc = db.books.find_one({"book_id": book_id, "is_active": {"$ne": False}})
    if not doc:
        raise HTTPException(status_code=404, detail="Book not found.")
    book = _sanitize_book(doc)

    # Factor metadata (non-sensitive summary)
    if runtime.ready and runtime.bundle is not None:
        bf = db.book_factors.find_one(
            {"book_id": book_id, "model_version": runtime.bundle.model_version},
            {"_id": 0, "source": 1, "rank": 1, "model_version": 1, "mapping_version": 1, "validation_status": 1},
        )
        book["factor_meta"] = bf

    uid = _optional_user_id(request)
    user_state = {"rating": None, "library_status": None, "match_score": None}
    explanation = None
    if uid:
        r_doc = db.ratings.find_one({"user_id": uid, "book_id": book_id}, {"_id": 0, "rating": 1})
        l_doc = db.reading_library.find_one({"user_id": uid, "book_id": book_id}, {"_id": 0, "status": 1})
        user_state["rating"] = r_doc["rating"] if r_doc else None
        user_state["library_status"] = l_doc["status"] if l_doc else None
        explanation = _build_grounded_explanation(db, uid, book)

    return {"book": book, "user_state": user_state, "explanation": explanation}


def _build_grounded_explanation(db, user_id: str, book: dict[str, Any]) -> dict[str, Any]:
    """Content-based supporting explanation without falsely claiming causal attribution of ALS dots."""
    prefs = db.user_preferences.find_one({"user_id": user_id}, {"_id": 0}) or {}
    fav_genres = set(prefs.get("favorite_genres") or [])
    fav_authors = set(prefs.get("favorite_authors") or [])
    book_genres = list(book.get("genres") or [])
    book_authors = list(book.get("authors") or [])

    shared_genres = [g for g in book_genres if g in fav_genres]
    shared_authors = [a for a in book_authors if a in fav_authors]

    # Find user's positively rated books with closest embedding similarity (content context)
    similar_liked: list[str] = []
    if runtime.ready and runtime.bundle is not None:
        liked = list(db.ratings.find({"user_id": user_id, "rating": {"$gte": 4}}, {"_id": 0, "book_id": 1}).limit(30))
        liked_bids = [d["book_id"] for d in liked if d["book_id"] != book["book_id"]]
        mv_emb = runtime.bundle.manifest["embedding_version"]
        ename = runtime.bundle.item_emb_name
        if liked_bids:
            target_e = db.book_embeddings.find_one(
                {"book_id": book["book_id"], "embedding_version": mv_emb, "model_name": ename},
                {"_id": 0, "vector": 1},
            )
            if target_e:
                tv = np.asarray(target_e["vector"], dtype=np.float32)
                tn = float(np.linalg.norm(tv)) + 1e-8
                scored = []
                for e_doc in db.book_embeddings.find(
                    {"book_id": {"$in": liked_bids}, "embedding_version": mv_emb, "model_name": ename},
                    {"_id": 0, "book_id": 1, "vector": 1},
                ):
                    v = np.asarray(e_doc["vector"], dtype=np.float32)
                    cos = float(np.dot(tv, v) / (tn * (float(np.linalg.norm(v)) + 1e-8)))
                    scored.append((cos, e_doc["book_id"]))
                scored.sort(reverse=True)
                top_bids = [b for c, b in scored[:2] if c > 0.25]
                if top_bids:
                    similar_liked = [
                        b["title"] for b in db.books.find({"book_id": {"$in": top_bids}}, {"_id": 0, "title": 1})
                    ]

    reasons = []
    if shared_genres:
        reasons.append(f"Shares your preferred genre(s): {', '.join(shared_genres[:3])}.")
    if shared_authors:
        reasons.append(f"By an author you follow: {', '.join(shared_authors[:2])}.")
    if similar_liked:
        reasons.append(f"Content profile resembles books you rated highly, such as \"{similar_liked[0]}\".")
    if not reasons:
        reasons.append(
            "Ranked via inner-product similarity between your latent preference factor and this book's "
            + ("content-mapped factor." if book.get("catalogue_type") == "new" else "learned ALS factor.")
        )

    return {
        "summary": reasons[0],
        "reasons": reasons,
        "shared_genres": shared_genres,
        "shared_authors": shared_authors,
        "similar_liked_titles": similar_liked,
        "note": (
            "Recommendations are ranked in a shared ALS latent factor space. Genre/author/content matches "
            "above provide supporting context rather than a causal decomposition of the dot-product score."
        ),
    }


@router.get("/{book_id}/similar")
def similar_books(book_id: str, limit: int = Query(default=6, ge=1, le=12)):
    """Content-similar books computed from actual MongoDB embeddings."""
    db = get_db()
    if not runtime.ready or runtime.bundle is None or runtime.cache is None:
        return {"items": []}

    mv = runtime.bundle.model_version
    bf = db.book_factors.find_one({"book_id": book_id, "model_version": mv}, {"_id": 0, "vector": 1})
    if not bf:
        return {"items": []}
    q = np.asarray(bf["vector"], dtype=np.float32)
    q_norm = float(np.linalg.norm(q)) + 1e-8

    # Score against both existing and new cached factor matrices
    ex_ids, ex_mat = runtime.cache.snapshot("existing")
    nw_ids, nw_mat = runtime.cache.snapshot("new")
    all_ids = ex_ids + nw_ids
    mats = [m for m in (ex_mat, nw_mat) if len(m) > 0]
    if not mats:
        return {"items": []}
    M = np.vstack(mats)
    norms = np.linalg.norm(M, axis=1) + 1e-8
    sims = (M @ q) / (norms * q_norm)

    order = np.argsort(-sims)
    chosen_ids = []
    sim_map = {}
    for idx in order:
        bid = all_ids[int(idx)]
        if bid == book_id:
            continue
        chosen_ids.append(bid)
        sim_map[bid] = round(float(sims[int(idx)]), 4)
        if len(chosen_ids) >= limit:
            break

    docs = {d["book_id"]: _sanitize_book(d) for d in db.books.find({"book_id": {"$in": chosen_ids}, "status": "ready", "is_active": {"$ne": False}})}
    items = []
    for bid in chosen_ids:
        if bid in docs:
            item = docs[bid]
            item["similarity"] = sim_map[bid]
            items.append(item)
    return {"items": items}
