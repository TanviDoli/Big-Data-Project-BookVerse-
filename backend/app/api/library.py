"""Ratings and Reading Library endpoints (strictly isolated per authenticated user)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from backend.app.core.security import get_current_user
from backend.app.db.mongo import get_db
from backend.app.services.factors import compute_and_store_user_factor, invalidate_user_rec_cache

router = APIRouter(prefix="/api", tags=["ratings & library"])


class RatingRequest(BaseModel):
    book_id: str
    rating: int = Field(..., ge=1, le=5)


class LibraryUpsertRequest(BaseModel):
    book_id: str
    status: Literal["saved", "want_to_read", "currently_reading", "completed"]


def _recompute_book_website_rating(db, book_id: str) -> tuple[float | None, int]:
    agg = list(
        db.ratings.aggregate(
            [{"$match": {"book_id": book_id}}, {"$group": {"_id": None, "avg": {"$avg": "$rating"}, "count": {"$sum": 1}}}]
        )
    )
    if not agg:
        db.books.update_one({"book_id": book_id}, {"$set": {"website_avg_rating": None, "website_ratings_count": 0}})
        return None, 0
    avg = round(float(agg[0]["avg"]), 2)
    cnt = int(agg[0]["count"])
    db.books.update_one({"book_id": book_id}, {"$set": {"website_avg_rating": avg, "website_ratings_count": cnt}})
    return avg, cnt


@router.post("/ratings")
def upsert_rating(payload: RatingRequest, user: dict = Depends(get_current_user)):
    db = get_db()
    uid = user["user_id"]
    book = db.books.find_one({"book_id": payload.book_id, "is_active": {"$ne": False}})
    if not book:
        raise HTTPException(status_code=404, detail="Book not found.")

    now = datetime.now(timezone.utc)
    db.ratings.update_one(
        {"user_id": uid, "book_id": payload.book_id},
        {"$set": {"rating": payload.rating, "source": "website", "updated_at": now}, "$setOnInsert": {"created_at": now}},
        upsert=True,
    )
    db.interaction_events.insert_one(
        {"user_id": uid, "book_id": payload.book_id, "event_type": "rating", "value": payload.rating, "created_at": now}
    )
    w_avg, w_cnt = _recompute_book_website_rating(db, payload.book_id)

    # Recompute user latent factor (upgrades automatically to RLS fold-in once threshold met!)
    fdoc = compute_and_store_user_factor(uid)
    return {
        "ok": True,
        "book_id": payload.book_id,
        "rating": payload.rating,
        "website_avg_rating": w_avg,
        "website_ratings_count": w_cnt,
        "factor_source": fdoc["source"],
        "warm_explicit_rating_count": fdoc["warm_explicit_rating_count"],
    }


@router.get("/ratings/history")
def rating_history(user: dict = Depends(get_current_user)):
    db = get_db()
    uid = user["user_id"]
    rows = list(db.ratings.find({"user_id": uid}, {"_id": 0}).sort("updated_at", -1).limit(200))
    bids = [r["book_id"] for r in rows]
    bmap = {
        d["book_id"]: d
        for d in db.books.find(
            {"book_id": {"$in": bids}},
            {"_id": 0, "book_id": 1, "title": 1, "authors": 1, "genres": 1, "cover_url": 1, "has_valid_cover": 1, "catalogue_type": 1},
        )
    }
    items = [{**r, "book": bmap.get(r["book_id"])} for r in rows]
    return {"items": items, "total": len(items)}


@router.get("/library")
def get_library(
    status: str = Query(default="all", pattern="^(all|saved|want_to_read|currently_reading|completed)$"),
    user: dict = Depends(get_current_user),
):
    db = get_db()
    uid = user["user_id"]
    q = {"user_id": uid}
    if status != "all":
        q["status"] = status
    entries = list(db.reading_library.find(q, {"_id": 0}).sort("updated_at", -1))
    bids = [e["book_id"] for e in entries]
    bmap = {}
    for d in db.books.find({"book_id": {"$in": bids}}, {"_id": 0}):
        if d.get("catalogue_type") == "new":
            d["historical_avg_rating"] = None
            d["historical_ratings_count"] = 0
        bmap[d["book_id"]] = d
    rmap = {
        d["book_id"]: d["rating"]
        for d in db.ratings.find({"user_id": uid, "book_id": {"$in": bids}}, {"_id": 0, "book_id": 1, "rating": 1})
    }
    items = [
        {**e, "book": bmap.get(e["book_id"]), "user_rating": rmap.get(e["book_id"])}
        for e in entries
        if e["book_id"] in bmap
    ]
    counts = {
        row["_id"]: row["count"]
        for row in db.reading_library.aggregate(
            [{"$match": {"user_id": uid}}, {"$group": {"_id": "$status", "count": {"$sum": 1}}}]
        )
    }
    return {
        "items": items,
        "counts": {
            "all": sum(counts.values()),
            "saved": counts.get("saved", 0),
            "want_to_read": counts.get("want_to_read", 0),
            "currently_reading": counts.get("currently_reading", 0),
            "completed": counts.get("completed", 0),
        },
    }


@router.post("/library")
def upsert_library_item(payload: LibraryUpsertRequest, user: dict = Depends(get_current_user)):
    db = get_db()
    uid = user["user_id"]
    if not db.books.find_one({"book_id": payload.book_id, "is_active": {"$ne": False}}):
        raise HTTPException(status_code=404, detail="Book not found.")
    now = datetime.now(timezone.utc)
    db.reading_library.update_one(
        {"user_id": uid, "book_id": payload.book_id},
        {"$set": {"status": payload.status, "updated_at": now}, "$setOnInsert": {"created_at": now}},
        upsert=True,
    )
    db.interaction_events.insert_one(
        {"user_id": uid, "book_id": payload.book_id, "event_type": f"library_{payload.status}", "created_at": now}
    )
    invalidate_user_rec_cache(uid)
    return {"ok": True, "book_id": payload.book_id, "status": payload.status}


@router.delete("/library/{book_id}")
def remove_library_item(book_id: str, user: dict = Depends(get_current_user)):
    db = get_db()
    uid = user["user_id"]
    db.reading_library.delete_one({"user_id": uid, "book_id": book_id})
    invalidate_user_rec_cache(uid)
    return {"ok": True, "book_id": book_id}
