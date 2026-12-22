"""User profile, preferences, onboarding, and real onboarding catalogue options endpoints."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from backend.app.core.security import get_current_user
from backend.app.db.mongo import get_db
from backend.app.services.factors import compute_and_store_user_factor

router = APIRouter(prefix="/api", tags=["users & preferences"])


class UpdateProfileRequest(BaseModel):
    name: str | None = Field(None, min_length=2, max_length=100)
    theme_preference: Literal["dark", "light"] | None = None


class PreferencesRequest(BaseModel):
    favorite_genres: list[str] = Field(default_factory=list, max_length=25)
    favorite_authors: list[str] = Field(default_factory=list, max_length=20)
    favorite_books: list[str] = Field(default_factory=list, max_length=30)
    initial_ratings: dict[str, int] = Field(default_factory=dict)
    interest_text: str = Field(default="", max_length=600)


@router.get("/users/me")
def get_profile(user: dict = Depends(get_current_user)):
    db = get_db()
    uid = user["user_id"]
    prefs = db.user_preferences.find_one({"user_id": uid}, {"_id": 0}) or {}
    lib_counts = {
        row["_id"]: row["count"]
        for row in db.reading_library.aggregate(
            [{"$match": {"user_id": uid}}, {"$group": {"_id": "$status", "count": {"$sum": 1}}}]
        )
    }
    rating_stats = list(
        db.ratings.aggregate(
            [
                {"$match": {"user_id": uid}},
                {"$group": {"_id": None, "count": {"$sum": 1}, "avg": {"$avg": "$rating"}}},
            ]
        )
    )
    rating_dist = {
        str(row["_id"]): row["count"]
        for row in db.ratings.aggregate(
            [{"$match": {"user_id": uid}}, {"$group": {"_id": "$rating", "count": {"$sum": 1}}}]
        )
    }
    # Genre breakdown from user's library & ratings
    rated_bids = [r["book_id"] for r in db.ratings.find({"user_id": uid}, {"_id": 0, "book_id": 1}).limit(200)]
    genre_breakdown: dict[str, int] = {}
    if rated_bids:
        for b in db.books.find({"book_id": {"$in": rated_bids}}, {"_id": 0, "genres": 1}):
            for g in (b.get("genres") or [])[:3]:
                genre_breakdown[g] = genre_breakdown.get(g, 0) + 1

    uf = db.user_factors.find_one(
        {"user_id": uid, "validation_status": "valid"},
        {"_id": 0, "vector": 0},
        sort=[("updated_at", -1)],
    )
    return {
        "user": user,
        "preferences": prefs,
        "stats": {
            "library_counts": {
                "saved": lib_counts.get("saved", 0),
                "want_to_read": lib_counts.get("want_to_read", 0),
                "currently_reading": lib_counts.get("currently_reading", 0),
                "completed": lib_counts.get("completed", 0),
            },
            "total_library_items": sum(lib_counts.values()),
            "ratings_count": rating_stats[0]["count"] if rating_stats else 0,
            "avg_rating": round(float(rating_stats[0]["avg"]), 2) if rating_stats else None,
            "rating_distribution": rating_dist,
            "top_rated_genres": [
                {"genre": g, "count": c}
                for g, c in sorted(genre_breakdown.items(), key=lambda x: -x[1])[:8]
            ],
        },
        "factor_info": uf,
    }


@router.patch("/users/me")
def update_profile(payload: UpdateProfileRequest, user: dict = Depends(get_current_user)):
    db = get_db()
    updates = {"updated_at": datetime.now(timezone.utc)}
    if payload.name is not None:
        updates["name"] = payload.name.strip()
    if payload.theme_preference is not None:
        updates["theme_preference"] = payload.theme_preference
    db.users.update_one({"user_id": user["user_id"]}, {"$set": updates})
    fresh = db.users.find_one({"user_id": user["user_id"]}, {"_id": 0, "password_hash": 0})
    return {"user": fresh}


@router.get("/preferences/options")
def preference_options(
    q: str = Query(default="", max_length=100),
    genre: str = Query(default="", max_length=80),
):
    """Real genres, popular authors, and existing books for onboarding (no auth needed for genre preview, safe public metadata)."""
    db = get_db()
    genres = list(
        db.genres.find({}, {"_id": 0, "name": 1, "book_count": 1}).sort("book_count", -1).limit(30)
    )
    authors = list(
        db.authors.find({"name": {"$exists": True, "$ne": ""}}, {"_id": 0, "author_id": 1, "name": 1, "historical_ratings_count": 1})
        .sort("historical_ratings_count", -1)
        .limit(40)
    )
    book_q: dict = {"catalogue_type": "existing", "status": "ready", "is_active": {"$ne": False}}
    if q.strip():
        book_q["$or"] = [
            {"title": {"$regex": q.strip(), "$options": "i"}},
            {"authors": {"$regex": q.strip(), "$options": "i"}},
        ]
    if genre.strip():
        book_q["genres"] = genre.strip()
    starter_books = list(
        db.books.find(
            book_q,
            {
                "_id": 0,
                "book_id": 1,
                "title": 1,
                "authors": 1,
                "genres": 1,
                "cover_url": 1,
                "has_valid_cover": 1,
                "publication_year": 1,
                "historical_avg_rating": 1,
            },
        )
        .sort("historical_ratings_count", -1)
        .limit(24)
    )
    return {"genres": genres, "authors": authors, "starter_books": starter_books}


@router.get("/preferences/me")
def get_preferences(user: dict = Depends(get_current_user)):
    db = get_db()
    prefs = db.user_preferences.find_one({"user_id": user["user_id"]}, {"_id": 0}) or {
        "user_id": user["user_id"],
        "favorite_genres": [],
        "favorite_authors": [],
        "favorite_books": [],
        "interest_text": "",
    }
    return {"preferences": prefs}


def _save_preferences_and_recompute(user_id: str, payload: PreferencesRequest, complete_onboarding: bool) -> dict:
    if len(payload.favorite_genres) < 1 and not payload.favorite_books and not payload.initial_ratings and not payload.interest_text.strip():
        raise HTTPException(
            status_code=400,
            detail="Please select at least one favorite genre, book, or reading interest to personalize recommendations.",
        )

    db = get_db()
    now = datetime.now(timezone.utc)

    # Save any explicit onboarding book ratings (1..5)
    for bid, r_val in (payload.initial_ratings or {}).items():
        if not (1 <= int(r_val) <= 5):
            continue
        if db.books.find_one({"book_id": str(bid)}, {"_id": 1}):
            db.ratings.update_one(
                {"user_id": user_id, "book_id": str(bid)},
                {
                    "$set": {"rating": int(r_val), "source": "onboarding", "updated_at": now},
                    "$setOnInsert": {"created_at": now},
                },
                upsert=True,
            )

    pref_doc = {
        "user_id": user_id,
        "favorite_genres": [g.strip() for g in payload.favorite_genres if g.strip()],
        "favorite_authors": [a.strip() for a in payload.favorite_authors if a.strip()],
        "favorite_books": [str(b) for b in payload.favorite_books],
        "interest_text": payload.interest_text.strip(),
        "updated_at": now,
    }
    db.user_preferences.update_one({"user_id": user_id}, {"$set": pref_doc, "$setOnInsert": {"created_at": now}}, upsert=True)
    if complete_onboarding:
        db.users.update_one({"user_id": user_id}, {"$set": {"onboarding_completed": True, "updated_at": now}})

    factor_doc = compute_and_store_user_factor(user_id)
    factor_summary = {k: v for k, v in factor_doc.items() if k != "vector"}
    return {"preferences": pref_doc, "factor": factor_summary}


@router.post("/preferences/onboarding")
def complete_onboarding(payload: PreferencesRequest, user: dict = Depends(get_current_user)):
    return _save_preferences_and_recompute(user["user_id"], payload, complete_onboarding=True)


@router.put("/preferences/me")
def update_preferences(payload: PreferencesRequest, user: dict = Depends(get_current_user)):
    return _save_preferences_and_recompute(user["user_id"], payload, complete_onboarding=True)
