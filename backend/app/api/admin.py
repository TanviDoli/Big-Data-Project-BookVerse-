"""Protected Admin Dashboard API (RBAC `role == "admin"` strictly enforced).

Exposes real counts, books CRUD with live NLP-to-ALS ingestion jobs (NO ALS retraining),
job retry, model status, user management (no password hashes!), and audit logs.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from backend.app.core.security import require_admin
from backend.app.db.mongo import get_db, ping_mongo
from backend.app.services.factors import invalidate_all_rec_cache
from backend.app.services.ingestion import enqueue_book_ingestion
from backend.app.services.state import runtime

router = APIRouter(prefix="/api/admin", tags=["admin"])


class AdminBookCreate(BaseModel):
    title: str = Field(..., min_length=1, max_length=250)
    authors: list[str] = Field(..., min_length=1, max_length=10)
    genres: list[str] = Field(..., min_length=1, max_length=12)
    description: str = Field(default="", max_length=5000)
    cover_url: str = Field(default="", max_length=600)
    isbn: str = Field(default="", max_length=32)
    isbn13: str = Field(default="", max_length=32)
    publication_year: int | None = Field(default=None, ge=1000, le=2100)
    language_code: str = Field(default="eng", max_length=16)
    publisher: str = Field(default="", max_length=150)
    series: list[str] = Field(default_factory=list, max_length=5)
    num_pages: int | None = Field(default=None, ge=1, le=20000)


class AdminBookUpdate(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=250)
    authors: list[str] | None = None
    genres: list[str] | None = None
    description: str | None = None
    cover_url: str | None = None
    isbn: str | None = None
    isbn13: str | None = None
    publication_year: int | None = Field(default=None, ge=1000, le=2100)
    language_code: str | None = None
    publisher: str | None = None
    series: list[str] | None = None
    num_pages: int | None = Field(default=None, ge=1, le=20000)
    is_active: bool | None = None


def _audit(db, actor: dict, action: str, target_id: str, details: str) -> None:
    db.admin_audit_logs.insert_one(
        {
            "action": action,
            "actor_user_id": actor["user_id"],
            "actor_email": actor["email"],
            "target_id": target_id,
            "details": details,
            "created_at": datetime.now(timezone.utc),
        }
    )


@router.get("/stats")
def admin_stats(admin: dict = Depends(require_admin)):
    db = get_db()
    job_counts = {
        row["_id"]: row["count"]
        for row in db.ingestion_jobs.aggregate([{"$group": {"_id": "$status", "count": {"$sum": 1}}}])
    }
    return {
        "users_total": db.users.count_documents({}),
        "users_active": db.users.count_documents({"is_active": {"$ne": False}}),
        "books_total": db.books.count_documents({}),
        "books_new": db.books.count_documents({"catalogue_type": "new", "is_active": {"$ne": False}}),
        "books_existing": db.books.count_documents({"catalogue_type": "existing", "is_active": {"$ne": False}}),
        "books_disabled": db.books.count_documents({"is_active": False}),
        "ratings_website_total": db.ratings.count_documents({}),
        "library_items_total": db.reading_library.count_documents({}),
        "factors_total": db.book_factors.count_documents({}),
        "embeddings_total": db.book_embeddings.count_documents({}),
        "ingestion_jobs": {
            "pending": job_counts.get("pending", 0),
            "processing": job_counts.get("processing", 0),
            "ready": job_counts.get("ready", 0),
            "failed": job_counts.get("failed", 0),
        },
        "active_model": runtime.bundle.manifest if runtime.ready and runtime.bundle else None,
        "system_health": {
            "mongodb": ping_mongo(),
            "ml_bundle_ready": runtime.ready,
            "ml_error": runtime.init_error,
        },
    }


@router.get("/books")
def admin_list_books(
    q: str = Query(default="", max_length=120),
    catalogue: str = Query(default="all", pattern="^(all|new|existing)$"),
    status: str = Query(default="all", pattern="^(all|pending|processing|ready|failed)$"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=25, ge=1, le=100),
    admin: dict = Depends(require_admin),
):
    db = get_db()
    query: dict[str, Any] = {}
    if catalogue in ("new", "existing"):
        query["catalogue_type"] = catalogue
    if status != "all":
        query["status"] = status
    if q.strip():
        query["$or"] = [
            {"title": {"$regex": q.strip(), "$options": "i"}},
            {"authors": {"$regex": q.strip(), "$options": "i"}},
            {"book_id": q.strip()},
        ]
    total = db.books.count_documents(query)
    items = list(
        db.books.find(query, {"_id": 0})
        .sort("updated_at", -1)
        .skip((page - 1) * page_size)
        .limit(page_size)
    )
    return {"items": items, "total": total, "page": page, "page_size": page_size}


@router.post("/books", status_code=201)
def admin_create_book(
    payload: AdminBookCreate,
    sync: bool = Query(default=False, description="Run embedding & factor generation synchronously (useful for tests)."),
    admin: dict = Depends(require_admin),
):
    db = get_db()
    now = datetime.now(timezone.utc)
    book_id = f"bv_new_{uuid.uuid4().hex[:10]}"
    cover = payload.cover_url.strip()
    has_valid_cover = cover.startswith(("http://", "https://")) and "nophoto" not in cover.lower()
    doc = {
        "book_id": book_id,
        "goodreads_book_id": None,
        "work_id": book_id,
        "title": payload.title.strip(),
        "description": payload.description.strip(),
        "authors": [a.strip() for a in payload.authors if a.strip()],
        "author_ids": [],
        "genres": [g.strip() for g in payload.genres if g.strip()],
        "series": [s.strip() for s in payload.series if s.strip()],
        "isbn": payload.isbn.strip(),
        "isbn13": payload.isbn13.strip(),
        "publication_year": payload.publication_year,
        "publisher": payload.publisher.strip(),
        "language_code": payload.language_code.strip().lower(),
        "num_pages": payload.num_pages,
        "cover_url": cover if has_valid_cover else "",
        "has_valid_cover": has_valid_cover,
        "catalogue_type": "new",
        "origin": "admin_manual",
        "status": "pending",
        "is_active": True,
        "historical_avg_rating": None,
        "historical_ratings_count": 0,
        "website_avg_rating": None,
        "website_ratings_count": 0,
        "split_role": "admin_added",
        "created_at": now,
        "updated_at": now,
    }
    db.books.insert_one(doc)
    _audit(db, admin, "create_book", book_id, f"Added new book '{doc['title']}' and queued NLP-to-ALS mapping.")
    job = enqueue_book_ingestion(book_id, admin["email"], reason="manual_add", sync=sync)
    fresh = db.books.find_one({"book_id": book_id}, {"_id": 0})
    return {"book": fresh, "job": job}


@router.patch("/books/{book_id}")
def admin_update_book(
    book_id: str,
    payload: AdminBookUpdate,
    sync: bool = Query(default=False),
    admin: dict = Depends(require_admin),
):
    db = get_db()
    existing = db.books.find_one({"book_id": book_id})
    if not existing:
        raise HTTPException(status_code=404, detail="Book not found.")

    updates: dict[str, Any] = {"updated_at": datetime.now(timezone.utc)}
    data = payload.model_dump(exclude_none=True)
    if "cover_url" in data:
        cover = data["cover_url"].strip()
        updates["cover_url"] = cover
        updates["has_valid_cover"] = cover.startswith(("http://", "https://")) and "nophoto" not in cover.lower()
        data.pop("cover_url")
    updates.update(data)

    regen_fields = {"title", "authors", "genres", "description", "language_code", "publisher", "series"}
    needs_regen = bool(regen_fields & set(data.keys()))
    db.books.update_one({"book_id": book_id}, {"$set": updates})
    _audit(db, admin, "update_book", book_id, f"Updated fields: {sorted(updates.keys())}")

    job = None
    if needs_regen:
        job = enqueue_book_ingestion(book_id, admin["email"], reason="metadata_edit", sync=sync)
    elif "is_active" in updates and runtime.cache is not None:
        runtime.cache.refresh()
        invalidate_all_rec_cache()

    fresh = db.books.find_one({"book_id": book_id}, {"_id": 0})
    return {"book": fresh, "job": job}


@router.delete("/books/{book_id}")
def admin_disable_book(book_id: str, admin: dict = Depends(require_admin)):
    """Safe deletion policy: soft-disable so historical user ratings & library entries stay intact."""
    db = get_db()
    res = db.books.update_one({"book_id": book_id}, {"$set": {"is_active": False, "updated_at": datetime.now(timezone.utc)}})
    if res.matched_count == 0:
        raise HTTPException(status_code=404, detail="Book not found.")
    if runtime.cache is not None:
        runtime.cache.refresh()
    invalidate_all_rec_cache()
    _audit(db, admin, "disable_book", book_id, "Soft-disabled book (safe deletion policy).")
    return {"ok": True, "book_id": book_id, "is_active": False}


@router.get("/jobs")
def admin_list_jobs(limit: int = Query(default=40, ge=1, le=200), admin: dict = Depends(require_admin)):
    db = get_db()
    jobs = list(db.ingestion_jobs.find({}, {"_id": 0}).sort("created_at", -1).limit(limit))
    return {"items": jobs}


@router.post("/jobs/{job_id}/retry")
def admin_retry_job(job_id: str, sync: bool = Query(default=False), admin: dict = Depends(require_admin)):
    db = get_db()
    old = db.ingestion_jobs.find_one({"job_id": job_id})
    if not old:
        raise HTTPException(status_code=404, detail="Job not found.")
    _audit(db, admin, "retry_job", job_id, f"Retried ingestion for book {old['book_id']}.")
    job = enqueue_book_ingestion(old["book_id"], admin["email"], reason="retry", sync=sync)
    return {"job": job}


@router.get("/models")
def admin_list_models(admin: dict = Depends(require_admin)):
    db = get_db()
    models = list(db.model_versions.find({}, {"_id": 0}).sort("imported_at", -1))
    return {"items": models}


@router.get("/users")
def admin_list_users(admin: dict = Depends(require_admin)):
    db = get_db()
    users = list(
        db.users.find({}, {"_id": 0, "password_hash": 0}).sort("created_at", -1).limit(200)
    )
    return {"items": users}


@router.get("/audit-logs")
def admin_audit_logs(limit: int = Query(default=60, ge=1, le=300), admin: dict = Depends(require_admin)):
    db = get_db()
    logs = list(db.admin_audit_logs.find({}, {"_id": 0}).sort("created_at", -1).limit(limit))
    return {"items": logs}
