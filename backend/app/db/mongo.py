"""MongoDB connection manager, 16-collection schema names, and idempotent index setup."""

from __future__ import annotations

from pymongo import ASCENDING, DESCENDING, TEXT, MongoClient
from pymongo.database import Database

from backend.app.core.config import settings

COLLECTIONS = (
    "users",
    "books",
    "authors",
    "genres",
    "user_preferences",
    "user_factors",
    "book_embeddings",
    "book_factors",
    "ratings",
    "reading_library",
    "interaction_events",
    "recommendation_cache",
    "model_versions",
    "ingestion_jobs",
    "evaluation_runs",
    "admin_audit_logs",
)

_client: MongoClient | None = None
_db: Database | None = None


def get_client() -> MongoClient:
    global _client
    if _client is None:
        _client = MongoClient(settings.mongodb_uri, serverSelectionTimeoutMS=5000, connectTimeoutMS=5000)
    return _client


def get_db() -> Database:
    global _db
    if _db is None:
        _db = get_client()[settings.mongodb_db]
    return _db


def ensure_indexes(db: Database | None = None) -> None:
    d = db if db is not None else get_db()

    # Users (zero default users — only real signups)
    d.users.create_index([("email", ASCENDING)], unique=True, name="uniq_email")
    d.users.create_index([("user_id", ASCENDING)], unique=True, name="uniq_user_id")

    # Books
    d.books.create_index([("book_id", ASCENDING)], unique=True, name="uniq_book_id")
    d.books.create_index([("catalogue_type", ASCENDING), ("status", ASCENDING)], name="idx_cat_status")
    d.books.create_index([("genres", ASCENDING)], name="idx_genres")
    d.books.create_index([("authors", ASCENDING)], name="idx_authors")
    d.books.create_index([("historical_ratings_count", DESCENDING)], name="idx_hist_pop")
    d.books.create_index(
        [("title", TEXT), ("authors", TEXT), ("genres", TEXT), ("description", TEXT)],
        name="idx_book_text_search",
        default_language="english",
    )

    # Authors & Genres
    d.authors.create_index([("author_id", ASCENDING)], unique=True, name="uniq_author_id")
    d.authors.create_index([("name", ASCENDING)], name="idx_author_name")
    d.genres.create_index([("name", ASCENDING)], unique=True, name="uniq_genre_name")

    # User preferences & factors
    d.user_preferences.create_index([("user_id", ASCENDING)], unique=True, name="uniq_pref_user")
    d.user_factors.create_index([("user_id", ASCENDING), ("model_version", ASCENDING)], unique=True, name="uniq_uf_ver")

    # Book embeddings & factors
    d.book_embeddings.create_index(
        [("book_id", ASCENDING), ("embedding_version", ASCENDING), ("model_name", ASCENDING)],
        unique=True,
        name="uniq_bemb_ver",
    )
    d.book_factors.create_index(
        [("book_id", ASCENDING), ("model_version", ASCENDING)],
        unique=True,
        name="uniq_bf_ver",
    )
    d.book_factors.create_index([("model_version", ASCENDING), ("catalogue_type", ASCENDING), ("validation_status", ASCENDING)], name="idx_bf_serve")

    # Ratings & Reading Library
    d.ratings.create_index([("user_id", ASCENDING), ("book_id", ASCENDING)], unique=True, name="uniq_user_book_rating")
    d.ratings.create_index([("book_id", ASCENDING)], name="idx_rating_book")
    d.reading_library.create_index([("user_id", ASCENDING), ("book_id", ASCENDING)], unique=True, name="uniq_user_book_lib")
    d.reading_library.create_index([("user_id", ASCENDING), ("status", ASCENDING)], name="idx_lib_status")

    # Events, Caches (TTL), Model Versions, Jobs, Evaluations, Audit Logs
    d.interaction_events.create_index([("user_id", ASCENDING), ("created_at", DESCENDING)], name="idx_events_user")
    d.recommendation_cache.create_index(
        [("user_id", ASCENDING), ("catalogue_type", ASCENDING), ("model_version", ASCENDING)],
        unique=True,
        name="uniq_rec_cache",
    )
    d.recommendation_cache.create_index([("expires_at", ASCENDING)], expireAfterSeconds=0, name="ttl_rec_cache")
    d.model_versions.create_index([("model_version", ASCENDING)], unique=True, name="uniq_model_version")
    d.ingestion_jobs.create_index([("job_id", ASCENDING)], unique=True, name="uniq_job_id")
    d.ingestion_jobs.create_index([("status", ASCENDING), ("created_at", DESCENDING)], name="idx_jobs_status")
    d.evaluation_runs.create_index([("run_id", ASCENDING)], unique=True, name="uniq_eval_run")
    d.admin_audit_logs.create_index([("created_at", DESCENDING)], name="idx_audit_time")


def ping_mongo() -> bool:
    try:
        get_client().admin.command("ping")
        return True
    except Exception:
        return False
