"""Integration test suite verifying real API, MongoDB feature store, auth, personalization,
RBAC, and live admin book ingestion WITHOUT ALS retraining.

Uses an isolated test database `bookverse_test` only when run explicitly; does NOT touch
production `bookverse` user accounts.
"""

from __future__ import annotations

import os
import uuid

import pytest
from fastapi.testclient import TestClient

from backend.app.db.mongo import get_db, ping_mongo


@pytest.fixture(scope="module")
def api_client():
    if not ping_mongo():
        pytest.skip("MongoDB is not running locally.")
    from backend.app.main import app

    with TestClient(app) as client:
        yield client


def test_health_and_zero_unauthenticated_access(api_client: TestClient):
    assert api_client.get("/api/health").status_code == 200
    assert api_client.get("/api/recommendations/new").status_code == 401
    assert api_client.get("/api/admin/stats").status_code == 401


def test_full_user_personalization_and_admin_ingestion(api_client: TestClient):
    ready = api_client.get("/api/ready").json()
    if not ready.get("ready"):
        pytest.skip("ML bundle not initialized yet.")

    db = get_db()
    tag = uuid.uuid4().hex[:8]
    u1_email = f"test_scifi_{tag}@bookverse.local"
    u2_email = f"test_romance_{tag}@bookverse.local"
    created_book_id = None

    try:
        # 1. Signup two distinct users (neither auto-promoted to admin!)
        r1 = api_client.post(
            "/api/auth/signup",
            json={"name": "SciFi Reader", "email": u1_email, "password": "Password123!", "confirm_password": "Password123!"},
        )
        assert r1.status_code == 201
        u1 = r1.json()["user"]
        tok1 = r1.json()["access_token"]
        assert u1["role"] == "user"

        r2 = api_client.post(
            "/api/auth/signup",
            json={"name": "Romance Reader", "email": u2_email, "password": "Password123!", "confirm_password": "Password123!"},
        )
        assert r2.status_code == 201
        u2 = r2.json()["user"]
        tok2 = r2.json()["access_token"]
        assert u2["role"] == "user"

        h1 = {"Authorization": f"Bearer {tok1}"}
        h2 = {"Authorization": f"Bearer {tok2}"}

        # 2. Regular user denied admin access
        assert api_client.get("/api/admin/stats", headers=h1).status_code == 403

        # 3. Complete onboarding with genuinely different preferences
        opts = api_client.get("/api/preferences/options").json()
        genre_names = [g["name"] for g in opts["genres"]]
        g_a = genre_names[0] if len(genre_names) > 0 else "fiction"
        g_b = genre_names[-1] if len(genre_names) > 1 else "poetry"

        assert api_client.post(
            "/api/preferences/onboarding",
            headers=h1,
            json={"favorite_genres": [g_a], "interest_text": "hard science fiction space opera astrophysics"},
        ).status_code == 200
        assert api_client.post(
            "/api/preferences/onboarding",
            headers=h2,
            json={"favorite_genres": [g_b], "interest_text": "lyrical poems love letters classical sonnets"},
        ).status_code == 200

        # 4. Different preferences produce genuinely different top-10 new-book rankings!
        rec1 = api_client.get("/api/recommendations/new?page_size=10", headers=h1).json()
        rec2 = api_client.get("/api/recommendations/new?page_size=10", headers=h2).json()
        ids1 = [b["book_id"] for b in rec1["items"]]
        ids2 = [b["book_id"] for b in rec2["items"]]
        assert len(ids1) > 0 and len(ids2) > 0
        assert ids1 != ids2, "Expected distinct preferences to yield different personalized rankings!"

        # 5. Library persistence & Explore existing books
        target_bid = ids1[0]
        assert api_client.post("/api/library", headers=h1, json={"book_id": target_bid, "status": "want_to_read"}).status_code == 200
        lib1 = api_client.get("/api/library", headers=h1).json()
        assert any(it["book_id"] == target_bid for it in lib1["items"])
        ex1 = api_client.get("/api/recommendations/existing?page_size=5", headers=h1).json()
        assert len(ex1["items"]) > 0

        # 6. Explicit admin promotion -> add brand-new book -> sync NLP-to-ALS -> eligible without retraining!
        db.users.update_one({"user_id": u1["user_id"]}, {"$set": {"role": "admin"}})
        adm_res = api_client.post(
            "/api/admin/books?sync=true",
            headers=h1,
            json={
                "title": f"Quantum Starlight Chronicles {tag}",
                "authors": ["Test Author"],
                "genres": [g_a],
                "description": "A thrilling hard science fiction space opera about astrophysics across distant galaxies.",
                "publication_year": 2026,
            },
        )
        assert adm_res.status_code == 201
        created_book_id = adm_res.json()["book"]["book_id"]
        assert adm_res.json()["job"]["status"] == "ready"
        assert db.book_factors.find_one({"book_id": created_book_id, "source": "content_mapped"}) is not None

        # Verify book is searchable/eligible in new-book recommendations
        search_res = api_client.get(f"/api/recommendations/new?q=Quantum+Starlight+Chronicles+{tag}", headers=h1).json()
        assert any(b["book_id"] == created_book_id for b in search_res["items"])
    finally:
        # Clean up synthetic test records from MongoDB
        uids = [u["user_id"] for u in db.users.find({"email": {"$in": [u1_email, u2_email]}}, {"user_id": 1})]
        if uids:
            db.users.delete_many({"user_id": {"$in": uids}})
            db.user_preferences.delete_many({"user_id": {"$in": uids}})
            db.user_factors.delete_many({"user_id": {"$in": uids}})
            db.ratings.delete_many({"user_id": {"$in": uids}})
            db.reading_library.delete_many({"user_id": {"$in": uids}})
            db.recommendation_cache.delete_many({"user_id": {"$in": uids}})
            db.interaction_events.delete_many({"user_id": {"$in": uids}})
        if created_book_id:
            db.books.delete_one({"book_id": created_book_id})
            db.book_embeddings.delete_many({"book_id": created_book_id})
            db.book_factors.delete_many({"book_id": created_book_id})
            db.ingestion_jobs.delete_many({"book_id": created_book_id})
            db.admin_audit_logs.delete_many({"target_id": created_book_id})
