"""Application runtime state holding the loaded ML ServingBundle and factor index cache.

Reads actual factor vectors and embeddings from MongoDB so the recommendation engine
truly uses MongoDB as its operational feature store while keeping vectorized NumPy
scoring matrices cached in RAM and version-invalidated on book ingestion / model switches.
"""

from __future__ import annotations

import threading
import time
from typing import Any

import numpy as np

from backend.app.core.config import settings
from backend.app.db.mongo import get_db
from ml.serving.bundle import ServingBundle


class FeatureStoreCache:
    """In-memory NumPy matrix cache backed directly by MongoDB `book_factors`."""

    def __init__(self, bundle: ServingBundle):
        self.bundle = bundle
        self.lock = threading.Lock()
        self.loaded_at: float = 0.0
        self.model_version: str = bundle.model_version
        self.new_book_ids: list[str] = []
        self.new_matrix: np.ndarray = np.zeros((0, bundle.rank), dtype=np.float32)
        self.existing_book_ids: list[str] = []
        self.existing_matrix: np.ndarray = np.zeros((0, bundle.rank), dtype=np.float32)
        self.warm_factor_map: dict[str, np.ndarray] = {}
        self.refresh()

    def refresh(self) -> dict[str, Any]:
        t0 = time.time()
        db = get_db()
        mv = self.bundle.model_version
        rank = self.bundle.rank

        # Determine active ready books from MongoDB
        ready_books = {
            doc["book_id"]: doc["catalogue_type"]
            for doc in db.books.find(
                {"status": "ready", "is_active": {"$ne": False}},
                {"_id": 0, "book_id": 1, "catalogue_type": 1},
            )
        }

        new_ids, new_vecs = [], []
        ex_ids, ex_vecs = [], []
        warm_map: dict[str, np.ndarray] = {}

        cursor = db.book_factors.find(
            {"model_version": mv, "validation_status": "valid"},
            {"_id": 0, "book_id": 1, "vector": 1, "catalogue_type": 1, "source": 1},
        )
        for doc in cursor:
            bid = doc["book_id"]
            if bid not in ready_books:
                continue
            vec = np.asarray(doc["vector"], dtype=np.float32)
            if vec.shape != (rank,) or not np.isfinite(vec).all():
                continue
            cat = ready_books[bid]
            if cat == "new":
                new_ids.append(bid)
                new_vecs.append(vec)
            else:
                ex_ids.append(bid)
                ex_vecs.append(vec)
                if doc.get("source") == "als_trained":
                    warm_map[bid] = vec

        with self.lock:
            self.new_book_ids = new_ids
            self.new_matrix = np.vstack(new_vecs).astype(np.float32) if new_vecs else np.zeros((0, rank), dtype=np.float32)
            self.existing_book_ids = ex_ids
            self.existing_matrix = np.vstack(ex_vecs).astype(np.float32) if ex_vecs else np.zeros((0, rank), dtype=np.float32)
            self.warm_factor_map = warm_map
            self.loaded_at = time.time()

        return {
            "model_version": mv,
            "new_books": len(new_ids),
            "existing_books": len(ex_ids),
            "refresh_ms": round((time.time() - t0) * 1000.0, 2),
        }

    def snapshot(self, catalogue_type: str) -> tuple[list[str], np.ndarray]:
        with self.lock:
            if catalogue_type == "new":
                return list(self.new_book_ids), self.new_matrix.copy()
            return list(self.existing_book_ids), self.existing_matrix.copy()


class AppRuntime:
    def __init__(self):
        self.bundle: ServingBundle | None = None
        self.cache: FeatureStoreCache | None = None
        self.init_error: str | None = None

    def initialize(self) -> None:
        try:
            self.bundle = ServingBundle(settings.active_manifest_path)
            self.cache = FeatureStoreCache(self.bundle)
            self.init_error = None
        except Exception as exc:
            self.init_error = str(exc)
            self.bundle = None
            self.cache = None

    @property
    def ready(self) -> bool:
        return self.bundle is not None and self.cache is not None


runtime = AppRuntime()
