"""BookVerse FastAPI Application Entrypoint."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from backend.app.api import admin, auth, books, library, recommendations, users
from backend.app.core.config import settings
from backend.app.db.mongo import ensure_indexes, ping_mongo
from backend.app.services.state import runtime

limiter = Limiter(key_func=get_remote_address)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: ensure MongoDB indexes & load trained ML bundle (NO retraining!)
    if ping_mongo():
        ensure_indexes()
        runtime.initialize()
    yield


app = FastAPI(
    title="BookVerse API",
    description="Cold-Start-Robust Hybrid ALS Recommendation Platform with Content Embeddings in MongoDB.",
    version="1.0.0",
    lifespan=lifespan,
)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router)
app.include_router(users.router)
app.include_router(books.router)
app.include_router(recommendations.router)
app.include_router(library.router)
app.include_router(admin.router)


@app.get("/api/health")
def health():
    return {"status": "ok", "service": settings.app_name}


@app.get("/api/ready")
def ready():
    mongo_ok = ping_mongo()
    return {
        "ready": mongo_ok and runtime.ready,
        "mongodb": mongo_ok,
        "ml_bundle_ready": runtime.ready,
        "model_version": runtime.bundle.model_version if runtime.bundle else None,
        "error": runtime.init_error,
    }
