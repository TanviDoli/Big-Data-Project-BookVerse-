"""Backend configuration loaded from environment variables (.env)."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)


class Settings:
    app_env: str = os.getenv("APP_ENV", "development")
    app_name: str = os.getenv("APP_NAME", "BookVerse")
    secret_key: str = os.getenv("SECRET_KEY", "")
    access_token_expire_minutes: int = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "1440"))
    cookie_name: str = "bv_session"
    cookie_secure: bool = os.getenv("COOKIE_SECURE", "false").lower() == "true"
    cookie_samesite: str = os.getenv("COOKIE_SAMESITE", "lax")
    cors_origins: list[str] = [
        o.strip()
        for o in os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
        if o.strip()
    ]

    mongodb_uri: str = os.getenv("MONGODB_URI", "mongodb://127.0.0.1:27017")
    mongodb_db: str = os.getenv("MONGODB_DB", "bookverse")

    fold_in_min_ratings: int = int(os.getenv("FOLD_IN_MIN_RATINGS", "5"))
    fold_in_lambda: float = float(os.getenv("FOLD_IN_LAMBDA", "1.0"))
    rec_cache_ttl_seconds: int = int(os.getenv("REC_CACHE_TTL_SECONDS", "3600"))
    auth_rate_limit: str = os.getenv("AUTH_RATE_LIMIT", "20/minute")

    active_manifest_path: Path = PROJECT_ROOT / "artifacts" / "manifests" / "active_manifest.json"


settings = Settings()
if not settings.secret_key or settings.secret_key == "CHANGE_ME_TO_A_RANDOM_64_HEX_STRING":
    raise RuntimeError("SECRET_KEY must be set to a strong random value in .env")
