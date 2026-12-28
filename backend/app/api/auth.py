"""Authentication endpoints: signup, login, logout, me, and password change.

Security guarantees:
- Zero default registered users or admins.
- Argon2id password hashing.
- HttpOnly JWT session cookie (plus Bearer token response field for API testing).
- First user is NEVER auto-promoted to admin.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from pydantic import BaseModel, EmailStr, Field

from backend.app.core.security import (
    clear_session_cookie,
    create_access_token,
    get_current_user,
    hash_password,
    set_session_cookie,
    verify_password,
)
from backend.app.db.mongo import get_db

router = APIRouter(prefix="/api/auth", tags=["auth"])


class SignupRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=100)
    email: EmailStr
    password: str = Field(..., min_length=8, max_length=128)
    confirm_password: str = Field(..., min_length=8, max_length=128)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=1, max_length=128)


class ChangePasswordRequest(BaseModel):
    current_password: str
    new_password: str = Field(..., min_length=8, max_length=128)


def _public_user(doc: dict) -> dict:
    return {
        "user_id": doc["user_id"],
        "name": doc["name"],
        "email": doc["email"],
        "role": doc.get("role", "user"),
        "onboarding_completed": bool(doc.get("onboarding_completed", False)),
        "theme_preference": doc.get("theme_preference", "dark"),
        "created_at": doc.get("created_at"),
    }


@router.post("/signup", status_code=status.HTTP_201_CREATED)
def signup(payload: SignupRequest, response: Response):
    if payload.password != payload.confirm_password:
        raise HTTPException(status_code=400, detail="Passwords do not match.")
    email = payload.email.strip().lower()
    db = get_db()
    if db.users.find_one({"email": email}):
        raise HTTPException(status_code=409, detail="An account with this email already exists.")

    now = datetime.now(timezone.utc)
    user_id = f"usr_{uuid.uuid4().hex[:16]}"
    user_doc = {
        "user_id": user_id,
        "name": payload.name.strip(),
        "email": email,
        "password_hash": hash_password(payload.password),
        "role": "user",  # Never auto-promote first user!
        "onboarding_completed": False,
        "theme_preference": "dark",
        "is_active": True,
        "created_at": now,
        "updated_at": now,
    }
    db.users.insert_one(user_doc)
    token = create_access_token(user_id, email, "user")
    set_session_cookie(response, token)
    return {"user": _public_user(user_doc), "access_token": token, "token_type": "bearer"}


@router.post("/login")
def login(payload: LoginRequest, response: Response):
    email = payload.email.strip().lower()
    db = get_db()
    user = db.users.find_one({"email": email})
    if not user or not verify_password(payload.password, user.get("password_hash", "")):
        raise HTTPException(status_code=401, detail="Invalid email or password.")
    if user.get("is_active") is False:
        raise HTTPException(status_code=403, detail="This account has been disabled.")

    now = datetime.now(timezone.utc)
    db.users.update_one({"user_id": user["user_id"]}, {"$set": {"last_login_at": now}})
    token = create_access_token(user["user_id"], user["email"], user.get("role", "user"))
    set_session_cookie(response, token)
    return {"user": _public_user(user), "access_token": token, "token_type": "bearer"}


@router.post("/logout")
def logout(response: Response):
    clear_session_cookie(response)
    return {"ok": True}


@router.get("/me")
def me(user: dict = Depends(get_current_user)):
    return {"user": _public_user(user)}


@router.get("/session")
def session_status(request: Request):
    """Non-erroring session check for browser initialization (avoids 401 console noise)."""
    from backend.app.core.security import _extract_token, decode_access_token

    tok = _extract_token(request)
    if not tok:
        return {"authenticated": False, "user": None}
    try:
        payload = decode_access_token(tok)
        uid = payload.get("sub")
        if not uid:
            return {"authenticated": False, "user": None}
        user = get_db().users.find_one({"user_id": uid, "is_active": {"$ne": False}})
        if not user:
            return {"authenticated": False, "user": None}
        return {"authenticated": True, "user": _public_user(user)}
    except Exception:
        return {"authenticated": False, "user": None}


@router.post("/change-password")
def change_password(payload: ChangePasswordRequest, user: dict = Depends(get_current_user)):
    db = get_db()
    raw = db.users.find_one({"user_id": user["user_id"]})
    if not raw or not verify_password(payload.current_password, raw.get("password_hash", "")):
        raise HTTPException(status_code=400, detail="Current password is incorrect.")
    db.users.update_one(
        {"user_id": user["user_id"]},
        {"$set": {"password_hash": hash_password(payload.new_password), "updated_at": datetime.now(timezone.utc)}},
    )
    return {"ok": True, "message": "Password updated successfully."}
