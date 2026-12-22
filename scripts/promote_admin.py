"""Explicit CLI tool to promote an ALREADY REGISTERED user account to admin.

Per BookVerse security spec:
- Zero default admin accounts exist.
- Never auto-promote the first signed-up user.
- Admin role is granted ONLY via this explicit local command.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone

from backend.app.db.mongo import get_db


def promote(email: str) -> None:
    db = get_db()
    norm = email.strip().lower()
    user = db.users.find_one({"email": norm})
    if not user:
        raise SystemExit(
            f"Error: No registered account found for '{norm}'. Register the account on BookVerse first."
        )
    now = datetime.now(timezone.utc)
    db.users.update_one({"user_id": user["user_id"]}, {"$set": {"role": "admin", "updated_at": now}})
    db.admin_audit_logs.insert_one(
        {
            "action": "promote_admin_cli",
            "actor_email": "local_cli",
            "target_user_id": user["user_id"],
            "target_email": norm,
            "details": "Explicit local CLI admin promotion.",
            "created_at": now,
        }
    )
    print(f"SUCCESS: Promoted '{norm}' (user_id={user['user_id']}) to role='admin'.")


def main():
    parser = argparse.ArgumentParser(description="Promote an already-registered BookVerse user to admin.")
    parser.add_argument("--email", required=True, help="Email of the already-registered account.")
    args = parser.parse_args()
    promote(args.email)


if __name__ == "__main__":
    main()
