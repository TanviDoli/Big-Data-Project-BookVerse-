"""Comprehensive Playwright E2E test & visual screenshot suite for BookVerse.

Runs against the live Vite React frontend (http://localhost:5173) + FastAPI backend
(http://127.0.0.1:8000) + MongoDB feature store using Microsoft Edge via Playwright.

Captures real screenshots in `reports/screenshots/` and cleans up synthetic test
accounts/books afterward so zero default/test accounts remain in MongoDB.
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path

import pytest
from playwright.sync_api import sync_playwright

from backend.app.db.mongo import get_db

BASE_URL = os.getenv("BOOKVERSE_E2E_URL", "http://localhost:5173")
EDGE_PATH = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
SCREENSHOT_DIR = Path("reports/screenshots")


def _assert_no_horizontal_overflow(page) -> None:
    overflow = page.evaluate("() => document.documentElement.scrollWidth > window.innerWidth + 2")
    assert not overflow, f"Horizontal overflow detected on {page.url}"


def test_bookverse_full_e2e_and_screenshots():
    if not Path(EDGE_PATH).exists():
        pytest.skip("Microsoft Edge executable not found for headless Playwright.")

    SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
    db = get_db()
    tag = uuid.uuid4().hex[:8]
    u1_email = f"e2e_scifi_{tag}@example.com"
    u2_email = f"e2e_poetry_{tag}@example.com"
    password = "E2ePassword123!"
    created_book_title = f"E2E Nebula Horizons {tag}"

    console_errors: list[str] = []
    page_errors: list[str] = []
    bad_responses: list[str] = []

    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=EDGE_PATH, headless=True)
        context = browser.new_context(viewport={"width": 1280, "height": 820})
        page = context.new_page()

        page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
        page.on("pageerror", lambda err: page_errors.append(str(err)))
        page.on(
            "response",
            lambda res: bad_responses.append(f"{res.status} {res.url}")
            if res.status >= 400 and "/api/auth/me" not in res.url
            else None,
        )

        try:
            # 1. Public Landing Page (Dark & Light themes + Mobile check)
            page.goto(BASE_URL, wait_until="networkidle")
            page.wait_for_selector("text=Your next favourite book")
            page.wait_for_selector("section img", timeout=10000)
            page.wait_for_timeout(500)
            _assert_no_horizontal_overflow(page)
            page.screenshot(path=str(SCREENSHOT_DIR / "01_landing_dark.png"), full_page=False)

            # Toggle to Light theme
            page.get_by_label("Toggle theme").click()
            page.wait_for_timeout(300)
            page.screenshot(path=str(SCREENSHOT_DIR / "02_landing_light.png"), full_page=False)

            # Mobile viewport check
            page.set_viewport_size({"width": 390, "height": 844})
            page.wait_for_timeout(200)
            _assert_no_horizontal_overflow(page)
            page.screenshot(path=str(SCREENSHOT_DIR / "03_landing_mobile.png"), full_page=False)

            # Back to desktop + Dark theme
            page.set_viewport_size({"width": 1280, "height": 820})
            page.get_by_label("Toggle theme").click()
            page.wait_for_timeout(200)

            # 2. Sign up User A
            page.get_by_role("link", name="Find my next read").click()
            page.wait_for_url("**/signup")
            page.get_by_placeholder("Aarav Sharma").fill("E2E SciFi Reader")
            page.get_by_placeholder("reader@example.com").fill(u1_email)
            page.get_by_placeholder("Create a strong password").fill(password)
            page.get_by_placeholder("Repeat your password").fill(password)
            page.get_by_role("button", name="Sign up & personalize").click()
            page.wait_for_url("**/onboarding")
            page.wait_for_selector("text=What do you love reading?")

            # 3. Onboarding Step 1 -> Step 2 -> Step 3 -> Finish
            page.get_by_role("button", name="fiction", exact=True).click()
            page.get_by_role("button", name="mystery, thriller, crime", exact=True).click()
            page.screenshot(path=str(SCREENSHOT_DIR / "04_onboarding.png"), full_page=False)
            page.get_by_role("button", name="Continue").click()
            page.get_by_placeholder("Share moods, themes, pacing, or topics you enjoy...").fill(
                "hard science fiction space opera astrophysics"
            )
            page.get_by_role("button", name="Continue").click()
            page.get_by_role("button", name="Show my new books").click()
            page.wait_for_url("**/home")
            page.wait_for_selector("text=Top matched new books")
            page.wait_for_selector("article")
            _assert_no_horizontal_overflow(page)
            page.screenshot(path=str(SCREENSHOT_DIR / "05_home_new_books.png"), full_page=False)

            u1_first_href = page.locator("article a").first.get_attribute("href")
            u1_top5_hrefs = [page.locator("article a").nth(i).get_attribute("href") for i in range(5)]

            # 4. Explore existing books & switch back
            page.get_by_role("button", name="Explore existing books").click()
            page.wait_for_selector("text=Existing books catalogue")
            page.wait_for_selector("article")
            page.screenshot(path=str(SCREENSHOT_DIR / "06_home_explore_existing.png"), full_page=False)
            page.get_by_role("button", name="Back to new books").click()
            page.wait_for_selector("text=Top matched new books")

            # 5. Book Detail page -> Rate 5 stars -> Set Want to read
            page.locator("article a").first.click()
            page.wait_for_url("**/books/**")
            page.wait_for_selector("text=Why this book may match you")
            page.get_by_label("Rate 5 stars").click()
            page.wait_for_timeout(400)
            page.get_by_role("button", name="Want to read").click()
            page.wait_for_timeout(400)
            page.screenshot(path=str(SCREENSHOT_DIR / "07_book_detail.png"), full_page=False)

            # 6. My Library persistence
            page.get_by_role("link", name="My Library").click()
            page.wait_for_url("**/library")
            page.wait_for_selector("text=Want to read")
            page.wait_for_timeout(400)
            page.screenshot(path=str(SCREENSHOT_DIR / "08_my_library.png"), full_page=False)

            # 7. Profile page
            page.get_by_role("link", name="Profile").click()
            page.wait_for_url("**/profile")
            page.wait_for_selector("text=Profile & Preferences")
            page.wait_for_timeout(400)
            page.screenshot(path=str(SCREENSHOT_DIR / "09_profile.png"), full_page=False)

            # 8. Regular user denied /admin (redirected to /home)
            page.goto(f"{BASE_URL}/admin", wait_until="networkidle")
            page.wait_for_url("**/home")

            # 9. Log out & sign up User B with different preferences -> verify different rankings
            page.get_by_role("button", name="Log out").click()
            page.wait_for_url(f"{BASE_URL}/")
            page.get_by_role("link", name="Sign up").click()
            page.wait_for_url("**/signup")
            page.get_by_placeholder("Aarav Sharma").fill("E2E Poetry Reader")
            page.get_by_placeholder("reader@example.com").fill(u2_email)
            page.get_by_placeholder("Create a strong password").fill(password)
            page.get_by_placeholder("Repeat your password").fill(password)
            page.get_by_role("button", name="Sign up & personalize").click()
            page.wait_for_url("**/onboarding")
            page.get_by_role("button", name="poetry", exact=True).click()
            page.get_by_role("button", name="Continue").click()
            page.get_by_placeholder("Share moods, themes, pacing, or topics you enjoy...").fill(
                "lyrical poems classical sonnets romantic verse"
            )
            page.get_by_role("button", name="Continue").click()
            page.get_by_role("button", name="Show my new books").click()
            page.wait_for_url("**/home")
            page.wait_for_selector("article")
            u2_top5_hrefs = [page.locator("article a").nth(i).get_attribute("href") for i in range(5)]
            assert u1_top5_hrefs != u2_top5_hrefs, "Different preferences must yield different personalized rankings in UI!"

            # 10. Promote User A in MongoDB, log in as User A, open /admin, add new book
            page.get_by_role("button", name="Log out").click()
            db.users.update_one({"email": u1_email}, {"$set": {"role": "admin"}})
            page.get_by_role("link", name="Log in").click()
            page.wait_for_url("**/login")
            page.get_by_placeholder("reader@example.com").fill(u1_email)
            page.get_by_placeholder("Your password").fill(password)
            page.get_by_role("button", name="Log in").click()
            page.wait_for_url("**/home")
            page.get_by_role("link", name="Admin").click()
            page.wait_for_url("**/admin")
            page.wait_for_selector("text=Admin Console")
            page.get_by_role("button", name="Add new book").click()
            page.get_by_placeholder("Title *").fill(created_book_title)
            page.get_by_placeholder("Authors (comma separated) *").fill("Elena Vance")
            page.get_by_placeholder("Genres (comma separated) *").fill("fiction")
            page.get_by_placeholder("Description").fill("An interstellar mystery set on a deep-space observatory.")
            page.get_by_role("button", name="Add & generate factor").click()
            page.wait_for_selector("text=Registered Users", timeout=10000)
            page.wait_for_timeout(500)
            page.screenshot(path=str(SCREENSHOT_DIR / "10_admin_console.png"), full_page=False)

            assert not page_errors, f"Uncaught page errors: {page_errors}"
            assert not console_errors, f"Console errors: {console_errors}"
            assert not bad_responses, f"Failed network responses: {bad_responses}"
        finally:
            browser.close()
            # Clean up temporary E2E test records
            uids = [u["user_id"] for u in db.users.find({"email": {"$in": [u1_email, u2_email]}}, {"user_id": 1})]
            if uids:
                db.users.delete_many({"user_id": {"$in": uids}})
                db.user_preferences.delete_many({"user_id": {"$in": uids}})
                db.user_factors.delete_many({"user_id": {"$in": uids}})
                db.ratings.delete_many({"user_id": {"$in": uids}})
                db.reading_library.delete_many({"user_id": {"$in": uids}})
                db.recommendation_cache.delete_many({"user_id": {"$in": uids}})
                db.interaction_events.delete_many({"user_id": {"$in": uids}})
            bdoc = db.books.find_one({"title": created_book_title}, {"book_id": 1})
            if bdoc:
                bid = bdoc["book_id"]
                db.books.delete_one({"book_id": bid})
                db.book_embeddings.delete_many({"book_id": bid})
                db.book_factors.delete_many({"book_id": bid})
                db.ingestion_jobs.delete_many({"book_id": bid})
                db.admin_audit_logs.delete_many({"target_id": bid})
