"""Unit tests for BookVerse NLP, leakage checks, fold-in RLS, scoring, and auth security."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml.datasets.splits import assert_no_leakage
from ml.mappings.user_features import build_single_user_feature, build_user_feature_dim
from ml.nlp.text_prep import build_book_document, clean_text, is_valid_cover_url, tokenize_for_traditional
from ml.serving.fold_in import fold_in_user_factor, normalize_relative_match, score_candidates, top_k_indices


def test_clean_text_and_cover_validation():
    raw = "  <p>Hello &amp; <b>world</b>! Visit https://example.com</p>  "
    assert clean_text(raw) == "Hello & world! Visit"
    assert is_valid_cover_url("https://images.gr-assets.com/books/12345.jpg") is True
    assert is_valid_cover_url("https://s.gr-assets.com/assets/nophoto/book/111x148.png") is False
    assert is_valid_cover_url("") is False


def test_build_book_document_fallback():
    doc = build_book_document("Dune", authors=["Frank Herbert"], genres=["science fiction"], description="")
    assert "Title: Dune." in doc
    assert "Authors: Frank Herbert." in doc
    assert "Genres: science fiction." in doc
    toks = tokenize_for_traditional(doc)
    assert "dune" in toks and "herbert" in toks


def test_fold_in_matches_closed_form_rls():
    rng = np.random.default_rng(7)
    Q = rng.normal(size=(8, 6)).astype(np.float64)
    true_p = rng.normal(size=(6,)).astype(np.float64)
    r = Q @ true_p
    p_hat = fold_in_user_factor(Q, r, reg_lambda=1e-4)
    assert p_hat.shape == (6,)
    assert np.isfinite(p_hat).all()
    assert np.allclose(p_hat, true_p, atol=1e-2)


def test_scoring_and_monotonic_normalization():
    u = np.array([1.0, 0.0, 0.5], dtype=np.float32)
    Q = np.array([[0.1, 0.0, 0.0], [2.0, 0.0, 1.0], [1.0, 0.0, 0.2]], dtype=np.float32)
    scores = score_candidates(u, Q)
    order = top_k_indices(scores, 2)
    assert list(order) == [1, 2]
    norm = normalize_relative_match(scores)
    # Monotonic order preserved
    assert norm[1] >= norm[2] >= norm[0]


def test_user_feature_dimensions():
    g2i = {"fiction": 0, "fantasy": 1, "mystery": 2}
    vec = build_single_user_feature(
        book_emb_map={"b1": np.ones(8, dtype=np.float32)},
        book_genres_map={"b1": ["fantasy"]},
        genre_to_idx=g2i,
        emb_dim=8,
        rated_books=[("b1", 5.0)],
        favorite_genres=["fiction"],
    )
    assert vec.shape == (build_user_feature_dim(8, len(g2i)),)
    assert np.isfinite(vec).all()


def test_leakage_assertion_catches_overlap():
    train = pd.DataFrame({"user_idx": [1, 2], "book_id": ["b1", "b2"], "rating": [5, 4]})
    bad_val = pd.DataFrame({"user_idx": [1], "book_id": ["b1"], "rating": [5]})
    sup = pd.DataFrame({"user_idx": [], "book_id": [], "rating": []})
    with pytest.raises(AssertionError, match="LEAKAGE"):
        assert_no_leakage(
            train_df=train,
            warm_books={"b1", "b2"},
            cold_books={"b3"},
            warm_users={1, 2},
            cold_users={3},
            books_work_map={"b1": "w1", "b2": "w2", "b3": "w3"},
            scenarios={"warm_warm_val": bad_val},
            cold_support_df=sup,
        )


def test_argon2id_password_hashing():
    from backend.app.core.security import hash_password, verify_password

    h = hash_password("StrongTestPass123!")
    assert h.startswith("$argon2id$")
    assert verify_password("StrongTestPass123!", h) is True
    assert verify_password("WrongPassword!", h) is False
