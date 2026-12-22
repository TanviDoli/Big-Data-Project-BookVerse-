"""Shared user-preference feature builder used identically in training, eval, and live serving.

Combines:
1. Rating-weighted pooled book content embedding (mean centered around 3.0 -> positive/negative signal)
2. Normalized genre preference multi-hot vector (from onboarding favorite genres + rated books' genres)
3. Availability & confidence mask: [has_books, has_genres, log1p(n_books)/3, avg_rating_norm]
"""

from __future__ import annotations

import numpy as np


def build_single_user_feature(
    book_emb_map: dict[str, np.ndarray],
    book_genres_map: dict[str, list[str]],
    genre_to_idx: dict[str, int],
    emb_dim: int,
    rated_books: list[tuple[str, float]] | None = None,
    favorite_genres: list[str] | None = None,
    interest_emb: np.ndarray | None = None,
) -> np.ndarray:
    """Return fixed-length float32 feature vector z_u matching user mapper training inputs."""
    n_genres = len(genre_to_idx)
    pooled_emb = np.zeros(emb_dim, dtype=np.float32)
    genre_vec = np.zeros(n_genres, dtype=np.float32)

    valid_ratings: list[float] = []
    if rated_books:
        w_sum = 0.0
        emb_acc = np.zeros(emb_dim, dtype=np.float32)
        for bid, rating in rated_books:
            r = float(rating)
            emb = book_emb_map.get(str(bid))
            if emb is not None:
                # Positive emphasis for liked books; signed slight shift for low ratings
                weight = max(0.2, r - 2.0) if r >= 3.0 else -0.35 * (3.0 - r)
                emb_acc += weight * emb
                w_sum += abs(weight)
                valid_ratings.append(r)
            for g in book_genres_map.get(str(bid), []):
                gi = genre_to_idx.get(str(g))
                if gi is not None and r >= 3.5:
                    genre_vec[gi] += (r - 2.5)

        if w_sum > 1e-6:
            pooled_emb = emb_acc / w_sum

    has_books = 1.0 if len(valid_ratings) > 0 else 0.0

    # Blend optional free-text interest embedding if available (same MiniLM space)
    has_text = 0.0
    if interest_emb is not None and np.linalg.norm(interest_emb) > 1e-6:
        ie = (interest_emb / (np.linalg.norm(interest_emb) + 1e-8)).astype(np.float32)
        has_text = 1.0
        if has_books > 0:
            pooled_emb = 0.72 * pooled_emb + 0.28 * ie
        else:
            pooled_emb = ie

    if favorite_genres:
        for g in favorite_genres:
            gi = genre_to_idx.get(str(g))
            if gi is not None:
                genre_vec[gi] += 2.0

    g_norm = float(np.linalg.norm(genre_vec))
    has_genres = 1.0 if g_norm > 1e-6 else 0.0
    if g_norm > 1e-6:
        genre_vec /= g_norm

    n_log = float(np.log1p(len(valid_ratings)) / 3.0)
    avg_r = float((np.mean(valid_ratings) - 3.0) / 2.0) if valid_ratings else 0.0
    mask = np.asarray([has_books, has_genres, has_text, n_log, avg_r], dtype=np.float32)
    return np.concatenate([pooled_emb, genre_vec, mask], axis=0).astype(np.float32)


def build_user_feature_dim(emb_dim: int, num_genres: int) -> int:
    return emb_dim + num_genres + 5
