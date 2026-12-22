"""Validated regularized least-squares user fold-in and shared dot-product scoring utilities.

Equation for fold-in using fixed warm ALS item factors Q and explicit user ratings r:
    p_u = argmin_p ||Q p - r||^2 + lambda ||p||^2  ==>  solve(Q^T Q + lambda I, Q^T r)
Never uses an explicit matrix inverse.
"""

from __future__ import annotations

import numpy as np


def fold_in_user_factor(
    item_factors: np.ndarray,
    ratings: np.ndarray,
    reg_lambda: float = 1.0,
) -> np.ndarray:
    """Compute a single user's ALS-compatible factor via regularized least squares."""
    Q = np.asarray(item_factors, dtype=np.float64)
    r = np.asarray(ratings, dtype=np.float64).reshape(-1)
    if Q.ndim != 2 or Q.shape[0] == 0:
        raise ValueError("item_factors must be a non-empty 2D matrix.")
    if Q.shape[0] != r.shape[0]:
        raise ValueError(f"Shape mismatch: {Q.shape[0]} item factors vs {r.shape[0]} ratings.")
    d = Q.shape[1]
    A = Q.T @ Q + float(reg_lambda) * np.eye(d, dtype=np.float64)
    b = Q.T @ r
    p = np.linalg.solve(A, b).astype(np.float32)
    if not np.isfinite(p).all():
        raise ValueError("Fold-in produced non-finite factor values.")
    return p


def score_candidates(user_factor: np.ndarray, item_factors: np.ndarray) -> np.ndarray:
    """Vectorized inner-product scoring p_u · q_i."""
    p = np.asarray(user_factor, dtype=np.float32).reshape(-1)
    Q = np.asarray(item_factors, dtype=np.float32)
    if Q.ndim != 2 or Q.shape[1] != p.shape[0]:
        raise ValueError(f"Dimension mismatch: user={p.shape}, items={Q.shape}")
    return Q @ p


def normalize_relative_match(scores: np.ndarray) -> np.ndarray:
    """Monotonic relative match scaling within the current candidate set (0..99).

    Explicitly NOT a probability or confidence score — preserves ranking order.
    """
    s = np.asarray(scores, dtype=np.float64)
    if len(s) == 0:
        return s
    lo, hi = float(np.percentile(s, 5)), float(np.percentile(s, 99.5))
    if hi - lo < 1e-8:
        return np.full_like(s, 50.0)
    scaled = np.clip((s - lo) / (hi - lo), 0.0, 1.0)
    return np.round(45.0 + 53.0 * scaled, 1)


def top_k_indices(scores: np.ndarray, k: int) -> np.ndarray:
    if len(scores) == 0 or k <= 0:
        return np.array([], dtype=np.int64)
    kk = min(int(k), len(scores))
    idx = np.argpartition(-scores, kk - 1)[:kk]
    return idx[np.argsort(-scores[idx])]
