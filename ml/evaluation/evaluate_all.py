"""Comprehensive untouched-test evaluation across ALL four cold-start scenarios & baselines.

Evaluates identically on the same candidate sets and relevance definition (`rating >= 4`):
- Scenarios:
  1. Warm User / Warm Book (`p_u · q_i`)
  2. Warm User / Cold Book (`p_u · f_item(x_i)`)
  3. Cold User / Warm Book (`f_user(z_u) · q_i`)
  4. Cold User / Cold Book (`f_user(z_u) · f_item(x_i)`)
- Models / Baselines:
  - Global Popularity (historical train count * mean rating Bayesian score)
  - Pure ALS (honestly reports 0%/NaN cold-start coverage failure)
  - TF-IDF Content Similarity (cosine against liked support/train history)
  - Word2Vec Content Similarity
  - Sentence-BERT MiniLM Content Similarity
  - ALS+NLP Content-Boost Baseline (comparable Informatica 2024 hybrid baseline: ALS for warm, MiniLM content fallback for cold)
  - Fold-In RLS (on Cold User / Warm Book and Cold User / Cold Book using k=5 support ratings — clearly separated from f_user!)
  - BookVerse Hybrid (shared versioned ALS + selected f_item + selected f_user)

Generates:
- `reports/evaluation/eval_<profile>.json`
- `reports/evaluation/eval_<profile>.md`
- `reports/figures/scenario_comparison_<profile>.png`
- `reports/figures/cold_user_regimes_<profile>.png`
- `artifacts/<profile>/manifests/model_manifest.json`
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from ml.config import get_artifacts_dir, get_data_dir, get_reports_dir, get_splits_dir, load_config
from ml.mappings.mlp_model import FactorMapperMLP, predict_mlp
from ml.mappings.user_features import build_single_user_feature
from ml.serving.fold_in import fold_in_user_factor


def _ranking_metrics(
    cand_book_ids: list[str],
    user_list: list[int],
    score_fn,
    query_df: pd.DataFrame,
    relevance_threshold: int = 4,
    ks: tuple[int, ...] = (5, 10, 20),
    exclude_map: dict[int, set[str]] | None = None,
) -> dict:
    b_to_col = {str(b): j for j, b in enumerate(cand_book_ids)}
    n_cands = len(cand_book_ids)
    max_k = max(ks)
    discounts = 1.0 / np.log2(np.arange(2, max_k + 2))

    # Group relevant query targets per user
    user_rel_all: dict[int, set[int]] = {}
    user_all_pairs = query_df.groupby("user_idx")["book_id"].count().to_dict()
    rel_df = query_df[query_df["rating"] >= relevance_threshold]
    for row in rel_df.itertuples(index=False):
        u = int(row.user_idx)
        c = b_to_col.get(str(row.book_id))
        if c is not None:
            user_rel_all.setdefault(u, set()).add(c)

    users_total = len(user_all_pairs)
    users_with_relevant = 0
    users_evaluated = 0
    users_missing_pred = 0
    recommended_items: set[int] = set()

    recalls = {k: [] for k in ks}
    ndcgs = {k: [] for k in ks}
    precs10, hits10, mrrs = [], [], []
    err_sq, err_abs = [], []

    rating_lookup: dict[tuple[int, int], float] = {}
    for row in query_df.itertuples(index=False):
        c = b_to_col.get(str(row.book_id))
        if c is not None:
            rating_lookup[(int(row.user_idx), c)] = float(row.rating)

    for u in user_list:
        rel_cols = user_rel_all.get(u, set())
        if not rel_cols:
            continue
        users_with_relevant += 1
        scores = score_fn(u)
        if scores is None:
            users_missing_pred += 1
            for k in ks:
                recalls[k].append(0.0)
                ndcgs[k].append(0.0)
            precs10.append(0.0)
            hits10.append(0.0)
            mrrs.append(0.0)
            continue

        scores = np.asarray(scores, dtype=np.float32).copy()
        if not np.isfinite(scores).all():
            users_missing_pred += 1
            scores = np.nan_to_num(scores, nan=-1e9, posinf=1e9, neginf=-1e9)
        users_evaluated += 1

        # Optional RMSE/MAE on actual query ratings
        for c in rel_cols:
            r_true = rating_lookup.get((u, c))
            if r_true is not None and scores[c] > -1e8:
                err_sq.append((float(scores[c]) - r_true) ** 2)
                err_abs.append(abs(float(scores[c]) - r_true))

        # Mask already-seen train/support items (never mask query targets!)
        if exclude_map and u in exclude_map:
            for bid in exclude_map[u]:
                c = b_to_col.get(bid)
                if c is not None:
                    scores[c] = -1e9

        kk = min(max_k, n_cands)
        if kk == 0:
            continue
        topk = np.argpartition(-scores, kk - 1)[:kk]
        topk = topk[np.argsort(-scores[topk])]
        for c in topk[:10]:
            recommended_items.add(int(c))

        hits_full = np.asarray([1.0 if int(c) in rel_cols else 0.0 for c in topk], dtype=np.float64)
        for k in ks:
            k_eff = min(k, kk)
            h = hits_full[:k_eff]
            recalls[k].append(float(h.sum()) / float(len(rel_cols)))
            dcg = float((h * discounts[:k_eff]).sum())
            idcg = float(discounts[: min(k_eff, len(rel_cols))].sum())
            ndcgs[k].append(dcg / idcg if idcg > 0 else 0.0)
        k10 = min(10, kk)
        precs10.append(float(hits_full[:k10].sum()) / float(k10))
        hits10.append(1.0 if hits_full[:k10].sum() > 0 else 0.0)
        pos = np.where(hits_full > 0)[0]
        mrrs.append(1.0 / float(pos[0] + 1) if len(pos) > 0 else 0.0)

    out = {
        "users_total_in_split": users_total,
        "users_with_relevant": users_with_relevant,
        "users_without_relevant": max(0, users_total - users_with_relevant),
        "users_predicted": users_evaluated,
        "users_missing_prediction": users_missing_pred,
        "prediction_coverage": round(users_evaluated / float(max(1, users_with_relevant)), 4),
        "catalogue_coverage@10": round(len(recommended_items) / float(max(1, n_cands)), 4),
        "candidate_count": n_cands,
    }
    for k in ks:
        out[f"recall@{k}"] = round(float(np.mean(recalls[k])) if recalls[k] else 0.0, 5)
        out[f"ndcg@{k}"] = round(float(np.mean(ndcgs[k])) if ndcgs[k] else 0.0, 5)
    out["precision@10"] = round(float(np.mean(precs10)) if precs10 else 0.0, 5)
    out["hit_rate@10"] = round(float(np.mean(hits10)) if hits10 else 0.0, 5)
    out["mrr@20"] = round(float(np.mean(mrrs)) if mrrs else 0.0, 5)
    if err_sq:
        out["rmse_on_relevant"] = round(float(np.sqrt(np.mean(err_sq))), 4)
        out["mae_on_relevant"] = round(float(np.mean(err_abs)), 4)
    return out


def _load_user_mapper(map_dir: Path, meta: dict):
    kind = meta["selected"]["model_type"]
    if kind == "ridge":
        blob = joblib.load(map_dir / "best_user_mapper.joblib")
        return lambda X: blob["model"].predict(blob["scaler"].transform(X)).astype(np.float32)
    ckpt = torch.load(map_dir / "best_user_mapper.pt", map_location="cpu", weights_only=False)
    m = FactorMapperMLP(ckpt["input_dim"], ckpt["output_dim"], ckpt["hidden_dims"], ckpt["dropout"])
    m.load_state_dict(ckpt["state_dict"])
    m.eval()
    return lambda X: predict_mlp(m, X, ckpt["x_mean"], ckpt["x_std"])


def _infer_top_genres(hist: list[tuple[str, float]], bg_map: dict[str, list[str]], max_g: int = 3) -> list[str]:
    counts: dict[str, float] = {}
    for bid, r in hist:
        if r >= 3.5:
            for g in bg_map.get(str(bid), [])[:3]:
                counts[g] = counts.get(g, 0.0) + (r - 2.5)
    return [g for g, _ in sorted(counts.items(), key=lambda x: -x[1])[:max_g]]


def evaluate_all(profile: str) -> dict:
    t0 = time.time()
    cfg = load_config()
    rel_thr = int(cfg["splits"]["relevance_threshold"])
    fold_in_lam = float(cfg["serving"]["fold_in_lambda"])

    data_dir = get_data_dir(profile)
    splits_dir = get_splits_dir(profile)
    art_dir = get_artifacts_dir(profile)
    als_dir = art_dir / "als"
    emb_dir = art_dir / "embeddings"
    map_dir = art_dir / "mappings"
    man_dir = art_dir / "manifests"
    man_dir.mkdir(parents=True, exist_ok=True)
    rep_dir = get_reports_dir() / "evaluation"
    fig_dir = get_reports_dir() / "figures"
    rep_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Load metadata
    als_meta = json.loads((als_dir / "als_metadata.json").read_text(encoding="utf-8"))
    emb_meta = json.loads((emb_dir / "embeddings_metadata.json").read_text(encoding="utf-8"))
    imap_meta = json.loads((map_dir / "item_mapping_metadata.json").read_text(encoding="utf-8"))
    umap_meta = json.loads((map_dir / "user_mapping_metadata.json").read_text(encoding="utf-8"))
    split_manifest = json.loads((splits_dir / "split_manifest.json").read_text(encoding="utf-8"))

    # Load ALS factors
    warm_user_ids = np.load(als_dir / "user_ids.npy")
    warm_user_mat = np.load(als_dir / "user_factors.npy")
    warm_item_mat = np.load(als_dir / "item_factors.npy")
    item_id_map = pd.read_parquet(als_dir / "item_id_map.parquet")
    warm_book_ids = item_id_map["book_id"].astype(str).tolist()
    wu_to_row = {int(u): i for i, u in enumerate(warm_user_ids)}
    wb_to_qrow = {b: i for i, b in enumerate(warm_book_ids)}

    # Load embeddings & predicted factors
    emb_ids_df = pd.read_parquet(emb_dir / "embedding_book_ids.parquet")
    emb_ids_df["book_id"] = emb_ids_df["book_id"].astype(str)
    all_book_ids = emb_ids_df["book_id"].tolist()
    bid_to_erow = {b: i for i, b in enumerate(all_book_ids)}
    pred_item_all = np.load(map_dir / "predicted_item_factors_all.npy")

    emb_mats = {}
    for ename, fname in [
        ("tfidf_svd", "tfidf_svd_embeddings.npy"),
        ("word2vec", "word2vec_embeddings.npy"),
        ("minilm", "minilm_embeddings.npy"),
    ]:
        p = emb_dir / fname
        if p.exists():
            emb_mats[ename] = np.load(p).astype(np.float32)

    sel_emb_name = umap_meta["embedding_used"]
    sel_emb_mat = emb_mats[sel_emb_name]
    book_emb_map = {b: sel_emb_mat[i] for i, b in enumerate(all_book_ids)}

    # Genre vocab & book genres
    pref_vocab = json.loads((emb_dir / "preference_vocab.json").read_text(encoding="utf-8"))
    genre_to_idx = {g: i for i, g in enumerate(pref_vocab["genres"])}
    books_df = pd.read_parquet(data_dir / "books.parquet", columns=["book_id", "genre_names"])
    books_df["book_id"] = books_df["book_id"].astype(str)
    bg_map = {
        r.book_id: [str(g) for g in (r.genre_names if r.genre_names is not None else [])]
        for r in books_df.itertuples(index=False)
    }

    # Load train + cold support + untouched test splits
    als_train = pd.read_parquet(splits_dir / "als_train.parquet", columns=["user_idx", "book_id", "rating"])
    als_train["book_id"] = als_train["book_id"].astype(str)
    cold_sup = pd.read_parquet(splits_dir / "cold_user_support.parquet", columns=["user_idx", "book_id", "rating"])
    cold_sup["book_id"] = cold_sup["book_id"].astype(str)

    warm_train_hist: dict[int, list[tuple[str, float]]] = {}
    warm_train_seen: dict[int, set[str]] = {}
    for row in als_train.itertuples(index=False):
        u = int(row.user_idx)
        warm_train_hist.setdefault(u, []).append((row.book_id, float(row.rating)))
        warm_train_seen.setdefault(u, set()).add(row.book_id)

    cold_sup_hist: dict[int, list[tuple[str, float]]] = {}
    cold_sup_seen: dict[int, set[str]] = {}
    for row in cold_sup.itertuples(index=False):
        u = int(row.user_idx)
        cold_sup_hist.setdefault(u, []).append((row.book_id, float(row.rating)))
        cold_sup_seen.setdefault(u, set()).add(row.book_id)

    # Popularity baseline strictly from als_train (Bayesian damped rating * log1p(count))
    pop_stats = als_train.groupby("book_id")["rating"].agg(["count", "mean"])
    pop_global_mean = float(als_train["rating"].mean())
    pop_score_map = {
        str(b): float(np.log1p(r["count"]) * ((r["count"] * r["mean"] + 5.0 * pop_global_mean) / (r["count"] + 5.0)))
        for b, r in pop_stats.iterrows()
    }

    # Test scenario DataFrames
    ww_test = pd.read_parquet(splits_dir / "warm_warm_test.parquet")
    wc_test = pd.read_parquet(splits_dir / "warm_cold_test.parquet")
    cw_test = pd.read_parquet(splits_dir / "cold_warm_test.parquet")
    cc_test = pd.read_parquet(splits_dir / "cold_cold_test.parquet")
    for d in (ww_test, wc_test, cw_test, cc_test):
        d["book_id"] = d["book_id"].astype(str)

    # Candidate sets (consistent across ALL models in each scenario!)
    book_roles = pd.read_parquet(splits_dir / "book_roles.parquet")
    book_roles["book_id"] = book_roles["book_id"].astype(str)
    cold_test_bids = sorted(book_roles[book_roles["split_role"] == "cold_test"]["book_id"].tolist())
    warm_cand_bids = warm_book_ids

    warm_Q = warm_item_mat
    cold_Q_pred = np.vstack([pred_item_all[bid_to_erow[b]] for b in cold_test_bids]).astype(np.float32)

    # Precompute content profile vectors per user for content baselines
    def make_content_scores(emb_name: str, hist_map: dict[int, list[tuple[str, float]]], cand_bids: list[str]):
        E = emb_mats[emb_name]
        C = np.vstack([E[bid_to_erow[b]] for b in cand_bids]).astype(np.float32)
        CT = C.T
        cache: dict[int, np.ndarray | None] = {}

        def fn(u: int):
            if u in cache:
                return cache[u]
            h = hist_map.get(u, [])
            vecs, ws = [], []
            for bid, r in h:
                if r >= 3.5 and bid in bid_to_erow:
                    vecs.append(E[bid_to_erow[bid]])
                    ws.append(r - 2.5)
            if not vecs:
                cache[u] = None
                return None
            w = np.asarray(ws, dtype=np.float32)[:, None]
            prof = (np.asarray(vecs, dtype=np.float32) * w).sum(axis=0)
            prof /= np.linalg.norm(prof) + 1e-8
            s = prof @ CT
            cache[u] = s
            return s

        return fn

    # Precompute predicted user factors for cold_test users using selected f_user
    predict_user_fn = _load_user_mapper(map_dir, umap_meta)
    cold_test_users = sorted(set(cw_test["user_idx"].unique().tolist()) | set(cc_test["user_idx"].unique().tolist()))

    def compute_cold_user_factors(k_support: int) -> dict[int, np.ndarray]:
        if not cold_test_users:
            return {}
        feats = []
        for u in cold_test_users:
            h = cold_sup_hist.get(u, [])
            fav_g = _infer_top_genres(h, bg_map, max_g=3)
            sel = h[: min(k_support, len(h))] if k_support > 0 else []
            feats.append(
                build_single_user_feature(
                    book_emb_map, bg_map, genre_to_idx, int(sel_emb_mat.shape[1]),
                    rated_books=sel, favorite_genres=fav_g,
                )
            )
        P = predict_user_fn(np.vstack(feats).astype(np.float32))
        return {u: P[i] for i, u in enumerate(cold_test_users)}

    cold_P_k5 = compute_cold_user_factors(5)

    # Fold-in RLS user factors for cold_test users (k=5 warm support ratings, mean-centered)
    train_mean = float(als_meta.get("train_mean_rating", 0.0))
    cold_P_foldin: dict[int, np.ndarray] = {}
    for u in cold_test_users:
        h = [(b, r) for b, r in cold_sup_hist.get(u, [])[:5] if b in wb_to_qrow]
        if h:
            Q_sup = np.vstack([warm_item_mat[wb_to_qrow[b]] for b, _ in h])
            r_sup = np.asarray([r - train_mean for _, r in h], dtype=np.float32)
            cold_P_foldin[u] = fold_in_user_factor(Q_sup, r_sup, reg_lambda=fold_in_lam)

    # Evaluate all 4 scenarios!
    pop_warm = np.asarray([pop_score_map.get(b, 0.0) for b in warm_cand_bids], dtype=np.float32)
    pop_cold = np.asarray([pop_score_map.get(b, 0.0) for b in cold_test_bids], dtype=np.float32)

    ww_users = sorted(ww_test["user_idx"].unique().tolist())
    wc_users = sorted(wc_test["user_idx"].unique().tolist())
    cw_users = sorted(cw_test["user_idx"].unique().tolist())
    cc_users = sorted(cc_test["user_idx"].unique().tolist())

    def als_ww_fn(u):
        r = wu_to_row.get(u)
        return (warm_user_mat[r] @ warm_Q.T) if r is not None else None

    def hybrid_wc_fn(u):
        r = wu_to_row.get(u)
        return (warm_user_mat[r] @ cold_Q_pred.T) if r is not None else None

    def hybrid_cw_fn(u):
        p = cold_P_k5.get(u)
        return (p @ warm_Q.T) if p is not None else None

    def hybrid_cc_fn(u):
        p = cold_P_k5.get(u)
        return (p @ cold_Q_pred.T) if p is not None else None

    def foldin_cw_fn(u):
        p = cold_P_foldin.get(u)
        return (p @ warm_Q.T) if p is not None else None

    def foldin_cc_fn(u):
        p = cold_P_foldin.get(u)
        return (p @ cold_Q_pred.T) if p is not None else None

    print(f"[eval:{profile}] Evaluating 4 untouched-test scenarios...")
    results: dict[str, dict] = {
        "warm_warm": {
            "popularity": _ranking_metrics(warm_cand_bids, ww_users, lambda u: pop_warm, ww_test, rel_thr, exclude_map=warm_train_seen),
            "pure_als": _ranking_metrics(warm_cand_bids, ww_users, als_ww_fn, ww_test, rel_thr, exclude_map=warm_train_seen),
            "tfidf_content": _ranking_metrics(warm_cand_bids, ww_users, make_content_scores("tfidf_svd", warm_train_hist, warm_cand_bids), ww_test, rel_thr, exclude_map=warm_train_seen),
            "word2vec_content": _ranking_metrics(warm_cand_bids, ww_users, make_content_scores("word2vec", warm_train_hist, warm_cand_bids), ww_test, rel_thr, exclude_map=warm_train_seen),
            "minilm_content": _ranking_metrics(warm_cand_bids, ww_users, make_content_scores("minilm", warm_train_hist, warm_cand_bids), ww_test, rel_thr, exclude_map=warm_train_seen) if "minilm" in emb_mats else {},
            "bookverse_hybrid": _ranking_metrics(warm_cand_bids, ww_users, als_ww_fn, ww_test, rel_thr, exclude_map=warm_train_seen),
        },
        "warm_cold": {
            "popularity_unseen_zero": _ranking_metrics(cold_test_bids, wc_users, lambda u: pop_cold, wc_test, rel_thr),
            "pure_als": _ranking_metrics(cold_test_bids, wc_users, lambda u: None, wc_test, rel_thr),
            "tfidf_content": _ranking_metrics(cold_test_bids, wc_users, make_content_scores("tfidf_svd", warm_train_hist, cold_test_bids), wc_test, rel_thr),
            "word2vec_content": _ranking_metrics(cold_test_bids, wc_users, make_content_scores("word2vec", warm_train_hist, cold_test_bids), wc_test, rel_thr),
            "als_nlp_baseline_minilm": _ranking_metrics(cold_test_bids, wc_users, make_content_scores("minilm", warm_train_hist, cold_test_bids), wc_test, rel_thr) if "minilm" in emb_mats else {},
            "bookverse_hybrid": _ranking_metrics(cold_test_bids, wc_users, hybrid_wc_fn, wc_test, rel_thr),
        },
        "cold_warm": {
            "popularity": _ranking_metrics(warm_cand_bids, cw_users, lambda u: pop_warm, cw_test, rel_thr, exclude_map=cold_sup_seen),
            "pure_als": _ranking_metrics(warm_cand_bids, cw_users, lambda u: None, cw_test, rel_thr, exclude_map=cold_sup_seen),
            "tfidf_content": _ranking_metrics(warm_cand_bids, cw_users, make_content_scores("tfidf_svd", cold_sup_hist, warm_cand_bids), cw_test, rel_thr, exclude_map=cold_sup_seen),
            "word2vec_content": _ranking_metrics(warm_cand_bids, cw_users, make_content_scores("word2vec", cold_sup_hist, warm_cand_bids), cw_test, rel_thr, exclude_map=cold_sup_seen),
            "als_nlp_baseline_minilm": _ranking_metrics(warm_cand_bids, cw_users, make_content_scores("minilm", cold_sup_hist, warm_cand_bids), cw_test, rel_thr, exclude_map=cold_sup_seen) if "minilm" in emb_mats else {},
            "fold_in_rls_k5": _ranking_metrics(warm_cand_bids, cw_users, foldin_cw_fn, cw_test, rel_thr, exclude_map=cold_sup_seen),
            "bookverse_hybrid": _ranking_metrics(warm_cand_bids, cw_users, hybrid_cw_fn, cw_test, rel_thr, exclude_map=cold_sup_seen),
        },
        "cold_cold": {
            "popularity_unseen_zero": _ranking_metrics(cold_test_bids, cc_users, lambda u: pop_cold, cc_test, rel_thr),
            "pure_als": _ranking_metrics(cold_test_bids, cc_users, lambda u: None, cc_test, rel_thr),
            "tfidf_content": _ranking_metrics(cold_test_bids, cc_users, make_content_scores("tfidf_svd", cold_sup_hist, cold_test_bids), cc_test, rel_thr),
            "word2vec_content": _ranking_metrics(cold_test_bids, cc_users, make_content_scores("word2vec", cold_sup_hist, cold_test_bids), cc_test, rel_thr),
            "als_nlp_baseline_minilm": _ranking_metrics(cold_test_bids, cc_users, make_content_scores("minilm", cold_sup_hist, cold_test_bids), cc_test, rel_thr) if "minilm" in emb_mats else {},
            "fold_in_rls_k5": _ranking_metrics(cold_test_bids, cc_users, foldin_cc_fn, cc_test, rel_thr),
            "bookverse_hybrid": _ranking_metrics(cold_test_bids, cc_users, hybrid_cc_fn, cc_test, rel_thr),
        },
    }

    # Evaluate cold-user onboarding richness regimes (0=genre-only, 1, 3, 5 rated books)
    cold_regimes = {}
    for k_sup in [0, 1, 3, 5]:
        P_k = compute_cold_user_factors(k_sup)
        cold_regimes[f"k_{k_sup}"] = {
            "cold_warm": _ranking_metrics(
                warm_cand_bids, cw_users,
                lambda u, _P=P_k: (_P[u] @ warm_Q.T) if u in _P else None,
                cw_test, rel_thr, exclude_map=cold_sup_seen,
            ),
            "cold_cold": _ranking_metrics(
                cold_test_bids, cc_users,
                lambda u, _P=P_k: (_P[u] @ cold_Q_pred.T) if u in _P else None,
                cc_test, rel_thr,
            ),
        }

    # Build summary charts from REAL metrics
    _plot_scenario_comparison(results, fig_dir / f"scenario_comparison_{profile}.png", profile)
    _plot_cold_regimes(cold_regimes, fig_dir / f"cold_user_regimes_{profile}.png", profile)

    report = {
        "profile": profile,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": round(time.time() - t0, 2),
        "relevance_threshold": rel_thr,
        "models": {
            "als": als_meta,
            "embeddings": emb_meta,
            "item_mapper": imap_meta,
            "user_mapper": umap_meta,
        },
        "split_manifest": split_manifest,
        "scenarios": results,
        "cold_user_onboarding_regimes": cold_regimes,
    }
    (rep_dir / f"eval_{profile}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Write clean markdown table report
    md = [
        f"# BookVerse Evaluation Report — `{profile}` (Untouched Test Set)",
        "",
        f"- Evaluated at: `{report['evaluated_at']}`",
        f"- ALS model: `{als_meta['als_version']}` (rank=`{als_meta['factors']['rank']}`, val RMSE=`{als_meta['best_config']['val_rmse']}`)",
        f"- Item mapper: `{imap_meta['item_mapping_version']}`",
        f"- User mapper: `{umap_meta['user_mapping_version']}`",
        f"- Relevance threshold: `rating >= {rel_thr}`",
        "",
    ]
    for sc_name, models in results.items():
        md.append(f"## Scenario: `{sc_name}`")
        md.append("| Model | Recall@5 | Recall@10 | Recall@20 | NDCG@10 | Precision@10 | HitRate@10 | MRR@20 | Coverage | CatCov@10 |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for mname, m in models.items():
            if not m:
                continue
            md.append(
                f"| {mname} | {m['recall@5']:.4f} | {m['recall@10']:.4f} | {m['recall@20']:.4f} | "
                f"{m['ndcg@10']:.4f} | {m['precision@10']:.4f} | {m['hit_rate@10']:.4f} | "
                f"{m['mrr@20']:.4f} | {m['prediction_coverage']:.2%} | {m['catalogue_coverage@10']:.2%} |"
            )
        md.append("")
    md.append("## Cold-User Onboarding Richness Regimes (BookVerse `f_user`)")
    md.append("| Support Books (k) | CW Recall@10 | CW NDCG@10 | CC Recall@10 | CC NDCG@10 |")
    md.append("|---|---:|---:|---:|---:|")
    for rk, rdata in cold_regimes.items():
        md.append(
            f"| {rk} | {rdata['cold_warm']['recall@10']:.4f} | {rdata['cold_warm']['ndcg@10']:.4f} | "
            f"{rdata['cold_cold']['recall@10']:.4f} | {rdata['cold_cold']['ndcg@10']:.4f} |"
        )
    (rep_dir / f"eval_{profile}.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # Write unified serving manifest (single source of truth for MongoDB import & FastAPI startup!)
    model_version = f"bv_{profile}_r{als_meta['factors']['rank']}_{imap_meta['selected']['embedding']}_{imap_meta['selected']['model_type']}_v1"
    manifest = {
        "model_version": model_version,
        "profile": profile,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "als_version": als_meta["als_version"],
        "embedding_version": emb_meta["embedding_version"],
        "item_mapping_version": imap_meta["item_mapping_version"],
        "user_mapping_version": umap_meta["user_mapping_version"],
        "split_version": split_manifest["split_version"],
        "rank": als_meta["factors"]["rank"],
        "item_embedding_name": imap_meta["selected"]["embedding"],
        "item_mapper_type": imap_meta["selected"]["model_type"],
        "user_embedding_name": umap_meta["embedding_used"],
        "user_mapper_type": umap_meta["selected"]["model_type"],
        "minilm_model": cfg["nlp"]["minilm_model"],
        "max_text_chars": int(cfg["nlp"]["max_text_chars"]),
        "train_mean_rating": train_mean,
        "fold_in_min_ratings": int(cfg["serving"]["fold_in_min_ratings"]),
        "fold_in_lambda": fold_in_lam,
        "test_summary": {
            sc: {
                "hybrid_recall@10": results[sc]["bookverse_hybrid"]["recall@10"],
                "hybrid_ndcg@10": results[sc]["bookverse_hybrid"]["ndcg@10"],
                "hybrid_coverage": results[sc]["bookverse_hybrid"]["prediction_coverage"],
            }
            for sc in ("warm_warm", "warm_cold", "cold_warm", "cold_cold")
        },
        "artifacts_dir": str(art_dir),
    }
    (man_dir / "model_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    # Also write latest pointer manifest
    latest_path = art_dir.parent / "manifests" / "active_manifest.json"
    latest_path.parent.mkdir(parents=True, exist_ok=True)
    latest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[eval:{profile}] Complete in {report['runtime_seconds']}s | Manifest: {model_version}")
    return report


def _plot_scenario_comparison(results: dict, out_path: Path, profile: str) -> None:
    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), facecolor="#101018")
    titles = {
        "warm_warm": "Warm User × Warm Book",
        "warm_cold": "Warm User × Cold Book (New Book)",
        "cold_warm": "Cold User × Warm Book (New User)",
        "cold_cold": "Cold User × Cold Book (Both New)",
    }
    palette = ["#64748B", "#94A3B8", "#38BDF8", "#F59E0B", "#EC4899", "#22C55E", "#A78BFA"]
    for ax, (sc, models) in zip(axes.flat, results.items()):
        ax.set_facecolor("#191923")
        names, ndcgs, recalls = [], [], []
        for m, vals in models.items():
            if not vals:
                continue
            names.append(m.replace("_", "\n"))
            ndcgs.append(vals["ndcg@10"])
            recalls.append(vals["recall@10"])
        x = np.arange(len(names))
        w = 0.36
        ax.bar(x - w / 2, ndcgs, w, label="NDCG@10", color="#7955DC")
        ax.bar(x + w / 2, recalls, w, label="Recall@10", color="#A78BFA")
        ax.set_title(titles[sc], fontsize=11, color="#F8FAFC", pad=8)
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=7.5, color="#CBD5E1")
        ax.grid(axis="y", color="#2D2D3F", linestyle="--", alpha=0.6)
        ax.legend(fontsize=8, frameon=False)
    fig.suptitle(f"BookVerse Four-Scenario Test Comparison ({profile})", fontsize=14, color="#FFFFFF", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=150, facecolor="#101018")
    plt.close(fig)


def _plot_cold_regimes(regimes: dict, out_path: Path, profile: str) -> None:
    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(8.5, 4.8), facecolor="#101018")
    ax.set_facecolor("#191923")
    ks = [0, 1, 3, 5]
    cw_ndcg = [regimes[f"k_{k}"]["cold_warm"]["ndcg@10"] for k in ks]
    cc_ndcg = [regimes[f"k_{k}"]["cold_cold"]["ndcg@10"] for k in ks]
    cw_rec = [regimes[f"k_{k}"]["cold_warm"]["recall@10"] for k in ks]
    cc_rec = [regimes[f"k_{k}"]["cold_cold"]["recall@10"] for k in ks]
    ax.plot(ks, cw_ndcg, "o-", color="#7955DC", linewidth=2.2, label="Cold/Warm NDCG@10")
    ax.plot(ks, cw_rec, "s--", color="#A78BFA", linewidth=1.8, label="Cold/Warm Recall@10")
    ax.plot(ks, cc_ndcg, "o-", color="#38BDF8", linewidth=2.2, label="Cold/Cold NDCG@10")
    ax.plot(ks, cc_rec, "s--", color="#7DD3FC", linewidth=1.8, label="Cold/Cold Recall@10")
    ax.set_xticks(ks)
    ax.set_xticklabels(["0\n(Genre only)", "1 book", "3 books", "5 books"], color="#CBD5E1")
    ax.set_ylabel("Metric Value", color="#CBD5E1")
    ax.set_title(f"Cold-User Performance vs Onboarding Support Books ({profile})", color="#FFFFFF")
    ax.grid(color="#2D2D3F", linestyle="--", alpha=0.6)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor="#101018")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Evaluate all 4 cold-start scenarios on untouched test set.")
    parser.add_argument("--profile", default="dev", choices=["smoke", "dev", "standard"])
    args = parser.parse_args()
    evaluate_all(args.profile)


if __name__ == "__main__":
    main()
