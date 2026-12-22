"""Train & compare Ridge and MLP user-preference -> ALS user factor mappers.

Training uses ONLY warm training users' actual ALS factors as targets and simulated onboarding
support interactions drawn strictly from `als_train.parquet` (matching live website onboarding:
mixed genre-only, 1-book, 3-book, 5-book support regimes).

Evaluation checks validation RMSE/cosine AND downstream Cold/Warm validation NDCG@10 across
support richness regimes (0=genre-only, 1, 3, 5 rated books).
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler

from ml.config import get_artifacts_dir, get_data_dir, get_splits_dir, load_config
from ml.mappings.mlp_model import predict_mlp, train_mlp_mapper
from ml.mappings.user_features import build_single_user_feature


def _cosine_mean(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a, axis=1) + 1e-8
    nb = np.linalg.norm(b, axis=1) + 1e-8
    return float(np.mean(np.sum(a * b, axis=1) / (na * nb)))


def _eval_cw_ndcg(
    cold_users: list[int],
    pred_u_factors: np.ndarray,
    warm_book_ids: list[str],
    warm_item_factors: np.ndarray,
    cw_val_df: pd.DataFrame,
    relevance_threshold: int = 4,
    k: int = 10,
) -> dict:
    u_to_row = {int(u): i for i, u in enumerate(cold_users)}
    b_to_col = {str(b): j for j, b in enumerate(warm_book_ids)}
    rel = cw_val_df[cw_val_df["rating"] >= relevance_threshold]
    if len(rel) == 0:
        return {"recall@10": 0.0, "ndcg@10": 0.0, "users_evaluated": 0}
    grouped = rel.groupby("user_idx")["book_id"].apply(lambda s: {b_to_col[str(b)] for b in s if str(b) in b_to_col})
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    QT = warm_item_factors.T
    recalls, ndcgs = [], []
    for u_idx, rel_cols in grouped.items():
        if not rel_cols or int(u_idx) not in u_to_row:
            continue
        scores = pred_u_factors[u_to_row[int(u_idx)]] @ QT
        kk = min(k, len(scores))
        topk = np.argpartition(-scores, kk - 1)[:kk]
        topk = topk[np.argsort(-scores[topk])]
        hits = [1.0 if int(c) in rel_cols else 0.0 for c in topk]
        recalls.append(sum(hits) / float(len(rel_cols)))
        dcg = float(np.sum(np.asarray(hits) * discounts[:kk]))
        idcg = float(np.sum(discounts[: min(kk, len(rel_cols))]))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)
    return {
        "recall@10": round(float(np.mean(recalls)) if recalls else 0.0, 5),
        "ndcg@10": round(float(np.mean(ndcgs)) if ndcgs else 0.0, 5),
        "users_evaluated": len(recalls),
    }


def _infer_top_genres(rated_books: list[tuple[str, float]], book_genres_map: dict[str, list[str]], max_g: int = 3) -> list[str]:
    counts: dict[str, float] = {}
    for bid, r in rated_books:
        if r >= 3.5:
            for g in book_genres_map.get(str(bid), [])[:3]:
                counts[g] = counts.get(g, 0.0) + (r - 2.5)
    return [g for g, _ in sorted(counts.items(), key=lambda x: -x[1])[:max_g]]


def train_user_mapping(profile: str, force: bool = False) -> dict:
    t0 = time.time()
    cfg = load_config()
    mcfg = cfg["mappings"]
    seed = int(cfg["profiles"][profile]["seed"])
    rel_thr = int(cfg["splits"]["relevance_threshold"])
    support_k = int(cfg["splits"]["cold_user_support_k"])
    rng = np.random.default_rng(seed)

    data_dir = get_data_dir(profile)
    splits_dir = get_splits_dir(profile)
    base_art = get_artifacts_dir(profile)
    als_dir = base_art / "als"
    emb_dir = base_art / "embeddings"
    out_dir = base_art / "mappings"
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "user_mapping_metadata.json"

    if meta_path.exists() and not force:
        print(f"[user_map:{profile}] Already trained. Skipping (use --force to retrain).")
        return json.loads(meta_path.read_text(encoding="utf-8"))

    # Use the same embedding representation chosen by the best item mapper (default minilm if present)
    item_meta_path = out_dir / "item_mapping_metadata.json"
    emb_name = "minilm"
    if item_meta_path.exists():
        emb_name = json.loads(item_meta_path.read_text(encoding="utf-8"))["selected"]["embedding"]
    emb_file = emb_dir / f"{emb_name}_embeddings.npy"
    if not emb_file.exists():
        emb_name = "tfidf_svd"
        emb_file = emb_dir / "tfidf_svd_embeddings.npy"

    emb_mat = np.load(emb_file).astype(np.float32)
    emb_dim = int(emb_mat.shape[1])
    emb_ids = pd.read_parquet(emb_dir / "embedding_book_ids.parquet")["book_id"].astype(str).tolist()
    book_emb_map = {bid: emb_mat[i] for i, bid in enumerate(emb_ids)}

    # Genres vocab & map
    pref_vocab = json.loads((emb_dir / "preference_vocab.json").read_text(encoding="utf-8"))
    genres_list = pref_vocab["genres"]
    genre_to_idx = {g: i for i, g in enumerate(genres_list)}

    books_df = pd.read_parquet(data_dir / "books.parquet", columns=["book_id", "genre_names"])
    books_df["book_id"] = books_df["book_id"].astype(str)
    book_genres_map = {
        row.book_id: [str(g) for g in (row.genre_names if row.genre_names is not None else [])]
        for row in books_df.itertuples(index=False)
    }

    # ALS factors
    user_ids = np.load(als_dir / "user_ids.npy")
    user_factors = np.load(als_dir / "user_factors.npy")
    item_factors = np.load(als_dir / "item_factors.npy")
    item_id_map = pd.read_parquet(als_dir / "item_id_map.parquet")
    warm_book_ids = item_id_map["book_id"].astype(str).tolist()
    u_to_row = {int(u): i for i, u in enumerate(user_ids)}
    rank = int(user_factors.shape[1])

    # Load ALS train interactions (strictly warm users & warm books) to simulate onboarding support
    als_train = pd.read_parquet(splits_dir / "als_train.parquet", columns=["user_idx", "book_id", "rating"])
    als_train["book_id"] = als_train["book_id"].astype(str)
    user_hist: dict[int, list[tuple[str, float]]] = {}
    for row in als_train.itertuples(index=False):
        user_hist.setdefault(int(row.user_idx), []).append((row.book_id, float(row.rating)))

    # Split warm users 85/15 for internal mapper train/val
    all_wu = np.array([int(u) for u in user_ids if int(u) in user_hist], dtype=np.int64)
    rng.shuffle(all_wu)
    n_va = max(50, int(0.15 * len(all_wu)))
    va_wu = all_wu[:n_va]
    tr_wu = all_wu[n_va:]

    # Build multi-regime training samples (2 samples per training user for robustness across 0/1/3/5 books!)
    X_tr_list, Y_tr_list = [], []
    regime_choices = [0, 1, 3, 5, 5]
    for u in tr_wu:
        hist = user_hist[int(u)]
        p_true = user_factors[u_to_row[int(u)]]
        # Sample 1: full support_k onboarding (genres + up to 5 books)
        idx_perm = rng.permutation(len(hist))
        sel_full = [hist[i] for i in idx_perm[: min(support_k, len(hist))]]
        fav_g = _infer_top_genres(hist, book_genres_map, max_g=3)
        X_tr_list.append(
            build_single_user_feature(book_emb_map, book_genres_map, genre_to_idx, emb_dim, rated_books=sel_full, favorite_genres=fav_g)
        )
        Y_tr_list.append(p_true)

        # Sample 2: varied richness regime (genre-only / 1 / 3 / 5 books)
        reg_k = int(rng.choice(regime_choices))
        sel_var = [hist[i] for i in idx_perm[: min(reg_k, len(hist))]] if reg_k > 0 else []
        X_tr_list.append(
            build_single_user_feature(book_emb_map, book_genres_map, genre_to_idx, emb_dim, rated_books=sel_var, favorite_genres=fav_g)
        )
        Y_tr_list.append(p_true)

    X_va_list, Y_va_list = [], []
    for u in va_wu:
        hist = user_hist[int(u)]
        p_true = user_factors[u_to_row[int(u)]]
        sel = hist[: min(support_k, len(hist))]
        fav_g = _infer_top_genres(sel, book_genres_map, max_g=3)
        X_va_list.append(
            build_single_user_feature(book_emb_map, book_genres_map, genre_to_idx, emb_dim, rated_books=sel, favorite_genres=fav_g)
        )
        Y_va_list.append(p_true)

    X_tr = np.vstack(X_tr_list).astype(np.float32)
    Y_tr = np.vstack(Y_tr_list).astype(np.float32)
    X_va = np.vstack(X_va_list).astype(np.float32)
    Y_va = np.vstack(Y_va_list).astype(np.float32)

    # Load cold_val users & support for downstream Cold/Warm validation evaluation
    cw_val = pd.read_parquet(splits_dir / "cold_warm_val.parquet")
    cw_val["book_id"] = cw_val["book_id"].astype(str)
    cold_sup = pd.read_parquet(splits_dir / "cold_user_support.parquet")
    cold_sup["book_id"] = cold_sup["book_id"].astype(str)
    cold_sup_hist: dict[int, list[tuple[str, float]]] = {}
    for row in cold_sup.itertuples(index=False):
        cold_sup_hist.setdefault(int(row.user_idx), []).append((row.book_id, float(row.rating)))
    val_cold_users = sorted(cw_val["user_idx"].unique().tolist())

    X_cw_by_regime: dict[int, np.ndarray] = {}
    for reg_k in [0, 1, 3, 5]:
        rows = []
        for u in val_cold_users:
            h = cold_sup_hist.get(int(u), [])
            fav_g = _infer_top_genres(h, book_genres_map, max_g=3)
            sel = h[: min(reg_k, len(h))] if reg_k > 0 else []
            rows.append(
                build_single_user_feature(book_emb_map, book_genres_map, genre_to_idx, emb_dim, rated_books=sel, favorite_genres=fav_g)
            )
        X_cw_by_regime[reg_k] = np.vstack(rows).astype(np.float32) if rows else np.zeros((0, X_tr.shape[1]), dtype=np.float32)

    results = []
    best_score = -1.0
    best_bundle = None

    # 1) Ridge Regression
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_va_s = scaler.transform(X_va)
    best_alpha, best_r_mse, best_ridge = None, float("inf"), None
    for alpha in mcfg["ridge_alphas"]:
        reg = Ridge(alpha=float(alpha))
        reg.fit(X_tr_s, Y_tr)
        pv = reg.predict(X_va_s).astype(np.float32)
        mse = float(mean_squared_error(Y_va, pv))
        if mse < best_r_mse:
            best_r_mse = mse
            best_alpha = float(alpha)
            best_ridge = reg

    pv_ridge = best_ridge.predict(X_va_s).astype(np.float32)
    cos_ridge = _cosine_mean(pv_ridge, Y_va)
    reg_eval_r = {}
    for reg_k, Xr in X_cw_by_regime.items():
        if len(Xr) == 0:
            continue
        pu = best_ridge.predict(scaler.transform(Xr)).astype(np.float32)
        reg_eval_r[str(reg_k)] = _eval_cw_ndcg(val_cold_users, pu, warm_book_ids, item_factors, cw_val, relevance_threshold=rel_thr)
    cw5_r = reg_eval_r.get("5", {"ndcg@10": 0.0, "recall@10": 0.0})
    r_entry = {
        "embedding": emb_name,
        "model_type": "ridge",
        "alpha": best_alpha,
        "val_factor_mse": round(best_r_mse, 5),
        "val_factor_cosine": round(cos_ridge, 5),
        "cold_warm_val_by_k": reg_eval_r,
    }
    results.append(r_entry)
    print(f"[user_map:{profile}] Ridge(alpha={best_alpha}) -> MSE={best_r_mse:.4f}, cos={cos_ridge:.4f}, CW5_NDCG@10={cw5_r['ndcg@10']:.4f}")
    score = cw5_r["ndcg@10"] + 0.001 * cos_ridge
    if score > best_score:
        best_score = score
        best_bundle = {"entry": r_entry, "kind": "ridge", "model": best_ridge, "scaler": scaler}

    # 2) PyTorch MLP
    mlpcfg = mcfg["mlp"]
    for variant, cw in [("mlp_mse", 0.0), ("mlp_mse_cos", 0.15)]:
        model, mlp_meta = train_mlp_mapper(
            X_tr, Y_tr, X_va, Y_va,
            hidden_dims=list(mlpcfg["hidden_dims"]),
            dropout=float(mlpcfg["dropout"]),
            weight_decay=float(mlpcfg["weight_decay"]),
            lr=float(mlpcfg["lr"]),
            batch_size=int(mlpcfg["batch_size"]),
            epochs=int(mlpcfg["epochs"]),
            patience=int(mlpcfg["patience"]),
            cosine_weight=cw,
            seed=seed,
        )
        pv_m = predict_mlp(model, X_va, mlp_meta["x_mean"], mlp_meta["x_std"])
        mse_m = float(mean_squared_error(Y_va, pv_m))
        cos_m = _cosine_mean(pv_m, Y_va)
        reg_eval_m = {}
        for reg_k, Xr in X_cw_by_regime.items():
            if len(Xr) == 0:
                continue
            pu = predict_mlp(model, Xr, mlp_meta["x_mean"], mlp_meta["x_std"])
            reg_eval_m[str(reg_k)] = _eval_cw_ndcg(val_cold_users, pu, warm_book_ids, item_factors, cw_val, relevance_threshold=rel_thr)
        cw5_m = reg_eval_m.get("5", {"ndcg@10": 0.0, "recall@10": 0.0})
        m_entry = {
            "embedding": emb_name,
            "model_type": variant,
            "cosine_weight": cw,
            "best_epoch": mlp_meta["best_epoch"],
            "val_factor_mse": round(mse_m, 5),
            "val_factor_cosine": round(cos_m, 5),
            "cold_warm_val_by_k": reg_eval_m,
        }
        results.append(m_entry)
        print(f"[user_map:{profile}] {variant} (ep={mlp_meta['best_epoch']}) -> MSE={mse_m:.4f}, cos={cos_m:.4f}, CW5_NDCG@10={cw5_m['ndcg@10']:.4f}")
        score = cw5_m["ndcg@10"] + 0.001 * cos_m
        if score > best_score:
            best_score = score
            best_bundle = {"entry": m_entry, "kind": "mlp", "model": model, "mlp_meta": mlp_meta, "input_dim": int(X_tr.shape[1])}

    assert best_bundle is not None
    sel = best_bundle["entry"]
    print(f"[user_map:{profile}] SELECTED BEST: {sel['model_type']} (emb={emb_name})")

    if best_bundle["kind"] == "ridge":
        joblib.dump({"model": best_bundle["model"], "scaler": best_bundle["scaler"]}, out_dir / "best_user_mapper.joblib")
    else:
        torch.save(
            {
                "state_dict": best_bundle["model"].state_dict(),
                "input_dim": best_bundle["input_dim"],
                "output_dim": rank,
                "hidden_dims": best_bundle["mlp_meta"]["hidden_dims"],
                "dropout": best_bundle["mlp_meta"]["dropout"],
                "x_mean": best_bundle["mlp_meta"]["x_mean"],
                "x_std": best_bundle["mlp_meta"]["x_std"],
            },
            out_dir / "best_user_mapper.pt",
        )

    meta = {
        "profile": profile,
        "user_mapping_version": f"umap_{profile}_{emb_name}_{sel['model_type']}_v1",
        "embedding_used": emb_name,
        "embedding_dim": emb_dim,
        "num_genres_vocab": len(genres_list),
        "input_dim": int(X_tr.shape[1]),
        "rank": rank,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": round(time.time() - t0, 2),
        "train_samples": int(X_tr.shape[0]),
        "val_users": int(X_va.shape[0]),
        "selected": sel,
        "all_candidates": results,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main():
    parser = argparse.ArgumentParser(description="Train Ridge & MLP user preference -> ALS factor mappers.")
    parser.add_argument("--profile", default="dev", choices=["smoke", "dev", "standard"])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    train_user_mapping(args.profile, force=args.force)


if __name__ == "__main__":
    main()
