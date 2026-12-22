"""Train & compare Ridge and MLP book embedding -> ALS item factor mappers.

Compares all available NLP representations (tfidf_svd, word2vec, minilm) across:
- Ridge Regression (tuned alpha on internal warm val split)
- PyTorch MLP (GELU, LayerNorm, Dropout, AdamW, early stopping, MSE vs MSE+Cosine)
Selects the winner using downstream Warm/Cold validation NDCG@10 (with factor MSE/cosine reported).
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

from ml.config import get_artifacts_dir, get_splits_dir, load_config
from ml.mappings.mlp_model import predict_mlp, train_mlp_mapper


def _cosine_mean(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a, axis=1) + 1e-8
    nb = np.linalg.norm(b, axis=1) + 1e-8
    return float(np.mean(np.sum(a * b, axis=1) / (na * nb)))


def _quick_wc_ndcg_at_k(
    user_ids: np.ndarray,
    user_factors: np.ndarray,
    cand_book_ids: list[str],
    cand_item_factors: np.ndarray,
    wc_val_df: pd.DataFrame,
    relevance_threshold: int = 4,
    k: int = 10,
) -> dict:
    """Compute Warm/Cold validation Recall@10 and NDCG@10 over cold_val candidate books."""
    u_to_row = {int(u): i for i, u in enumerate(user_ids)}
    b_to_col = {str(b): j for j, b in enumerate(cand_book_ids)}
    rel = wc_val_df[wc_val_df["rating"] >= relevance_threshold].copy()
    if len(rel) == 0 or len(cand_book_ids) == 0:
        return {"recall@10": 0.0, "ndcg@10": 0.0, "users_evaluated": 0}

    grouped = rel.groupby("user_idx")["book_id"].apply(lambda s: {b_to_col[str(b)] for b in s if str(b) in b_to_col})
    recalls, ndcgs = [], []
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    QT = cand_item_factors.T  # (d, C)

    for u_idx, rel_cols in grouped.items():
        if not rel_cols or int(u_idx) not in u_to_row:
            continue
        p = user_factors[u_to_row[int(u_idx)]]
        scores = p @ QT
        kk = min(k, len(scores))
        topk = np.argpartition(-scores, kk - 1)[:kk]
        topk = topk[np.argsort(-scores[topk])]
        hits = [1.0 if int(c) in rel_cols else 0.0 for c in topk]
        recalls.append(sum(hits) / float(len(rel_cols)))
        dcg = float(np.sum(np.asarray(hits) * discounts[:kk]))
        ideal = min(kk, len(rel_cols))
        idcg = float(np.sum(discounts[:ideal]))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

    return {
        "recall@10": round(float(np.mean(recalls)) if recalls else 0.0, 5),
        "ndcg@10": round(float(np.mean(ndcgs)) if ndcgs else 0.0, 5),
        "users_evaluated": len(recalls),
    }


def train_item_mapping(profile: str, force: bool = False) -> dict:
    t0 = time.time()
    cfg = load_config()
    mcfg = cfg["mappings"]
    seed = int(cfg["profiles"][profile]["seed"])
    rel_thr = int(cfg["splits"]["relevance_threshold"])

    splits_dir = get_splits_dir(profile)
    base_art = get_artifacts_dir(profile)
    als_dir = base_art / "als"
    emb_dir = base_art / "embeddings"
    out_dir = base_art / "mappings"
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "item_mapping_metadata.json"

    if meta_path.exists() and not force:
        print(f"[item_map:{profile}] Already trained. Skipping (use --force to retrain).")
        return json.loads(meta_path.read_text(encoding="utf-8"))

    # Load ALS factors
    user_ids = np.load(als_dir / "user_ids.npy")
    user_factors = np.load(als_dir / "user_factors.npy")
    item_factors = np.load(als_dir / "item_factors.npy")
    item_id_map = pd.read_parquet(als_dir / "item_id_map.parquet")
    item_id_map["book_id"] = item_id_map["book_id"].astype(str)
    bid_to_qrow = {b: i for i, b in enumerate(item_id_map["book_id"].tolist())}
    rank = int(item_factors.shape[1])

    # Load embedding book IDs & role
    emb_ids_df = pd.read_parquet(emb_dir / "embedding_book_ids.parquet")
    emb_ids_df["book_id"] = emb_ids_df["book_id"].astype(str)
    all_book_ids = emb_ids_df["book_id"].tolist()
    roles = emb_ids_df["split_role"].tolist()

    # Warm books present in both ALS & embeddings -> split 85/15 internally for mapper validation
    warm_rows = [i for i, b in enumerate(all_book_ids) if b in bid_to_qrow]
    rng = np.random.default_rng(seed)
    warm_rows = np.asarray(warm_rows, dtype=np.int64)
    rng.shuffle(warm_rows)
    n_val = max(50, int(0.15 * len(warm_rows)))
    val_rows = warm_rows[:n_val]
    tr_rows = warm_rows[n_val:]

    Y_tr = np.vstack([item_factors[bid_to_qrow[all_book_ids[i]]] for i in tr_rows]).astype(np.float32)
    Y_va = np.vstack([item_factors[bid_to_qrow[all_book_ids[i]]] for i in val_rows]).astype(np.float32)

    # Cold validation books for downstream Warm/Cold selection
    cold_val_rows = [i for i, r in enumerate(roles) if r == "cold_val"]
    cold_val_bids = [all_book_ids[i] for i in cold_val_rows]
    wc_val_df = pd.read_parquet(splits_dir / "warm_cold_val.parquet")
    wc_val_df["book_id"] = wc_val_df["book_id"].astype(str)

    # Discover available embedding files
    emb_specs = []
    for name, fname in [
        ("tfidf_svd", "tfidf_svd_embeddings.npy"),
        ("word2vec", "word2vec_embeddings.npy"),
        ("minilm", "minilm_embeddings.npy"),
    ]:
        p = emb_dir / fname
        if p.exists():
            emb_specs.append((name, p))
    if not emb_specs:
        raise FileNotFoundError(f"No embedding matrices found in {emb_dir}")

    results = []
    best_score = -1.0
    best_bundle = None

    target_norm_mean = float(np.linalg.norm(Y_tr, axis=1).mean())

    for emb_name, emb_path in emb_specs:
        X_all = np.load(emb_path).astype(np.float32)
        X_tr, X_va = X_all[tr_rows], X_all[val_rows]
        X_cold_val = X_all[cold_val_rows] if cold_val_rows else np.zeros((0, X_all.shape[1]), dtype=np.float32)

        # 1) Ridge Regression (alpha sweep on warm validation MSE)
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_va_s = scaler.transform(X_va)
        X_cold_s = scaler.transform(X_cold_val) if len(X_cold_val) > 0 else X_cold_val
        X_all_s = scaler.transform(X_all)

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
        norm_ratio_ridge = float(np.linalg.norm(pv_ridge, axis=1).mean()) / max(1e-8, target_norm_mean)
        pc_ridge = best_ridge.predict(X_cold_s).astype(np.float32) if len(X_cold_s) > 0 else np.zeros((0, rank), dtype=np.float32)
        wc_ridge = _quick_wc_ndcg_at_k(user_ids, user_factors, cold_val_bids, pc_ridge, wc_val_df, relevance_threshold=rel_thr)

        r_entry = {
            "embedding": emb_name,
            "model_type": "ridge",
            "alpha": best_alpha,
            "val_factor_mse": round(best_r_mse, 5),
            "val_factor_cosine": round(cos_ridge, 5),
            "pred_to_true_norm_ratio": round(norm_ratio_ridge, 4),
            "downstream_wc_val": wc_ridge,
        }
        results.append(r_entry)
        print(
            f"[item_map:{profile}] {emb_name} + Ridge(alpha={best_alpha}) -> "
            f"MSE={best_r_mse:.4f}, cos={cos_ridge:.4f}, WC_NDCG@10={wc_ridge['ndcg@10']:.4f}, R@10={wc_ridge['recall@10']:.4f}"
        )
        score = wc_ridge["ndcg@10"] + 0.001 * cos_ridge
        if score > best_score:
            best_score = score
            best_bundle = {
                "entry": r_entry,
                "kind": "ridge",
                "model": best_ridge,
                "scaler": scaler,
                "all_pred": best_ridge.predict(X_all_s).astype(np.float32),
            }

        # 2) PyTorch MLP (MSE and MSE+Cosine variants)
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
            pv_mlp = predict_mlp(model, X_va, mlp_meta["x_mean"], mlp_meta["x_std"])
            mse_mlp = float(mean_squared_error(Y_va, pv_mlp))
            cos_mlp = _cosine_mean(pv_mlp, Y_va)
            norm_ratio_mlp = float(np.linalg.norm(pv_mlp, axis=1).mean()) / max(1e-8, target_norm_mean)
            pc_mlp = (
                predict_mlp(model, X_cold_val, mlp_meta["x_mean"], mlp_meta["x_std"])
                if len(X_cold_val) > 0
                else np.zeros((0, rank), dtype=np.float32)
            )
            wc_mlp = _quick_wc_ndcg_at_k(user_ids, user_factors, cold_val_bids, pc_mlp, wc_val_df, relevance_threshold=rel_thr)

            m_entry = {
                "embedding": emb_name,
                "model_type": variant,
                "cosine_weight": cw,
                "best_epoch": mlp_meta["best_epoch"],
                "val_factor_mse": round(mse_mlp, 5),
                "val_factor_cosine": round(cos_mlp, 5),
                "pred_to_true_norm_ratio": round(norm_ratio_mlp, 4),
                "downstream_wc_val": wc_mlp,
            }
            results.append(m_entry)
            print(
                f"[item_map:{profile}] {emb_name} + {variant} (ep={mlp_meta['best_epoch']}) -> "
                f"MSE={mse_mlp:.4f}, cos={cos_mlp:.4f}, WC_NDCG@10={wc_mlp['ndcg@10']:.4f}, R@10={wc_mlp['recall@10']:.4f}"
            )
            score = wc_mlp["ndcg@10"] + 0.001 * cos_mlp
            if score > best_score:
                best_score = score
                best_bundle = {
                    "entry": m_entry,
                    "kind": "mlp",
                    "model": model,
                    "mlp_meta": mlp_meta,
                    "input_dim": int(X_all.shape[1]),
                    "all_pred": predict_mlp(model, X_all, mlp_meta["x_mean"], mlp_meta["x_std"]),
                }

    assert best_bundle is not None
    sel = best_bundle["entry"]
    print(f"[item_map:{profile}] SELECTED BEST: {sel['embedding']} + {sel['model_type']} -> WC_NDCG@10={sel['downstream_wc_val']['ndcg@10']:.4f}")

    # Persist best mapper artifact
    if best_bundle["kind"] == "ridge":
        joblib.dump({"model": best_bundle["model"], "scaler": best_bundle["scaler"]}, out_dir / "best_item_mapper.joblib")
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
            out_dir / "best_item_mapper.pt",
        )

    # Also save all-books predicted content factors (for evaluation & serving cold books)
    all_pred = best_bundle["all_pred"].astype(np.float32)
    assert np.isfinite(all_pred).all(), "Non-finite values in predicted item factors!"
    np.save(out_dir / "predicted_item_factors_all.npy", all_pred)

    # Save hybrid factor matrix: actual ALS factor for warm books, predicted factor for cold books
    hybrid_item_factors = all_pred.copy()
    item_factor_sources = ["content_mapped"] * len(all_book_ids)
    for i, b in enumerate(all_book_ids):
        if b in bid_to_qrow:
            hybrid_item_factors[i] = item_factors[bid_to_qrow[b]]
            item_factor_sources[i] = "als_trained"
    np.save(out_dir / "hybrid_item_factors_all.npy", hybrid_item_factors)
    pd.DataFrame(
        {"book_id": all_book_ids, "split_role": roles, "factor_source": item_factor_sources}
    ).to_parquet(out_dir / "item_factors_index.parquet", index=False)

    meta = {
        "profile": profile,
        "item_mapping_version": f"imap_{profile}_{sel['embedding']}_{sel['model_type']}_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": round(time.time() - t0, 2),
        "rank": rank,
        "train_books": len(tr_rows),
        "val_books": len(val_rows),
        "cold_val_books": len(cold_val_rows),
        "selected": sel,
        "all_candidates": results,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main():
    parser = argparse.ArgumentParser(description="Train Ridge & MLP book embedding -> ALS factor mappers.")
    parser.add_argument("--profile", default="dev", choices=["smoke", "dev", "standard"])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    train_item_mapping(args.profile, force=args.force)


if __name__ == "__main__":
    main()
