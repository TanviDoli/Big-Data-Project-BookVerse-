"""Actual Apache Spark MLlib explicit-feedback ALS trainer with validation search.

Trains ALS only on `als_train.parquet`, selects best (rank, regParam) using validation RMSE
on `warm_warm_val.parquet`, reports NaN/dropped cold-start coverage honestly on cold entities,
and persists the Spark ALSModel plus aligned user/item factor matrices (.npy + ID lists).
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.recommendation import ALS

from ml.config import build_spark_session, get_artifacts_dir, get_splits_dir, load_config


def train_als(profile: str, force: bool = False) -> dict:
    t0 = time.time()
    cfg = load_config()
    pcfg = cfg["profiles"][profile]
    seed = int(pcfg["seed"])

    splits_dir = get_splits_dir(profile)
    art_dir = get_artifacts_dir(profile) / "als"
    art_dir.mkdir(parents=True, exist_ok=True)
    meta_path = art_dir / "als_metadata.json"

    if meta_path.exists() and not force:
        print(f"[als:{profile}] Already trained at {art_dir}. Skipping (use --force to retrain).")
        return json.loads(meta_path.read_text(encoding="utf-8"))

    ranks = [int(r) for r in pcfg["als_ranks"]]
    regs = [float(r) for r in pcfg["als_regs"]]
    max_iter = int(pcfg["als_max_iter"])

    spark = build_spark_session(app_name=f"BookVerse-ALS-{profile}")
    try:
        train_df = (
            spark.read.parquet(str(splits_dir / "als_train.parquet"))
            .selectExpr("cast(user_idx as int) as user_idx", "cast(book_idx as int) as book_idx", "cast(rating as float) as rating")
            .repartition(16)
            .cache()
        )
        val_df = (
            spark.read.parquet(str(splits_dir / "warm_warm_val.parquet"))
            .selectExpr("cast(user_idx as int) as user_idx", "cast(book_idx as int) as book_idx", "cast(rating as float) as rating")
            .cache()
        )
        wc_val_df = (
            spark.read.parquet(str(splits_dir / "warm_cold_val.parquet"))
            .selectExpr("cast(user_idx as int) as user_idx", "cast(book_idx as int) as book_idx", "cast(rating as float) as rating")
        )
        cw_val_df = (
            spark.read.parquet(str(splits_dir / "cold_warm_val.parquet"))
            .selectExpr("cast(user_idx as int) as user_idx", "cast(book_idx as int) as book_idx", "cast(rating as float) as rating")
        )

        n_train = train_df.count()
        n_val = val_df.count()
        train_mean = float(train_df.agg({"rating": "avg"}).collect()[0][0] or 0.0)
        train_centered = train_df.withColumn("rating", train_df["rating"] - train_mean).cache()
        print(
            f"[als:{profile}] Loaded train={n_train:,} (mean={train_mean:.4f}), val={n_val:,}. "
            f"Grid: ranks={ranks}, regs={regs}, maxIter={max_iter}"
        )

        evaluator = RegressionEvaluator(metricName="rmse", labelCol="rating", predictionCol="pred_rating")
        mae_eval = RegressionEvaluator(metricName="mae", labelCol="rating", predictionCol="pred_rating")

        trials = []
        best_model = None
        best_cfg = None
        best_rmse = float("inf")

        for rank in ranks:
            for reg in regs:
                tt = time.time()
                als = ALS(
                    userCol="user_idx",
                    itemCol="book_idx",
                    ratingCol="rating",
                    rank=rank,
                    regParam=reg,
                    maxIter=max_iter,
                    implicitPrefs=False,
                    nonnegative=False,
                    coldStartStrategy="nan",
                    seed=seed,
                )
                model = als.fit(train_centered)

                preds_val = model.transform(val_df).cache()
                total_val = preds_val.count()
                valid_val = (
                    preds_val.filter("prediction is not null and not isnan(prediction)")
                    .withColumn("pred_rating", preds_val["prediction"] + train_mean)
                    .cache()
                )
                n_valid_val = valid_val.count()
                rmse = float(evaluator.evaluate(valid_val)) if n_valid_val > 0 else float("inf")
                mae = float(mae_eval.evaluate(valid_val)) if n_valid_val > 0 else float("inf")
                coverage_val = n_valid_val / float(max(1, total_val))
                preds_val.unpersist()
                valid_val.unpersist()

                trial = {
                    "rank": rank,
                    "regParam": reg,
                    "maxIter": max_iter,
                    "val_rmse": round(rmse, 5),
                    "val_mae": round(mae, 5),
                    "val_coverage": round(coverage_val, 5),
                    "val_missing_nan": total_val - n_valid_val,
                    "runtime_seconds": round(time.time() - tt, 2),
                }
                trials.append(trial)
                print(
                    f"[als:{profile}] rank={rank}, reg={reg} -> val_RMSE={rmse:.4f}, val_MAE={mae:.4f}, "
                    f"cov={coverage_val:.4f} ({trial['runtime_seconds']}s)"
                )

                if rmse < best_rmse:
                    best_rmse = rmse
                    best_model = model
                    best_cfg = trial

        assert best_model is not None and best_cfg is not None

        # Explicitly demonstrate pure ALS missing predictions on unseen cold entities (do NOT drop silently!)
        wc_preds = best_model.transform(wc_val_df)
        wc_total = wc_preds.count()
        wc_valid = wc_preds.filter("prediction is not null and not isnan(prediction)").count()

        cw_preds = best_model.transform(cw_val_df)
        cw_total = cw_preds.count()
        cw_valid = cw_preds.filter("prediction is not null and not isnan(prediction)").count()

        cold_nan_report = {
            "warm_cold_val_total": wc_total,
            "warm_cold_val_predicted": wc_valid,
            "warm_cold_val_nan_coverage_failure": wc_total - wc_valid,
            "warm_cold_val_coverage": round(wc_valid / float(max(1, wc_total)), 5),
            "cold_warm_val_total": cw_total,
            "cold_warm_val_predicted": cw_valid,
            "cold_warm_val_nan_coverage_failure": cw_total - cw_valid,
            "cold_warm_val_coverage": round(cw_valid / float(max(1, cw_total)), 5),
        }
        print(f"[als:{profile}] Pure ALS cold-start NaN audit: {cold_nan_report}")

        # Save Spark ALSModel
        spark_model_path = art_dir / "spark_als_model"
        best_model.write().overwrite().save(str(spark_model_path))

        # Extract user and item factor matrices cleanly to NumPy + Parquet ID maps
        user_factors_pd = best_model.userFactors.toPandas().sort_values("id").reset_index(drop=True)
        item_factors_pd = best_model.itemFactors.toPandas().sort_values("id").reset_index(drop=True)

        user_ids = user_factors_pd["id"].to_numpy(dtype=np.int32)
        user_mat = np.vstack(user_factors_pd["features"].values).astype(np.float32)

        item_idxs = item_factors_pd["id"].to_numpy(dtype=np.int32)
        item_mat = np.vstack(item_factors_pd["features"].values).astype(np.float32)

        # Map book_idx -> canonical Goodreads book_id
        book_map = pd.read_parquet(splits_dir / "book_roles.parquet", columns=["book_id"])
        # Load full book_map from processed dir
        from ml.config import get_data_dir

        full_bmap = pd.read_parquet(get_data_dir(profile) / "book_map.parquet")
        idx_to_bid = dict(zip(full_bmap["book_idx"].astype(int), full_bmap["book_id"].astype(str)))
        item_book_ids = np.array([idx_to_bid[int(i)] for i in item_idxs], dtype=object)

        assert np.isfinite(user_mat).all(), "Non-finite values in ALS user factors!"
        assert np.isfinite(item_mat).all(), "Non-finite values in ALS item factors!"

        np.save(art_dir / "user_ids.npy", user_ids)
        np.save(art_dir / "user_factors.npy", user_mat)
        np.save(art_dir / "item_idxs.npy", item_idxs)
        np.save(art_dir / "item_factors.npy", item_mat)
        pd.DataFrame({"book_idx": item_idxs, "book_id": item_book_ids}).to_parquet(
            art_dir / "item_id_map.parquet", index=False
        )

        # Compute factor norm stats for diagnostics
        als_version = f"als_{profile}_r{best_cfg['rank']}_reg{best_cfg['regParam']}_s{seed}"
        metadata = {
            "profile": profile,
            "als_version": als_version,
            "split_version": f"{profile}_v1_seed{seed}",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "runtime_seconds": round(time.time() - t0, 2),
            "train_mean_rating": round(train_mean, 5),
            "best_config": best_cfg,
            "trials": trials,
            "cold_start_nan_audit": cold_nan_report,
            "factors": {
                "num_warm_users": int(user_mat.shape[0]),
                "num_warm_books": int(item_mat.shape[0]),
                "rank": int(user_mat.shape[1]),
                "user_norm_mean": round(float(np.linalg.norm(user_mat, axis=1).mean()), 5),
                "user_norm_std": round(float(np.linalg.norm(user_mat, axis=1).std()), 5),
                "item_norm_mean": round(float(np.linalg.norm(item_mat, axis=1).mean()), 5),
                "item_norm_std": round(float(np.linalg.norm(item_mat, axis=1).std()), 5),
            },
            "spark_model_path": str(spark_model_path),
        }
        meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print(
            f"[als:{profile}] Saved {als_version}: U={user_mat.shape}, Q={item_mat.shape}, "
            f"val_RMSE={best_cfg['val_rmse']:.4f}"
        )
        return metadata
    finally:
        spark.stop()


def main():
    parser = argparse.ArgumentParser(description="Train Spark MLlib explicit ALS model.")
    parser.add_argument("--profile", default="dev", choices=["smoke", "dev", "standard"])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    train_als(args.profile, force=args.force)


if __name__ == "__main__":
    main()
