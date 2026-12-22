"""Leakage-safe train/validation/test split generator for all 4 cold-start scenarios.

Guarantees:
1. Cold books are grouped by Goodreads `work_id` so alternate editions never leak into ALS training.
2. Cold users are completely absent from ALS training; their interactions are split into
   onboarding-equivalent `support` interactions and separate `query` targets.
3. Warm/warm validation and test query interactions are removed from ALS training.
4. Automated assertions verify zero leakage across all splits and scenarios.

Note: Goodreads interactions.csv lacks reliable interaction timestamps, so we use
deterministic work-grouped and user-stratified random splits (documented limitation).
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ml.config import get_data_dir, get_splits_dir, load_config


def assert_no_leakage(
    train_df: pd.DataFrame,
    warm_books: set[str],
    cold_books: set[str],
    warm_users: set[int],
    cold_users: set[int],
    books_work_map: dict[str, str],
    scenarios: dict[str, pd.DataFrame],
    cold_support_df: pd.DataFrame,
) -> dict:
    """Strictly verify zero data leakage across entities, works, and interactions."""
    # 1. Disjoint entity sets
    assert len(warm_books & cold_books) == 0, "LEAKAGE: warm_books and cold_books overlap!"
    assert len(warm_users & cold_users) == 0, "LEAKAGE: warm_users and cold_users overlap!"

    # 2. Disjoint work_ids between warm and cold books (no edition leakage)
    warm_works = {books_work_map[b] for b in warm_books}
    cold_works = {books_work_map[b] for b in cold_books}
    overlap_works = warm_works & cold_works
    assert len(overlap_works) == 0, f"LEAKAGE: {len(overlap_works)} work_ids span warm and cold books!"

    # 3. Cold entities completely absent from ALS train
    train_users = set(train_df["user_idx"].unique().tolist())
    train_books = set(train_df["book_id"].unique().tolist())
    assert len(train_users & cold_users) == 0, "LEAKAGE: cold_users appear in ALS train!"
    assert len(train_books & cold_books) == 0, "LEAKAGE: cold_books appear in ALS train!"

    # 4. Zero exact (user_idx, book_id) overlap between train and ANY eval scenario
    train_pairs = set(zip(train_df["user_idx"].tolist(), train_df["book_id"].tolist()))
    scenario_stats = {}
    for name, df in scenarios.items():
        if len(df) == 0:
            scenario_stats[name] = 0
            continue
        pairs = set(zip(df["user_idx"].tolist(), df["book_id"].tolist()))
        overlap = len(train_pairs & pairs)
        assert overlap == 0, f"LEAKAGE: {overlap} train interactions appear in {name}!"
        scenario_stats[name] = len(df)

    # 5. Cold-user support vs cold-user query targets disjoint
    support_pairs = set(zip(cold_support_df["user_idx"].tolist(), cold_support_df["book_id"].tolist()))
    for name in ("cold_warm_val", "cold_warm_test", "cold_cold_val", "cold_cold_test"):
        df = scenarios.get(name)
        if df is None or len(df) == 0:
            continue
        pairs = set(zip(df["user_idx"].tolist(), df["book_id"].tolist()))
        ov = len(support_pairs & pairs)
        assert ov == 0, f"LEAKAGE: {ov} cold support interactions overlap with {name}!"

    return {
        "passed": True,
        "warm_books": len(warm_books),
        "cold_books": len(cold_books),
        "warm_works": len(warm_works),
        "cold_works": len(cold_works),
        "work_overlap": 0,
        "warm_users": len(warm_users),
        "cold_users": len(cold_users),
        "train_cold_user_overlap": 0,
        "train_cold_book_overlap": 0,
        "train_eval_pair_overlap": 0,
        "cold_support_query_overlap": 0,
        "scenario_counts": scenario_stats,
    }


def create_splits(profile: str, force: bool = False) -> dict:
    t0 = time.time()
    cfg = load_config()
    pcfg = cfg["profiles"][profile]
    scfg = cfg["splits"]
    seed = int(pcfg["seed"])
    rng = np.random.default_rng(seed)

    data_dir = get_data_dir(profile)
    splits_dir = get_splits_dir(profile)
    splits_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = splits_dir / "split_manifest.json"

    if manifest_path.exists() and not force:
        print(f"[splits:{profile}] Already created at {splits_dir}. Skipping (use --force to rebuild).")
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    books_df = pd.read_parquet(data_dir / "books.parquet", columns=["book_id", "work_id"])
    ratings_df = pd.read_parquet(data_dir / "ratings.parquet")
    books_df["work_id"] = books_df["work_id"].fillna(books_df["book_id"]).astype(str)
    books_df["book_id"] = books_df["book_id"].astype(str)
    ratings_df["book_id"] = ratings_df["book_id"].astype(str)

    # Filter books/users that actually appear in ratings
    rated_book_ids = set(ratings_df["book_id"].unique().tolist())
    books_df = books_df[books_df["book_id"].isin(rated_book_ids)].drop_duplicates("book_id")
    books_work_map = dict(zip(books_df["book_id"], books_df["work_id"]))

    # 1. Work-grouped cold book holdout
    unique_works = np.array(sorted(books_df["work_id"].unique().tolist()))
    rng.shuffle(unique_works)
    n_cold_works = max(1, int(round(len(unique_works) * float(pcfg["cold_book_work_ratio"]))))
    cold_works_all = set(unique_works[:n_cold_works].tolist())
    cold_books_df = books_df[books_df["work_id"].isin(cold_works_all)]
    warm_books_df = books_df[~books_df["work_id"].isin(cold_works_all)]
    cold_books = set(cold_books_df["book_id"].tolist())
    warm_books = set(warm_books_df["book_id"].tolist())

    # Split cold books deterministically into val/test halves (by work_id)
    cold_works_list = sorted(cold_works_all)
    rng.shuffle(cold_works_list)
    half_cw = len(cold_works_list) // 2
    cold_works_val = set(cold_works_list[:half_cw])
    cold_books_val = set(cold_books_df[cold_books_df["work_id"].isin(cold_works_val)]["book_id"].tolist())
    cold_books_test = cold_books - cold_books_val

    # 2. Cold user holdout (ensure cold users have >= support_k + 2 warm interactions so both support & query exist!)
    warm_book_inter = ratings_df[ratings_df["book_id"].isin(warm_books)]
    user_warm_counts = warm_book_inter.groupby("user_idx").size()
    support_k = int(scfg["cold_user_support_k"])
    eligible_cold_users = user_warm_counts[user_warm_counts >= support_k + 2].index.to_numpy(dtype=np.int64)
    all_users = np.array(sorted(ratings_df["user_idx"].unique().tolist()), dtype=np.int64)
    rng.shuffle(eligible_cold_users)
    target_cold_u = max(1, int(round(len(all_users) * float(pcfg["cold_user_ratio"]))))
    n_cold_u = min(target_cold_u, max(1, len(eligible_cold_users) // 2))
    cold_users_arr = eligible_cold_users[:n_cold_u]
    cold_users = set(int(u) for u in cold_users_arr.tolist())
    warm_users = set(int(u) for u in all_users.tolist()) - cold_users

    # Split cold users into val / test halves
    rng.shuffle(cold_users_arr)
    half_cu = len(cold_users_arr) // 2
    cold_users_val = set(int(u) for u in cold_users_arr[:half_cu].tolist())
    cold_users_test = cold_users - cold_users_val

    # 3. Partition interactions into the 4 quadrants
    is_warm_u = ratings_df["user_idx"].isin(warm_users)
    is_warm_b = ratings_df["book_id"].isin(warm_books)

    ww_all = ratings_df[is_warm_u & is_warm_b].copy()
    wc_all = ratings_df[is_warm_u & ~is_warm_b].copy()
    cw_all = ratings_df[~is_warm_u & is_warm_b].copy()
    cc_all = ratings_df[~is_warm_u & ~is_warm_b].copy()

    # 4. Warm/Warm split: hold out per-user val & test query interactions (keep >=1 in train per warm user!)
    ww_shuffled = ww_all.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    val_ratio = float(scfg["val_ratio_warm_interactions"])
    test_ratio = float(scfg["test_ratio_warm_interactions"])

    # Assign per-user rank within shuffled order
    ww_shuffled["_rk"] = ww_shuffled.groupby("user_idx").cumcount()
    ww_shuffled["_cnt"] = ww_shuffled.groupby("user_idx")["book_id"].transform("count")

    # Reserve at least 1 row in train; only users with >=3 rows get val & test rows
    n_test = np.where(ww_shuffled["_cnt"] >= 3, np.maximum(1, np.floor(ww_shuffled["_cnt"] * test_ratio).astype(int)), 0)
    n_val = np.where(ww_shuffled["_cnt"] >= 4, np.maximum(1, np.floor(ww_shuffled["_cnt"] * val_ratio).astype(int)), 0)

    is_ww_test = ww_shuffled["_rk"] < n_test
    is_ww_val = (~is_ww_test) & (ww_shuffled["_rk"] < (n_test + n_val))
    is_ww_train = (~is_ww_test) & (~is_ww_val)

    cols = ["user_idx", "book_idx", "user_id_csv", "book_id", "rating", "is_read", "is_reviewed"]
    als_train = ww_shuffled.loc[is_ww_train, cols].reset_index(drop=True)
    ww_val = ww_shuffled.loc[is_ww_val, cols].reset_index(drop=True)
    ww_test = ww_shuffled.loc[is_ww_test, cols].reset_index(drop=True)

    # Ensure every warm book in ww_val/ww_test/cw_* appears in als_train (otherwise it's effectively cold!)
    train_warm_books = set(als_train["book_id"].unique().tolist())
    orphan_books = warm_books - train_warm_books
    if orphan_books:
        # Move any orphan warm books with 0 train ratings cleanly into cold_books? Better: pull 1 row back to train if present
        ww_val_orphan = ww_val[ww_val["book_id"].isin(orphan_books)]
        ww_test_orphan = ww_test[ww_test["book_id"].isin(orphan_books)]
        moved_back = pd.concat([ww_val_orphan, ww_test_orphan], ignore_index=True)
        if len(moved_back) > 0:
            als_train = pd.concat([als_train, moved_back.drop_duplicates("book_id")], ignore_index=True)
            moved_pairs = set(zip(moved_back.drop_duplicates("book_id")["user_idx"], moved_back.drop_duplicates("book_id")["book_id"]))
            ww_val = ww_val[~ww_val.apply(lambda r: (r["user_idx"], r["book_id"]) in moved_pairs, axis=1)].reset_index(drop=True)
            ww_test = ww_test[~ww_test.apply(lambda r: (r["user_idx"], r["book_id"]) in moved_pairs, axis=1)].reset_index(drop=True)
        train_warm_books = set(als_train["book_id"].unique().tolist())
        still_orphan = warm_books - train_warm_books
        if still_orphan:
            # Remove from warm evaluation to keep exact strict warm/cold definitions
            cw_all = cw_all[~cw_all["book_id"].isin(still_orphan)].reset_index(drop=True)
            warm_books -= still_orphan
            cold_books |= still_orphan
            cold_books_test |= still_orphan

    # 5. Cold/Warm split: for each cold user, hold out `support_k` warm-book interactions as onboarding support
    cw_shuffled = cw_all.sample(frac=1.0, random_state=seed + 1).reset_index(drop=True)
    cw_shuffled["_rk"] = cw_shuffled.groupby("user_idx").cumcount()
    cold_support = cw_shuffled.loc[cw_shuffled["_rk"] < support_k, cols].reset_index(drop=True)
    cw_query = cw_shuffled.loc[cw_shuffled["_rk"] >= support_k, cols].reset_index(drop=True)

    cw_val = cw_query[cw_query["user_idx"].isin(cold_users_val)].reset_index(drop=True)
    cw_test = cw_query[cw_query["user_idx"].isin(cold_users_test)].reset_index(drop=True)

    # 6. Warm/Cold split by cold book val/test assignment
    wc_val = wc_all[wc_all["book_id"].isin(cold_books_val)][cols].reset_index(drop=True)
    wc_test = wc_all[wc_all["book_id"].isin(cold_books_test)][cols].reset_index(drop=True)

    # 7. Cold/Cold split by cold user & cold book val/test (for clean eval, keep user val/test assignment)
    cc_val = cc_all[cc_all["user_idx"].isin(cold_users_val) & cc_all["book_id"].isin(cold_books_val)][cols].reset_index(drop=True)
    cc_test = cc_all[cc_all["user_idx"].isin(cold_users_test) & cc_all["book_id"].isin(cold_books_test)][cols].reset_index(drop=True)

    # Check warm books/users present in train
    actual_warm_books = set(als_train["book_id"].unique().tolist())
    actual_warm_users = set(als_train["user_idx"].unique().tolist())

    scenarios = {
        "warm_warm_val": ww_val,
        "warm_warm_test": ww_test,
        "warm_cold_val": wc_val,
        "warm_cold_test": wc_test,
        "cold_warm_val": cw_val,
        "cold_warm_test": cw_test,
        "cold_cold_val": cc_val,
        "cold_cold_test": cc_test,
    }

    leakage_report = assert_no_leakage(
        train_df=als_train,
        warm_books=actual_warm_books,
        cold_books=cold_books,
        warm_users=actual_warm_users,
        cold_users=cold_users,
        books_work_map=books_work_map,
        scenarios=scenarios,
        cold_support_df=cold_support,
    )
    print(f"[splits:{profile}] Leakage assertions PASSED: {leakage_report['scenario_counts']}")

    # Save Parquet artifacts
    als_train.to_parquet(splits_dir / "als_train.parquet", index=False)
    cold_support.to_parquet(splits_dir / "cold_user_support.parquet", index=False)
    for name, df in scenarios.items():
        df.to_parquet(splits_dir / f"{name}.parquet", index=False)

    # Save entity role tables
    book_roles = books_df.copy()
    book_roles["split_role"] = np.where(
        book_roles["book_id"].isin(actual_warm_books),
        "warm",
        np.where(book_roles["book_id"].isin(cold_books_val), "cold_val", "cold_test"),
    )
    book_roles.to_parquet(splits_dir / "book_roles.parquet", index=False)

    user_roles = pd.DataFrame(
        {
            "user_idx": sorted(actual_warm_users | cold_users),
            "split_role": [
                "warm" if u in actual_warm_users else ("cold_val" if u in cold_users_val else "cold_test")
                for u in sorted(actual_warm_users | cold_users)
            ],
        }
    )
    user_roles.to_parquet(splits_dir / "user_roles.parquet", index=False)

    # Save user-level support simulation manifest for training user mapping on warm users
    # (Each warm user gets up to support_k random ALS-train books as simulated onboarding support!)
    manifest = {
        "profile": profile,
        "split_version": f"{profile}_v1_seed{seed}",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": round(time.time() - t0, 2),
        "seed": seed,
        "split_method": "deterministic_work_grouped_and_user_stratified",
        "timestamp_limitation": (
            "Goodreads interactions.csv does not include reliable interaction timestamps, "
            "so deterministic work-grouped cold-book and stratified cold-user/warm-query splits are used."
        ),
        "relevance_threshold": int(scfg["relevance_threshold"]),
        "cold_user_support_k": support_k,
        "counts": {
            "als_train": len(als_train),
            "cold_user_support": len(cold_support),
            **{k: len(v) for k, v in scenarios.items()},
            "warm_users": len(actual_warm_users),
            "cold_users_val": len(cold_users_val),
            "cold_users_test": len(cold_users_test),
            "warm_books": len(actual_warm_books),
            "cold_books_val": len(cold_books_val),
            "cold_books_test": len(cold_books_test),
        },
        "leakage_checks": leakage_report,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Create leakage-safe train/val/test splits.")
    parser.add_argument("--profile", default="dev", choices=["smoke", "dev", "standard"])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    create_splits(args.profile, force=args.force)


if __name__ == "__main__":
    main()
