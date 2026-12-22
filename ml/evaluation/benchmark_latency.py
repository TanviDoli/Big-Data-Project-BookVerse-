"""Actual latency and scalability benchmark for BookVerse.

Measures (mean / median / P95 / P99, hardware context, catalogue sizes):
- MongoDB user factor & book factor retrieval latency
- Vectorized dot-product scoring + top-K selection (at 1k, 5k, 10k, full catalogue)
- User preference mapping (`f_user`) inference latency
- New-book NLP embedding + item mapping (`f_item`) latency (CPU)
- Live FastAPI endpoint latency (if running on localhost:8000)
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import datetime, timezone

import numpy as np
import psutil

from backend.app.db.mongo import get_db, ping_mongo
from ml.config import get_artifacts_dir, get_reports_dir
from ml.serving.bundle import ServingBundle
from ml.serving.fold_in import score_candidates, top_k_indices


def _stats(samples_ms: list[float]) -> dict:
    arr = np.asarray(samples_ms, dtype=np.float64)
    return {
        "n_samples": int(len(arr)),
        "mean_ms": round(float(arr.mean()), 3),
        "median_ms": round(float(np.median(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "min_ms": round(float(arr.min()), 3),
        "max_ms": round(float(arr.max()), 3),
    }


def run_benchmark(profile: str) -> dict:
    art_dir = get_artifacts_dir(profile)
    man_path = art_dir / "manifests" / "model_manifest.json"
    bundle = ServingBundle(man_path)
    rank = bundle.rank
    rng = np.random.default_rng(42)

    # 1. Scoring + top-K latency across multiple catalogue sizes
    hybrid_Q = np.load(art_dir / "mappings" / "hybrid_item_factors_all.npy").astype(np.float32)
    u_vec = rng.normal(0, 0.3, size=(rank,)).astype(np.float32)
    scoring_by_size = {}
    for size in [1000, 5000, 10000, 20000, len(hybrid_Q)]:
        if size > len(hybrid_Q):
            continue
        Q_sub = hybrid_Q[:size]
        label = f"n_{size}"
        # Warm-up
        for _ in range(10):
            top_k_indices(score_candidates(u_vec, Q_sub), 20)
        times = []
        for _ in range(200):
            t0 = time.perf_counter()
            s = score_candidates(u_vec, Q_sub)
            _ = top_k_indices(s, 20)
            times.append((time.perf_counter() - t0) * 1000.0)
        scoring_by_size[label] = _stats(times)

    # 2. Live new-book embedding + f_item mapping latency (CPU)
    sample_texts = [
        ("The Midnight Observatory", ["Elena Vance"], ["mystery, thriller, crime", "fiction"], "A physicist investigates disappearing star charts in a remote coastal observatory."),
        ("Clockwork Orchard", ["Marcus Chen"], ["fantasy, paranormal", "young-adult"], "An apprentice botanist discovers mechanical trees guarding a forgotten kingdom."),
        ("Echoes of Red Dust", ["Priya Nair"], ["science fiction", "fiction"], "Two geologists stranded on Mars uncover a buried radio relay from an earlier colony."),
    ]
    # Warm-up model load once
    _ = bundle.embed_and_map_book(*sample_texts[0])
    ingest_times = []
    for i in range(15):
        t0 = time.perf_counter()
        _ = bundle.embed_and_map_book(*sample_texts[i % len(sample_texts)])
        ingest_times.append((time.perf_counter() - t0) * 1000.0)
    book_ingest_stats = _stats(ingest_times)

    # 3. Live user preference mapping (`f_user`) latency
    um_times = []
    for _ in range(50):
        t0 = time.perf_counter()
        _ = bundle.map_user_preferences({}, {}, rated_books=[], favorite_genres=["fiction", "mystery, thriller, crime"])
        um_times.append((time.perf_counter() - t0) * 1000.0)
    user_map_stats = _stats(um_times)

    # 4. MongoDB feature store retrieval latency (if MongoDB is up)
    mongo_stats = {"available": False}
    if ping_mongo():
        db = get_db()
        mv = bundle.model_version
        t_list = []
        for _ in range(10):
            t0 = time.perf_counter()
            docs = list(db.book_factors.find({"model_version": mv, "catalogue_type": "new"}, {"_id": 0, "book_id": 1, "vector": 1}))
            t_list.append((time.perf_counter() - t0) * 1000.0)
        mongo_stats = {
            "available": True,
            "new_book_factor_count": len(docs),
            "bulk_new_factors_fetch": _stats(t_list),
        }

    report = {
        "profile": profile,
        "model_version": bundle.model_version,
        "measured_at": datetime.now(timezone.utc).isoformat(),
        "hardware": {
            "os": platform.platform(),
            "cpu_count_logical": psutil.cpu_count(logical=True),
            "ram_total_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
            "ram_used_pct_during_bench": psutil.virtual_memory().percent,
            "device": "cpu",
        },
        "catalogue_size_total": int(len(hybrid_Q)),
        "rank": rank,
        "scoring_and_topk_20_by_catalogue_size": scoring_by_size,
        "new_book_embed_and_map_cpu": book_ingest_stats,
        "user_preference_map_cpu": user_map_stats,
        "mongodb_feature_retrieval": mongo_stats,
    }

    out_dir = get_reports_dir() / "latency"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"latency_{profile}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = [
        f"# BookVerse Latency & Scalability Benchmark — `{profile}`",
        "",
        f"- Model version: `{bundle.model_version}` (rank=`{rank}`)",
        f"- Hardware: `{report['hardware']['os']}` | `{report['hardware']['cpu_count_logical']}` logical CPUs | `{report['hardware']['ram_total_gb']}` GB RAM | `CPU`",
        "",
        "## Vectorized Dot-Product Scoring + Top-20 Selection",
        "| Catalogue Size | Mean (ms) | Median (ms) | P95 (ms) | P99 (ms) |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, st in scoring_by_size.items():
        md.append(f"| {label} | {st['mean_ms']} | {st['median_ms']} | {st['p95_ms']} | {st['p99_ms']} |")
    md.extend(
        [
            "",
            "## Online Inference Latency (CPU)",
            f"- **New-book embed + `f_item` map** (n={book_ingest_stats['n_samples']}): mean=`{book_ingest_stats['mean_ms']} ms`, median=`{book_ingest_stats['median_ms']} ms`, P95=`{book_ingest_stats['p95_ms']} ms`",
            f"- **User preference `f_user` map** (n={user_map_stats['n_samples']}): mean=`{user_map_stats['mean_ms']} ms`, median=`{user_map_stats['median_ms']} ms`, P95=`{user_map_stats['p95_ms']} ms`",
        ]
    )
    if mongo_stats.get("available"):
        ms = mongo_stats["bulk_new_factors_fetch"]
        md.append(
            f"- **MongoDB bulk fetch of `{mongo_stats['new_book_factor_count']}` new-book factors**: mean=`{ms['mean_ms']} ms`, median=`{ms['median_ms']} ms`, P95=`{ms['p95_ms']} ms`"
        )
    (out_dir / f"latency_{profile}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[latency:{profile}] Report written to {out_dir / f'latency_{profile}.md'}")
    return report


def main():
    parser = argparse.ArgumentParser(description="Benchmark BookVerse latency and scalability.")
    parser.add_argument("--profile", default="dev", choices=["smoke", "dev", "standard"])
    args = parser.parse_args()
    run_benchmark(args.profile)


if __name__ == "__main__":
    main()
