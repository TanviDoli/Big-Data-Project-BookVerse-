"""Apache Spark DataFrame audit & preprocessing pipeline for the 6 Goodreads files.

Reads immutable raw files with explicit schemas, audits missingness/duplicates/ratings,
joins ID maps + authors + genres, filters coherent explicit 1-5 interaction histories,
and writes clean partitioned Parquet + audit JSON/Markdown reports.

Usage:
    python -m ml.preprocessing.spark_prepare --profile dev
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from pyspark.sql import functions as F
from pyspark.sql.types import (
    ArrayType,
    IntegerType,
    MapType,
    StringType,
    StructField,
    StructType,
)

from ml.config import (
    build_spark_session,
    get_data_dir,
    get_raw_paths,
    get_reports_dir,
    load_config,
)


BOOK_ID_MAP_SCHEMA = StructType(
    [
        StructField("book_id_csv", IntegerType(), False),
        StructField("book_id", StringType(), False),
    ]
)

USER_ID_MAP_SCHEMA = StructType(
    [
        StructField("user_id_csv", IntegerType(), False),
        StructField("user_id", StringType(), False),
    ]
)

INTERACTION_SCHEMA = StructType(
    [
        StructField("user_id", IntegerType(), True),
        StructField("book_id", IntegerType(), True),
        StructField("is_read", IntegerType(), True),
        StructField("rating", IntegerType(), True),
        StructField("is_reviewed", IntegerType(), True),
    ]
)

AUTHOR_SCHEMA = StructType(
    [
        StructField("author_id", StringType(), True),
        StructField("name", StringType(), True),
        StructField("average_rating", StringType(), True),
        StructField("ratings_count", StringType(), True),
        StructField("text_reviews_count", StringType(), True),
    ]
)

GENRE_SCHEMA = StructType(
    [
        StructField("book_id", StringType(), True),
        StructField("genres", MapType(StringType(), IntegerType()), True),
    ]
)

BOOK_AUTHOR_LINK_SCHEMA = StructType(
    [
        StructField("author_id", StringType(), True),
        StructField("role", StringType(), True),
    ]
)

# Explicit lean schema omits popular_shelves & similar_books bloat for 13.5 GB RAM safety
BOOK_JSON_SCHEMA = StructType(
    [
        StructField("book_id", StringType(), True),
        StructField("work_id", StringType(), True),
        StructField("title", StringType(), True),
        StructField("title_without_series", StringType(), True),
        StructField("description", StringType(), True),
        StructField("authors", ArrayType(BOOK_AUTHOR_LINK_SCHEMA), True),
        StructField("series", ArrayType(StringType()), True),
        StructField("isbn", StringType(), True),
        StructField("isbn13", StringType(), True),
        StructField("publication_year", StringType(), True),
        StructField("publisher", StringType(), True),
        StructField("language_code", StringType(), True),
        StructField("num_pages", StringType(), True),
        StructField("format", StringType(), True),
        StructField("average_rating", StringType(), True),
        StructField("ratings_count", StringType(), True),
        StructField("text_reviews_count", StringType(), True),
        StructField("image_url", StringType(), True),
        StructField("url", StringType(), True),
    ]
)


def _stream_prefix_csv(src: Path, dst: Path, max_rows: int) -> int:
    """Copy header + first N lines of CSV sequentially (preserves complete user histories)."""
    if dst.exists() and dst.stat().st_size > 0:
        with open(dst, "r", encoding="utf-8") as f:
            existing = sum(1 for _ in f) - 1
        if existing >= max_rows:
            return existing
    dst.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(src, "r", encoding="utf-8", errors="replace") as fin, open(
        dst, "w", encoding="utf-8", newline=""
    ) as fout:
        header = fin.readline()
        fout.write(header)
        for line in fin:
            fout.write(line)
            count += 1
            if count >= max_rows:
                break
    return count


def _count_file_lines_fast(path: Path) -> int:
    count = 0
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            count += chunk.count(b"\n")
    return count


def run_prepare(profile: str, force: bool = False) -> dict:
    t0 = time.time()
    cfg = load_config()
    if profile not in cfg["profiles"]:
        raise ValueError(f"Unknown profile '{profile}'. Available: {list(cfg['profiles'].keys())}")
    pcfg = cfg["profiles"][profile]
    raw_paths = get_raw_paths(cfg)
    out_dir = get_data_dir(profile)
    out_dir.mkdir(parents=True, exist_ok=True)
    reports_dir = get_reports_dir() / "dataset_audit"
    reports_dir.mkdir(parents=True, exist_ok=True)

    done_marker = out_dir / "_READY.json"
    if done_marker.exists() and not force:
        print(f"[prepare:{profile}] Already prepared at {out_dir}. Skipping (use --force to rebuild).")
        return json.loads(done_marker.read_text(encoding="utf-8"))

    # Verify all 6 raw files exist
    file_sizes = {}
    for k, p in raw_paths.items():
        if not p.exists():
            raise FileNotFoundError(f"Missing required Goodreads file ({k}): {p}")
        file_sizes[k] = p.stat().st_size
    print(f"[prepare:{profile}] Verified all 6 raw Goodreads files.")

    # Step 1: Extract coherent prefix of interactions (sorted by user_id -> preserves full user histories!)
    scan_limit = int(pcfg["interaction_scan_limit"])
    prefix_csv = out_dir / "_raw_interactions_prefix.csv"
    t_prefix = time.time()
    n_scanned = _stream_prefix_csv(raw_paths["interactions_csv"], prefix_csv, scan_limit)
    print(f"[prepare:{profile}] Prepared interaction prefix: {n_scanned:,} rows ({time.time() - t_prefix:.1f}s)")

    spark = build_spark_session(app_name=f"BookVerse-Prepare-{profile}")
    try:
        # Audit ID maps
        book_id_map = (
            spark.read.csv(str(raw_paths["book_id_map_csv"]), header=True, schema=BOOK_ID_MAP_SCHEMA)
            .dropna(subset=["book_id_csv", "book_id"])
            .dropDuplicates(["book_id_csv"])
        )
        user_id_map = (
            spark.read.csv(str(raw_paths["user_id_map_csv"]), header=True, schema=USER_ID_MAP_SCHEMA)
            .dropna(subset=["user_id_csv", "user_id"])
            .dropDuplicates(["user_id_csv"])
        )
        total_book_map_rows = book_id_map.count()
        total_user_map_rows = user_id_map.count()
        print(f"[prepare:{profile}] ID maps: books={total_book_map_rows:,}, users={total_user_map_rows:,}")

        # Read interactions prefix
        raw_inter = spark.read.csv(str(prefix_csv), header=True, schema=INTERACTION_SCHEMA)
        raw_inter_count = raw_inter.count()
        null_inter_rows = raw_inter.filter(
            F.col("user_id").isNull() | F.col("book_id").isNull() | F.col("rating").isNull()
        ).count()

        rating_dist_rows = (
            raw_inter.groupBy("rating")
            .count()
            .orderBy("rating")
            .collect()
        )
        rating_dist = {str(r["rating"]): int(r["count"]) for r in rating_dist_rows}

        is_read_dist_rows = raw_inter.groupBy("is_read").count().collect()
        is_read_dist = {str(r["is_read"]): int(r["count"]) for r in is_read_dist_rows}

        # Zero ratings = implicit/read/shelved without explicit star rating; keep separate!
        implicit_inter = raw_inter.filter(
            F.col("user_id").isNotNull() & F.col("book_id").isNotNull() & (F.col("rating") == 0)
        )
        implicit_count = implicit_inter.count()

        # Valid explicit 1-5 ratings deduplicated per (user_id_csv, book_id_csv)
        explicit_raw = (
            raw_inter.filter(
                F.col("user_id").isNotNull()
                & F.col("book_id").isNotNull()
                & F.col("rating").between(1, 5)
            )
            .withColumnRenamed("user_id", "user_id_csv")
            .withColumnRenamed("book_id", "book_id_csv")
        )
        explicit_before_dedup = explicit_raw.count()
        explicit_dedup = explicit_raw.groupBy("user_id_csv", "book_id_csv").agg(
            F.max("rating").alias("rating"),
            F.max("is_read").alias("is_read"),
            F.max("is_reviewed").alias("is_reviewed"),
        )
        explicit_after_dedup = explicit_dedup.count()
        dup_explicit_count = explicit_before_dedup - explicit_after_dedup
        print(
            f"[prepare:{profile}] Interactions scanned={raw_inter_count:,}, "
            f"zero/implicit={implicit_count:,}, explicit(1-5)={explicit_after_dedup:,} (dups={dup_explicit_count:,})"
        )

        # Map book_id_csv -> canonical Goodreads book_id BEFORE touching 9.2GB books JSON
        explicit_mapped = (
            explicit_dedup.join(book_id_map, on="book_id_csv", how="inner")
            .join(user_id_map.withColumnRenamed("user_id", "user_hash"), on="user_id_csv", how="inner")
        )
        explicit_mapped.cache()
        mapped_count = explicit_mapped.count()

        # Iterative filter by min book/user activity + cap to top/coherent subset
        min_b = int(pcfg["min_book_interactions"])
        min_u = int(pcfg["min_user_interactions"])
        max_books = int(pcfg["max_books"])
        max_users = int(pcfg["max_users"])

        # Pre-select candidate books and users coherently
        top_books = (
            explicit_mapped.groupBy("book_id")
            .count()
            .filter(F.col("count") >= min_b)
            .orderBy(F.desc("count"))
            .limit(max_books)
            .select("book_id")
        )
        filt = explicit_mapped.join(F.broadcast(top_books), on="book_id", how="inner")

        # 2-pass k-core refinement for coherent user/book density
        for _pass in range(2):
            valid_users = (
                filt.groupBy("user_id_csv")
                .count()
                .filter(F.col("count") >= min_u)
                .orderBy(F.desc("count"))
                .limit(max_users)
                .select("user_id_csv")
            )
            filt = filt.join(valid_users, on="user_id_csv", how="inner")
            valid_books = (
                filt.groupBy("book_id")
                .count()
                .filter(F.col("count") >= min_b)
                .select("book_id")
            )
            filt = filt.join(valid_books, on="book_id", how="inner")

        filt.cache()
        pre_meta_ratings = filt.count()
        cand_book_ids = filt.select("book_id").distinct()
        cand_book_count = cand_book_ids.count()
        print(f"[prepare:{profile}] After k-core: ratings={pre_meta_ratings:,}, candidate books={cand_book_count:,}")

        # Read genres (190 MB) & filter to candidate books
        genres_df = (
            spark.read.schema(GENRE_SCHEMA)
            .json(str(raw_paths["genres_json"]))
            .dropna(subset=["book_id"])
            .join(F.broadcast(cand_book_ids), on="book_id", how="inner")
            .dropDuplicates(["book_id"])
        )

        # Read authors (101 MB)
        authors_df = (
            spark.read.schema(AUTHOR_SCHEMA)
            .json(str(raw_paths["authors_json"]))
            .dropna(subset=["author_id", "name"])
            .dropDuplicates(["author_id"])
            .select(
                "author_id",
                F.trim(F.col("name")).alias("name"),
                F.col("average_rating").cast("double").alias("average_rating"),
                F.col("ratings_count").cast("int").alias("ratings_count"),
            )
        )

        # Read ONLY candidate books from 9.2 GB goodreads_books.json with lean explicit schema
        t_books = time.time()
        books_raw = (
            spark.read.schema(BOOK_JSON_SCHEMA)
            .json(str(raw_paths["books_json"]))
            .join(F.broadcast(cand_book_ids), on="book_id", how="inner")
            .dropDuplicates(["book_id"])
        )

        # Extract primary author_ids array (up to 4 authors) and clean metadata fields
        books_clean = books_raw.select(
            F.col("book_id"),
            F.when(
                F.col("work_id").isNotNull() & (F.trim(F.col("work_id")) != ""),
                F.trim(F.col("work_id")),
            )
            .otherwise(F.col("book_id"))
            .alias("work_id"),
            F.trim(F.col("title")).alias("title"),
            F.trim(F.col("title_without_series")).alias("title_without_series"),
            F.trim(F.col("description")).alias("description"),
            F.slice(
                F.transform(F.coalesce(F.col("authors"), F.array()), lambda x: x["author_id"]),
                1,
                4,
            ).alias("author_ids"),
            F.slice(F.coalesce(F.col("series"), F.array()), 1, 3).alias("series"),
            F.trim(F.col("isbn")).alias("isbn"),
            F.trim(F.col("isbn13")).alias("isbn13"),
            F.col("publication_year").cast("int").alias("publication_year"),
            F.trim(F.col("publisher")).alias("publisher"),
            F.lower(F.trim(F.col("language_code"))).alias("language_code"),
            F.col("num_pages").cast("int").alias("num_pages"),
            F.trim(F.col("format")).alias("format"),
            F.col("average_rating").cast("double").alias("historical_avg_rating"),
            F.col("ratings_count").cast("int").alias("historical_ratings_count"),
            F.col("text_reviews_count").cast("int").alias("historical_reviews_count"),
            F.trim(F.col("image_url")).alias("image_url"),
            F.trim(F.col("url")).alias("goodreads_url"),
        ).filter(F.col("title").isNotNull() & (F.col("title") != ""))

        # Resolve author names via Spark explode + join + collect_list
        book_author_pairs = (
            books_clean.select("book_id", F.explode_outer("author_ids").alias("author_id"))
            .filter(F.col("author_id").isNotNull() & (F.col("author_id") != ""))
            .join(authors_df.select("author_id", "name"), on="author_id", how="inner")
        )
        book_author_names = book_author_pairs.groupBy("book_id").agg(
            F.collect_list("name").alias("author_names")
        )
        used_authors = (
            book_author_pairs.select("author_id")
            .distinct()
            .join(authors_df, on="author_id", how="inner")
        )

        # Join genres & sort top genre labels by vote count in Spark SQL
        books_joined = (
            books_clean.join(book_author_names, on="book_id", how="left")
            .join(genres_df, on="book_id", how="left")
            .withColumn(
                "genre_names",
                F.when(
                    F.col("genres").isNotNull(),
                    F.expr(
                        "transform(array_sort(map_entries(genres), "
                        "(l, r) -> CASE WHEN l.value > r.value THEN -1 WHEN l.value < r.value THEN 1 ELSE 0 END), "
                        "x -> x.key)"
                    ),
                ).otherwise(F.array().cast("array<string>")),
            )
            .withColumn("author_names", F.coalesce(F.col("author_names"), F.array().cast("array<string>")))
            .withColumn("has_description", F.length(F.coalesce(F.col("description"), F.lit(""))) >= 20)
            .withColumn(
                "has_valid_cover",
                F.col("image_url").isNotNull()
                & F.col("image_url").startswith("http")
                & (~F.lower(F.col("image_url")).contains("nophoto")),
            )
            .drop("genres")
        )

        # Write books, authors Parquet
        books_path = out_dir / "books.parquet"
        authors_path = out_dir / "authors.parquet"
        books_joined.repartition(8).write.mode("overwrite").parquet(str(books_path))
        used_authors.repartition(4).write.mode("overwrite").parquet(str(authors_path))

        final_books = spark.read.parquet(str(books_path))
        valid_final_book_ids = final_books.select("book_id")
        final_ratings_raw = filt.join(F.broadcast(valid_final_book_ids), on="book_id", how="inner")

        # Create deterministic contiguous integer IDs for Spark ALS (required int32 range)
        user_index_df = (
            final_ratings_raw.select("user_id_csv", "user_hash")
            .distinct()
            .orderBy("user_id_csv")
            .withColumn("user_idx", (F.monotonically_increasing_id()).cast("int"))
        )
        # Use row_number over deterministic order for guaranteed contiguous 0..U-1 indices
        from pyspark.sql.window import Window

        user_index_df = (
            final_ratings_raw.select("user_id_csv", "user_hash")
            .distinct()
            .withColumn("user_idx", F.row_number().over(Window.orderBy("user_id_csv")) - 1)
        )
        book_index_df = (
            valid_final_book_ids.distinct()
            .withColumn("book_idx", F.row_number().over(Window.orderBy("book_id")) - 1)
        )

        user_index_df.write.mode("overwrite").parquet(str(out_dir / "user_map.parquet"))
        book_index_df.write.mode("overwrite").parquet(str(out_dir / "book_map.parquet"))

        final_ratings = (
            final_ratings_raw.join(user_index_df.select("user_id_csv", "user_idx"), on="user_id_csv", how="inner")
            .join(book_index_df, on="book_id", how="inner")
            .select("user_idx", "book_idx", "user_id_csv", "book_id", "rating", "is_read", "is_reviewed")
        )
        ratings_path = out_dir / "ratings.parquet"
        final_ratings.repartition(8).write.mode("overwrite").parquet(str(ratings_path))

        # Re-read counts & rich audit stats
        r_df = spark.read.parquet(str(ratings_path))
        b_df = spark.read.parquet(str(books_path))
        a_df = spark.read.parquet(str(authors_path))

        n_ratings = r_df.count()
        n_users = r_df.select("user_idx").distinct().count()
        n_books = b_df.count()
        n_works = b_df.select("work_id").distinct().count()
        n_authors = a_df.count()
        n_with_desc = b_df.filter(F.col("has_description")).count()
        n_with_cover = b_df.filter(F.col("has_valid_cover")).count()
        n_with_genres = b_df.filter(F.size("genre_names") > 0).count()
        n_with_authors = b_df.filter(F.size("author_names") > 0).count()
        n_english = b_df.filter(F.col("language_code").isin("eng", "en-us", "en-gb", "en-ca", "en")).count()

        clean_rating_dist = {
            str(r["rating"]): int(r["count"])
            for r in r_df.groupBy("rating").count().orderBy("rating").collect()
        }
        sparsity = 1.0 - (n_ratings / float(max(1, n_users * n_books)))
        avg_user_ratings = n_ratings / float(max(1, n_users))
        avg_book_ratings = n_ratings / float(max(1, n_books))

        top_genres_rows = (
            b_df.select(F.explode("genre_names").alias("genre"))
            .groupBy("genre")
            .count()
            .orderBy(F.desc("count"))
            .limit(20)
            .collect()
        )
        top_genres = [{"genre": r["genre"], "book_count": int(r["count"])} for r in top_genres_rows]

        # Write small implicit sample stats for audit (do not bloat disk)
        print(
            f"[prepare:{profile}] Books JSON filtered in {time.time() - t_books:.1f}s | "
            f"Final: ratings={n_ratings:,}, users={n_users:,}, books={n_books:,}, works={n_works:,}, sparsity={sparsity:.5f}"
        )

        # Remove temp prefix CSV to save C: space
        if prefix_csv.exists():
            prefix_csv.unlink()

        audit = {
            "profile": profile,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "runtime_seconds": round(time.time() - t0, 2),
            "raw_files_bytes": file_sizes,
            "total_id_map_counts": {
                "book_id_map_rows": total_book_map_rows,
                "user_id_map_rows": total_user_map_rows,
            },
            "interaction_scan": {
                "scan_limit": scan_limit,
                "rows_scanned": raw_inter_count,
                "null_key_or_rating_rows": null_inter_rows,
                "zero_rating_implicit_rows": implicit_count,
                "explicit_1_to_5_before_dedup": explicit_before_dedup,
                "explicit_1_to_5_after_dedup": explicit_after_dedup,
                "duplicate_explicit_pairs": dup_explicit_count,
                "explicit_mapped_rows": mapped_count,
                "raw_rating_distribution": rating_dist,
                "is_read_distribution": is_read_dist,
                "zero_rating_note": (
                    "In UCSD Goodreads interactions, rating=0 indicates a shelved/read interaction "
                    "without an explicit 1-5 star score; excluded from explicit ALS and tracked separately."
                ),
            },
            "cleaned_dataset": {
                "num_ratings": n_ratings,
                "num_users": n_users,
                "num_books": n_books,
                "num_unique_works": n_works,
                "num_authors": n_authors,
                "sparsity": round(sparsity, 6),
                "density": round(1.0 - sparsity, 6),
                "avg_ratings_per_user": round(avg_user_ratings, 2),
                "avg_ratings_per_book": round(avg_book_ratings, 2),
                "clean_rating_distribution": clean_rating_dist,
                "min_book_interactions": min_b,
                "min_user_interactions": min_u,
                "books_with_description": n_with_desc,
                "books_with_description_pct": round(100.0 * n_with_desc / max(1, n_books), 2),
                "books_with_valid_cover": n_with_cover,
                "books_with_valid_cover_pct": round(100.0 * n_with_cover / max(1, n_books), 2),
                "books_with_genres": n_with_genres,
                "books_with_genres_pct": round(100.0 * n_with_genres / max(1, n_books), 2),
                "books_with_authors": n_with_authors,
                "books_with_authors_pct": round(100.0 * n_with_authors / max(1, n_books), 2),
                "books_tagged_english": n_english,
                "top_genres": top_genres,
            },
            "output_paths": {
                "ratings_parquet": str(ratings_path),
                "books_parquet": str(books_path),
                "authors_parquet": str(authors_path),
                "user_map_parquet": str(out_dir / "user_map.parquet"),
                "book_map_parquet": str(out_dir / "book_map.parquet"),
            },
        }

        audit_json = reports_dir / f"audit_{profile}.json"
        audit_json.write_text(json.dumps(audit, indent=2), encoding="utf-8")
        done_marker.write_text(json.dumps(audit, indent=2), encoding="utf-8")

        md_lines = [
            f"# BookVerse Dataset Audit Report — `{profile}`",
            "",
            f"- Generated: `{audit['generated_at']}`",
            f"- Runtime: `{audit['runtime_seconds']}s`",
            f"- Total `book_id_map.csv` rows: `{total_book_map_rows:,}`",
            f"- Total `user_id_map.csv` rows: `{total_user_map_rows:,}`",
            "",
            "## Interaction Scan & Zero-Rating Semantics",
            f"- Scanned prefix rows: `{raw_inter_count:,}` (sorted by `user_id` to preserve complete user histories)",
            f"- Null key/rating rows: `{null_inter_rows:,}`",
            f"- Implicit `rating == 0` rows (excluded from explicit ALS): `{implicit_count:,}`",
            f"- Explicit `1..5` rows before/after deduplication: `{explicit_before_dedup:,}` / `{explicit_after_dedup:,}` (duplicates: `{dup_explicit_count:,}`)",
            f"- Raw rating distribution: `{rating_dist}`",
            "",
            "## Cleaned Coherent Subset",
            f"- Explicit ratings: `{n_ratings:,}`",
            f"- Unique users: `{n_users:,}` (avg `{avg_user_ratings:.2f}` ratings/user)",
            f"- Unique books: `{n_books:,}` (`{n_works:,}` unique `work_id`s, avg `{avg_book_ratings:.2f}` ratings/book)",
            f"- Matrix sparsity: `{sparsity * 100:.4f}%`",
            f"- Authors linked: `{n_authors:,}`",
            f"- Books with description (>=20 chars): `{n_with_desc:,}` ({audit['cleaned_dataset']['books_with_description_pct']}%)",
            f"- Books with valid non-placeholder cover: `{n_with_cover:,}` ({audit['cleaned_dataset']['books_with_valid_cover_pct']}%)",
            f"- Books with genres: `{n_with_genres:,}` ({audit['cleaned_dataset']['books_with_genres_pct']}%)",
            f"- Books with authors: `{n_with_authors:,}` ({audit['cleaned_dataset']['books_with_authors_pct']}%)",
            "",
            "## Top Genres",
            "| Genre | Books |",
            "|---|---:|",
        ]
        for g in top_genres:
            md_lines.append(f"| {g['genre']} | {g['book_count']:,} |")
        (reports_dir / f"audit_{profile}.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

        return audit
    finally:
        spark.stop()


def main():
    parser = argparse.ArgumentParser(description="Prepare BookVerse Goodreads Parquet dataset via Spark.")
    parser.add_argument("--profile", default="dev", choices=["smoke", "dev", "standard"])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    run_prepare(args.profile, force=args.force)


if __name__ == "__main__":
    main()
