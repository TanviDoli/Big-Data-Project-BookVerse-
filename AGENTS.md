# BookVerse — AI Agent Operating Instructions (AGENTS.md)

## Authoritative Specification
- **`BOOKVERSE_MASTER_SPEC.md`** is the single authoritative project specification and MUST remain **unchanged**.
- Always cross-check requirements against `BOOKVERSE_MASTER_SPEC.md` and `REQUIREMENTS_TRACEABILITY.md`.

## Environment & Hardware Profile (Verified 2026-12-22)
- **OS:** Microsoft Windows 11 Home Single Language (10.0.26300, 64-bit)
- **CPU:** 13th Gen Intel(R) Core(TM) i7-1355U (10 cores, 12 logical processors)
- **RAM:** 13.55 GB total (~2.2–4 GB typically free with desktop apps running)
- **GPU:** Intel(R) Iris(R) Xe Graphics (integrated; NO NVIDIA CUDA GPU; `torch 2.14.0+cpu`, `cuda: False`)
- **Disk:** `C:` **22.1 GB free** (tight — avoid large caches/raw copies here), `D:` **212.47 GB free** (use `D:\BookVerseData` for MongoDB data dir, Spark temp/shuffle, and HuggingFace model cache)
- **Java:** OpenJDK 11.0.0.2 (`C:\Program Files\jdk-11.0.0.2`) -> compatible with **PySpark 3.5.x** (NOT PySpark 4.x which requires Java 17+)
- **Python:** `C:\Users\Tanvi\AppData\Local\Programs\Python\Python310\python.exe` (3.10.11 — preferred for PySpark 3.5.x + ML stack; venv at `.venv/`). Note: Python 3.14.2 also installed but too new for PySpark/gensim ecosystem.
- **Node/npm:** Node `v24.18.0`, npm `11.16.0` (use `npm.cmd` in PowerShell because PS script execution policy blocks `npm.ps1`)
- **WSL2:** Ubuntu installed (Stopped, version 2)
- **Docker:** Not installed
- **MongoDB:** To be installed locally (portable zip or community server) with `--dbpath D:\BookVerseData\mongodb`

## Critical Constraints
1. **Raw dataset immutability:** NEVER modify, move, delete, or duplicate the 6 Goodreads files in the workspace root (`goodreads_books.json/goodreads_books.json`, `goodreads_interactions.csv`, `book_id_map.csv`, `user_id_map.csv`, `goodreads_book_authors.json`, `goodreads_book_genres_initial.json`).
2. **Memory safety:** Keep Spark driver memory at `3g`–`4g` max (`spark.driver.memory=3g`, `spark.sql.shuffle.partitions=32`–`64`), avoid running Spark and transformer/MLP training concurrently, and stream/batch Sentence-BERT embeddings on CPU with checkpointing.
3. **No fabricated metrics or mock production data:** Every metric, count, latency number, screenshot, and test result must come from real execution on real Goodreads data.
4. **Zero default registered accounts:** No seeded users/admins in MongoDB. Admin promotion is ONLY via `scripts/promote_admin.py` for an already registered account.
5. **No research dashboard / cold-start simulator in the website.** All academic evaluation lives in `ml/evaluation/`, `scripts/`, and `reports/`.
6. **Version consistency:** Every factor vector in MongoDB and serving carries `model_version`, `als_version`, `embedding_version`, `mapping_version`, and `rank`. Never mix versions or compare raw NLP embeddings against ALS factors.
7. **Git hygiene:** Never commit raw datasets, `.env`, secrets, `node_modules`, `.venv`, MongoDB data, or large generated artifacts/binaries.
8. **Resume from checkpoints:** Check `PROJECT_STATUS.md` and `EXPERIMENT_LOG.md` before running any preprocessing or training job. Do not re-run completed stages without a concrete reason.

## Key Paths
- Code root: `C:\Users\Tanvi\Desktop\Books\Sem-6\Big Data\Case Study`
- Heavy runtime storage (configurable via `.env`): `D:\BookVerseData\` (`mongodb/`, `spark_tmp/`, `hf_cache/`, `logs/`)
- Active Python interpreter: `.venv\Scripts\python.exe` (or Python 3.10.11 if venv creation notes recorded)
