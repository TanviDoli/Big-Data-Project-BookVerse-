# BookVerse — Project Status (PROJECT_STATUS.md)

**Last updated:** 2026-12-22T18:45+05:30
**Spec:** `BOOKVERSE_MASTER_SPEC.md` (unchanged)

## Current Phase
- **Phase 1: Workspace, documents, environment audit & tracking** — IN PROGRESS

## Hardware & Environment Summary
| Component | Detected Value |
|---|---|
| OS | Windows 11 Home Single Language (10.0.26300, 64-bit) |
| CPU | Intel Core i7-1355U (10 cores / 12 threads) |
| RAM | 13.55 GB total (~2.3 GB free at initial audit) |
| GPU | Intel Iris Xe Graphics (integrated; no CUDA; PyTorch CPU fallback) |
| Storage | `C:` 22.1 GB free, `D:` 212.47 GB free |
| Java | OpenJDK 11.0.0.2 (`C:\Program Files\jdk-11.0.0.2`) |
| Python | 3.10.11 (primary for PySpark 3.5.x + ML), 3.14.2 (secondary) |
| Node / npm | v24.18.0 / 11.16.0 (`npm.cmd`) |
| Git | 2.55.0.windows.3 |
| MongoDB | Checking installation options (winget / portable zip) |
| Docker | Not installed |

## Raw Goodreads Files Verified
| File | Size (bytes) | Size (approx) | Format |
|---|---:|---:|---|
| `goodreads_books.json/goodreads_books.json` | 9,202,235,168 | 8.57 GB | JSONL (uncompressed) |
| `goodreads_interactions.csv` | 4,318,621,741 | 4.02 GB | CSV (uncompressed) |
| `goodreads_book_genres_initial.json` | 199,903,667 | 190.6 MB | JSONL |
| `goodreads_book_authors.json` | 105,936,030 | 101.0 MB | JSONL |
| `book_id_map.csv` | 37,846,957 | 36.1 MB | CSV |
| `user_id_map.csv` | 34,934,710 | 33.3 MB | CSV |

Note: Separate academic problem statement / literature review PDFs were not found in the workspace root or parent `Big Data/` directory. Referenced paper verified bibliographically: Omar, H. K., Frikha, M., & Jumaa, A. K. (2024), *"Improving Big Data Recommendation System Performance using NLP techniques with multi attributes"*, *Informatica*, 48(5), https://doi.org/10.31449/inf.v48i5.5255.

## Phase Progress
| Phase | Status | Notes |
|---|---|---|
| 1. Audit & tracking | IN PROGRESS | Hardware, raw files, schemas audited; tracking files created |
| 2. Spark preprocessing | PENDING | Needs PySpark 3.5.x + winutils/hadoop.dll setup |
| 3. Leakage-safe splits & eval framework | PENDING | |
| 4. ALS training & extraction | PENDING | |
| 5. NLP: TF-IDF, Word2Vec, MiniLM | PENDING | CPU batched inference + checkpoints |
| 6. Book embedding -> ALS mapping (Ridge/MLP) | PENDING | |
| 7. User preference -> ALS mapping (Ridge/MLP) | PENDING | |
| 8. Four-scenario scoring & comparisons | PENDING | |
| 9. MongoDB schema, indexes & import | PENDING | Portable/local MongoDB on `D:\BookVerseData\mongodb` |
| 10. FastAPI backend & auth | PENDING | |
| 11. Admin & live book ingestion | PENDING | |
| 12. React + TS + Tailwind frontend | PENDING | |
| 13. Vertical slice integration | PENDING | |
| 14. Scale up & hyperparameter optimization | PENDING | |
| 15. Final evaluation, latency & reports | PENDING | |
| 16. Browser verification, E2E tests & docs | PENDING | |

## Active Checkpoints & Artifacts
- None yet.

## Active Processes
- None.

## Blockers
- None yet. (No CUDA GPU present; documented CPU fallback enabled.)

## Next Steps
1. Verify winget/MongoDB setup and initialize Git repo if needed.
2. Create Python 3.10 `.venv` and install PySpark 3.5.5, sentence-transformers, gensim, pymongo, argon2-cffi, fastapi, etc.
3. Configure `JAVA_HOME`, `HADOOP_HOME` (with Hadoop 3.3.x `winutils.exe` & `hadoop.dll`), and `D:\BookVerseData\`.
4. Launch MongoDB locally and verify connection.
5. Run Phase 2 Spark data audit & cleaning pipeline starting with `smoke`/`dev` profile, then scale to `standard` (2–5M interactions where feasible).
