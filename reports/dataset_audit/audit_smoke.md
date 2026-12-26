# BookVerse Dataset Audit Report — `smoke`

- Generated: `2026-12-23T12:58:17.098691+00:00`
- Runtime: `350.15s`
- Total `book_id_map.csv` rows: `2,360,650`
- Total `user_id_map.csv` rows: `876,145`

## Interaction Scan & Zero-Rating Semantics
- Scanned prefix rows: `250,000` (sorted by `user_id` to preserve complete user histories)
- Null key/rating rows: `0`
- Implicit `rating == 0` rows (excluded from explicit ALS): `128,375`
- Explicit `1..5` rows before/after deduplication: `121,625` / `121,625` (duplicates: `0`)
- Raw rating distribution: `{'0': 128375, '1': 2034, '2': 7113, '3': 28317, '4': 47578, '5': 36583}`

## Cleaned Coherent Subset
- Explicit ratings: `60,517`
- Unique users: `518` (avg `116.83` ratings/user)
- Unique books: `7,514` (`7,274` unique `work_id`s, avg `8.05` ratings/book)
- Matrix sparsity: `98.4452%`
- Authors linked: `3,808`
- Books with description (>=20 chars): `7,376` (98.16%)
- Books with valid non-placeholder cover: `5,415` (72.07%)
- Books with genres: `7,514` (100.0%)
- Books with authors: `7,514` (100.0%)

## Top Genres
| Genre | Books |
|---|---:|
| fiction | 7,254 |
| romance | 4,145 |
| fantasy, paranormal | 3,621 |
| mystery, thriller, crime | 3,320 |
| young-adult | 3,316 |
| history, historical fiction, biography | 2,311 |
| children | 998 |
| non-fiction | 961 |
| comics, graphic | 703 |
| poetry | 238 |
