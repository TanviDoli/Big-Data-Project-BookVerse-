# BookVerse Dataset Audit Report — `dev`

- Generated: `2026-12-23T15:35:12.560668+00:00`
- Runtime: `264.96s`
- Total `book_id_map.csv` rows: `2,360,650`
- Total `user_id_map.csv` rows: `876,145`

## Interaction Scan & Zero-Rating Semantics
- Scanned prefix rows: `2,500,000` (sorted by `user_id` to preserve complete user histories)
- Null key/rating rows: `0`
- Implicit `rating == 0` rows (excluded from explicit ALS): `1,316,141`
- Explicit `1..5` rows before/after deduplication: `1,183,859` / `1,183,859` (duplicates: `0`)
- Raw rating distribution: `{'0': 1316141, '1': 21568, '2': 71829, '3': 275969, '4': 443283, '5': 371210}`

## Cleaned Coherent Subset
- Explicit ratings: `688,064`
- Unique users: `4,843` (avg `142.07` ratings/user)
- Unique books: `20,000` (`18,929` unique `work_id`s, avg `34.40` ratings/book)
- Matrix sparsity: `99.2896%`
- Authors linked: `8,598`
- Books with description (>=20 chars): `19,450` (97.25%)
- Books with valid non-placeholder cover: `13,798` (68.99%)
- Books with genres: `19,999` (100.0%)
- Books with authors: `19,999` (100.0%)

## Top Genres
| Genre | Books |
|---|---:|
| fiction | 18,994 |
| romance | 10,810 |
| fantasy, paranormal | 9,218 |
| mystery, thriller, crime | 8,561 |
| young-adult | 8,046 |
| history, historical fiction, biography | 6,659 |
| non-fiction | 2,878 |
| children | 2,639 |
| comics, graphic | 2,126 |
| poetry | 647 |
