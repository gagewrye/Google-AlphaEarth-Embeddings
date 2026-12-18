# Original chip indexes

These are copies of the chip `index.csv` files from the local checkout at
`~/Documents/GitHub/mangrove-embed` (remote `gagewrye/mangrove-embed`). The chips were never
committed. Only the indexes are copied here: no rasters (`.npz`), embeddings or weights.
The files are byte-identical to their sources. All times are UTC, on 2026-10-23.

Columns: `chip,kind,x0,y1,lon,lat,region,crs`. Each index has 300 rows: 150 `mangrove` and
150 `random` chips, numbered `chip_0000` to `chip_0299`.

| region | rows | source | written | commit | sha256 |
|---|---|---|---|---|---|
| everglades | 300 | `data/chips2/everglades/index.csv` | 08:43 | `a02f73a` | f8afc095bd13501eea97705b77c488fb37f4770327daa0cd2eee75c3a031caca |
| jamaica | 300 | `data/chips2/jamaica/index.csv` | 08:45 + 08:49 | `a02f73a` + `4c05785` | 932e7806610ce3068cd1861264ac88ed4caa55c1dee4258722de065f633410a5 |
| mekong | 300 | `data/chips2/mekong/index.csv` | 08:42 + 08:50 | `a02f73a` + `4c05785` | 5cb77704799f66ca8750a5dfd7f669e8a7895823cba2271ee6d188827fbf8437 |
| sundarbans | 300 | `data/chips2/sundarbans/index.csv` | 08:40 | `a02f73a` | a8066e37af7b151bd14ab0ea7e1ae59c0828637eb3389ff88b9b88a353b4a07f |
| mahakam | 300 | `data/chips/mahakam/index.csv` | 10:39 | `e30ef66` | a7a57baefbe77741835b04283abe7bc3d6cabd6bdb5628fadcb1e81a1e8c0ba9 |
| matang | 300 | `data/chips/matang/index.csv` | 10:42 | `e30ef66` | 1c93c3146eaf2e9111557d0b6521da93a822cdfcc21c6015739373ffc43d3540 |
| mexico_pacific | 300 | `data/chips/mexico_pacific/index.csv` | 10:32 | `e30ef66` | 3d31c5554b8bf06b770ab195d40321b1629bc6dbfed69b2c6914fe0e03b8ee3c |
| niger_delta | 300 | `data/chips/niger_delta/index.csv` | 10:44 | `e30ef66` | 14523f60f26ccdbe4bbde7b47a3da28a7af4d2e06d6fe4e501a48107f0e1cf2a |
| papua | 300 | `data/chips/papua/index.csv` | 10:50 | `e30ef66` | 0d7bfb81d622d99fc65faefdc4a110970bdbcb8fae1205e48ed88640603e7b3c |
| para | 300 | `data/chips/para/index.csv` | 10:46 | `e30ef66` | 78ec54ce678aed902200fb0dbddd00b04d2918736ab28a919d8c62b70d196975 |
| rufiji | 300 | `data/chips/rufiji/index.csv` | 10:52 | `e30ef66` | 07acf7f99e786aafd7e1a4622fef99803830d9ade9fd2dbb384effda9cc00332 |

Commits are matched by file time only. Uncommitted edits in the working tree at the time
cannot be ruled out.

## Two chip sets
- **`data/chips2`** holds everglades, jamaica, mekong and sundarbans. The README's 4-region
  LORO results used this set: those runs record `chips_dir: data/chips2`. `chips.py` always
  writes to `data/chips`, so this set was renamed afterwards.
- **`data/chips`** holds 10 regions, with no everglades. The FCN receptive-field sweep used it:
  mekong held out, trained on the nine regions jamaica, mahakam, matang, mexico_pacific,
  niger_delta, papua, para, rufiji and sundarbans (2379 train + 321 val = 9 × 300).
  This set has its own jamaica, mekong and sundarbans indexes, which are not copied here
  because the folders above hold the `chips2` versions:
  - `data/chips/jamaica/index.csv`, 300 rows, 3a82b91960158f9b6aa05d7157be37db5ee38b849e8e39723fb5facfea9b8944
  - `data/chips/mekong/index.csv`, 300 rows, f93d70d2900bbb4af73ced5581cea56b6abb097515b50f85732dfeed733ca7df
  - `data/chips/sundarbans/index.csv`, 300 rows, 028dbb2aa678ff8c6cd4abce02f037488a881a374c62c9b160b313eb20718bb6

## Two sampling passes (chips2 jamaica and mekong)
- **jamaica:** `chip_0000`–`0154` are 5 mangrove and 150 random chips. `chip_0155`–`0299` are
  145 mangrove chips added as a top-up about 4 minutes later.
- **mekong:** `chip_0000`–`0176` are 27 mangrove and 150 random chips. `chip_0177`–`0299` are
  123 mangrove chips added as a top-up about 7 minutes later.

The top-ups started just after `4c05785` ("top-up of short regions"). Every other region was
written in a single pass.
