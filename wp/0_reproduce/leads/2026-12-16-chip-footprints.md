# Lead: the chips behind the README's four LORO regions cannot be regenerated

Status: cause established from the git history; effect on the numbers measured in README.md of this package.

## Finding
A fresh `mangrove chips` pull does not return the chip footprints the README results were trained
on for everglades, jamaica, mekong and sundarbans (reported by WP6, see
`wp/6_change_check/leads/2026-12-16-chip-footprints-not-reproducible.md` on its branch). The
other 7 regions and Baja north do come back identical.

## Evidence
- Baja north, pulled fresh on Dec 16: 300 chips, 694,277 mangrove px and 4,542,790 valid px,
  identical to the committed `results/generalization/baja_north.csv`.
- LORO validation splits depend only on the chip index (lon / lat) and the seed. Committed seed-42
  runs on the 4 regions have 824 / 784 / 789 / 790 training chips; the same code on today's chips
  gives 788 / 772 / 768 / 759. So the index differs.
- WP6: 0-17% of the committed loss patches fall in the same-id chip for these four regions,
  100% for the other seven.

## Cause
Commit a02f73a (Oct 23, 01:33) drew chip centers with `sample()`, which came up short where
mangrove is a small share of the box (the commit message of 4c05785 gives Jamaica 5 chips,
Mekong 27). Commit 4c05785 (01:48) switched to `stratifiedSample` and added a top-up: existing
chips are kept and new ones are drawn with seed `cfg.seed + 1000 + len(index)` and placed at
least half a chip from the old ones. The four original regions were pulled with the first sampler
and then topped up; the other seven and Baja were pulled once with the second. A clean pull uses
only the second sampler with seed 42, so it cannot rebuild the four topped-up indexes. The label
inputs did not change: Baja's pixel counts are identical.

## What it affects
Every README number that trains or tests on those four regions is tied to chips that no longer
exist outside the original machine: all of table 2.1 (LORO and pooled), figure 2, the Baja
scores of 2.3 (training data), and all change results (temporal chips reuse the chip footprints).
The index files (`data/chips/<region>/index.csv`, about 300 rows each) would be enough to pull
the same chips again.

## Next
Ask Gage for the four original `index.csv` files (or the whole original `data/chips`), then rerun
`reproduce_all.sh` on them. Proposed fix for the repo, as a separate PR: commit the chip indexes.

## Closed, Dec 18
Gage recovered the original indexes and chip rasters. On them, 40 of 46 README numbers reproduce
within 0.01 and the seeded FCN, MLP and logreg runs are identical to the committed CSVs. Only
Jamaica and Mekong were two-pass mixes; Everglades and Sundarbans were single-pass with the
first sampler. See "Rerun on the original chips" in the package README.
