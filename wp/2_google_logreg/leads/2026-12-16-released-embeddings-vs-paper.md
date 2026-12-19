# Lead (followed 2026-12-16/17, closed): released annual embeddings score far from the paper on four datasets

**Finding.** Google's own probes, rerun on the released v2.1 annual embeddings, score 10 to 21
points above the paper on the Canada crops evaluations and 11 to 13 points of R2 above it on ASTER
emissivity (kNN), and far below it on OpenET (R2 below 0 against 0.58). Ethiopia crops is 9 to 12
points below for kNN, and its released split (574 train / 1,956 test) is not the one the paper
describes (873 / 1,657).

**Evidence.** `results/table_max.md`, README section "Reproduction gaps over 2 points".

**What is and is not known.** OpenET is expected: monthly labels, annual embeddings. The Canada
and ASTER gains are not explained; the candidates are the single-date summary period the paper
used and the v2.0 to v2.1 model change, and neither can be tested with released data.

**Next run if wanted.** (1) Add the label month as a feature for OpenET to see how much of the gap
is the missing month. (2) For us_trees, canada and lucas_lc, compare the year of the label date
with the previous year's embedding to measure sensitivity to the year choice (about 100k extra
Earth Engine point pulls).

**Paper section.** Only the reference-benchmark paragraph; it does not touch the mangrove claims.

## Result (approved by the coordinator, run within the lead budget; no GPU, about 2.5 hours of Earth Engine pulls)

- Our year mapping is not the cause of any gap: neighbouring years lower crop and single-date
  scores by 6 to 20 points and improve nothing by more than 2.4 points.
- Canada crops: explained. The paper's input period ends on the survey date; the previous year's
  embedding, a stand-in for that, lands within 0.8-3.9 points of the paper.
- OpenET: explained. With the label month as a feature the annual embedding reaches R2 0.51
  (additive) to 0.72 (embedding x seasonal harmonics), against the paper's 0.58.
- ASTER: unexplained. Year-insensitive; kNN R2 11-13 points above the paper with lower MAE.
- lucas_lc, lcmap_lu, lcmap_luc, africa_crop_mask, ethiopia_crops: consistent with documented
  differences (summary period, v2.0 to v2.1, a released split that differs from the paper's) and
  not testable from the release.

Tables: README section "Lead: are the reproduction gaps caused by our own choices?".
