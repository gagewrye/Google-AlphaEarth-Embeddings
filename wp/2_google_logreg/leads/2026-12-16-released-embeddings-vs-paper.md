# Lead (proposed, not followed): released annual embeddings score far from the paper on four datasets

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
