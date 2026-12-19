# WP2: tuned linear probe on Google's AlphaEarth evaluation datasets

**Question:** does a tuned linear probe beat the numbers Google reports for AlphaEarth on the 15
evaluations released with the [AlphaEarth Foundations paper](https://arxiv.org/html/2507.22291v2)?

**Answer:** on the released annual embeddings, a logistic regression tuned by cross-validation
inside the training labels beats Google's own probes (kNN and unregularised least squares, rerun by
us on the same embeddings) on 6 of 13 classification evaluations at the max label count, by 1.4 to
5.5 points of balanced accuracy (5 of them by more than 3 paired sd), is within 0.6 points on 5
and behind on 2. At 10 labels per class it is ahead on 10 of
13, mostly because Google's least-squares probe breaks down when the label count is close to the
64 embedding dimensions. At 1 label per class nothing separates the probes. On the two regression
tasks tuned ridge does not beat kNN.

Only 6 evaluations reproduce Google's reported numbers within 2 points for all three of Google's
probes, so "beats Google's reported score" can be claimed only there (4 of those 6 are wins). The
other 9 gaps were followed up (see the lead section): our year mapping is ruled out for the 7 it could be tested on (the other 2 were not tested), 3 are
explained with a test, 5 fit documented differences that the release cannot test, and 1 (ASTER)
is unexplained.

Run on 2026-12-16 from commit `ebd1a9f` (results are stamped with it). Everything below is
measured by the scripts in this folder unless it says otherwise.

## Results

### Max labels per class (Google's "max trial")

Balanced accuracy (BA), or R² for the two regression tasks. "Google" is read from the bar charts
in the paper (see [Google's reported numbers](#googles-reported-numbers)). "Ours" is Google's
protocol rerun on the released annual embeddings. The tuned probe is the mean over seeds 0-2. The
paired sd is over bootstrap resamples of the test split (over training draws for the three
evaluations with unbalanced train splits). Source: `results/table_max.csv`.

| Evaluation | n/class | Google kNN1 / kNN3 / linear | Ours kNN1 / kNN3 / linear | Largest gap | Tuned probe | Tuned − our best Google probe (± paired sd) |
|---|---|---|---|---|---|---|
| descals | 200 | 0.703 / 0.735 / 0.790 | 0.710 / 0.727 / 0.778 | −0.012 | 0.803 | +0.025 ± 0.015 |
| glance | 300 | 0.647 / 0.661 / 0.677 | 0.654 / 0.667 / 0.680 | +0.007 | 0.698 | **+0.017 ± 0.003** |
| lcmap_lc | 300 | 0.784 / 0.801 / 0.835 | 0.771 / 0.794 / 0.831 | −0.013 | 0.836 | +0.005 ± 0.003 |
| lcmap_lcc (change) | 300 | 0.751 / 0.766 / 0.784 | 0.747 / 0.763 / 0.784 | −0.004 | 0.790 | +0.006 ± 0.008 |
| lucas_lu | 300 | 0.294 / 0.305 / 0.393 | 0.290 / 0.312 / 0.389 | +0.007 | 0.415 | **+0.026 ± 0.003** |
| us_trees | 300 | 0.161 / 0.170 / 0.216 | 0.162 / 0.170 / 0.213 | −0.003 | 0.228 | **+0.014 ± 0.002** |
| *Reproduction gap over 2 points:* | | | | | | |
| africa_crop_mask | 200 | 0.862 / 0.870 / 0.890 | 0.871 / 0.864 / 0.914 | +0.024 | 0.895 | −0.019 ± 0.010 |
| lcmap_lu | 300 | 0.820 / 0.843 / 0.869 | 0.797 / 0.822 / 0.858 | −0.023 | 0.862 | +0.004 ± 0.003 |
| lucas_lc | 300 | 0.329 / 0.337 / 0.353 | 0.330 / 0.354 / 0.379 | +0.026 | 0.434 | **+0.055 ± 0.002** |
| lcmap_luc (change) | 150 | 0.792 / 0.793 / 0.747 | 0.745 / 0.774 / 0.741 | −0.048 | 0.775 | +0.001 ± 0.021 |
| canada_crops_fine | 68 | 0.466 / 0.473 / 0.491 | 0.570 / 0.585 / 0.594 | +0.112 | 0.630 | **+0.036 ± 0.006** |
| canada_crops_coarse | 75 | 0.481 / 0.487 / 0.528 | 0.670 / 0.698 / 0.706 | +0.211 | 0.703 | −0.003 ± 0.008 |
| ethiopia_crops | 49 | 0.521 / 0.457 / 0.425 | 0.400 / 0.369 / 0.440 | −0.121 | 0.396 | −0.044 ± 0.060 |
| aster_ged (R²) | 200 | 0.631 / 0.720 / 0.335 | 0.762 / 0.826 / 0.804 | +0.470 | 0.806 (ridge) | −0.020 ± 0.002 |
| openet_ensemble (R²) | 300 | 0.087 / 0.351 / 0.576 | −0.876 / −0.329 / −0.135 | −0.963 | −0.132 (ridge) | +0.002 ± 0.001 |

Bold marks a difference of more than 3 paired sd. The seed sd of the tuned probe is at most 0.005
everywhere except lcmap_luc (0.012); the test-bootstrap sd of each score is in `table_max.csv`
(0.002 for the LUCAS sets, up to 0.05 for Ethiopia).

**Tuned probe on the whole train split.** Three train splits are not class-balanced, and Google's
protocol subsamples them to the smallest class. Fitting the tuned probe on every training label
with class weights gives 0.714 on canada_crops_coarse (2,831 labels, +0.8 points over our best
Google probe), 0.650 on canada_crops_fine (5,565 labels, +5.6) and 0.462 on ethiopia_crops (574
labels, +2.2, test-bootstrap sd 0.036). This is the only setting where the class-weight sweep has
any effect; "balanced" weights were chosen every time.

**Unsupervised change (Google's dot-product threshold):** ours 0.628 (lcmap_lcc) and 0.651
(lcmap_luc) against Google's 0.713 and 0.714. The best threshold lands on the lowest value in
Google's grid (0.1), so the released annual embeddings change less from year to year than the grid
assumes.

### 1 and 10 labels per class

Full table: `results/table_lowshot.md` (mean ± seed sd; 1000 draws at 1 label, 500 at 10, per
seed). The paper gives no per-evaluation AlphaEarth numbers for these trials, so the comparison is
against our rerun of Google's probes only.

- **10 labels per class:** the tuned probe beats the best of Google's probes on 10 of 13
  classification evaluations by 1.0 to 6.8 points (lcmap_lu +6.8, descals +6.2, lucas_lu +5.1,
  glance +4.1, lcmap_lc +3.8, lcmap_luc +1.9, canada_crops_fine +1.5, canada_crops_coarse +1.4,
  us_trees +1.3, lucas_lc +1.0) and is within 0.5 points on the other three. Per-draw differences
  are noisy (paired sd over draws 1-6 points), but the means over 1,500 draws are stable (seed sd
  ≤ 0.003). Google's least-squares probe collapses when the label count is near 64: 0.437 against
  kNN's 0.707 on lcmap_lc with 60 labels, and R² −0.59 on aster_ged with 100 labels.
- **1 label per class:** the tuned probe is within 0.4 points of the best of Google's probes on
  every classification evaluation. With two classes the three probes make identical predictions.
- **Regression:** tuned ridge beats Google's probes at 1 and 10 labels per bin on aster_ged (0.518
  against 0.413; 0.762 against 0.674).

## Reproduction gaps over 2 points

No improvement over Google's *reported* number is claimed for these nine. The tuned-against-ours
column is still a like-for-like comparison on the released embeddings.

| Evaluation | Gap (ours − Google) | What is known |
|---|---|---|
| openet_ensemble | R² −0.71 to −0.96 | Labels are evapotranspiration for one month. The paper summarised embeddings over that month; the released product has one embedding per calendar year, which carries no month. Not reproducible with the released embeddings. |
| canada_crops_coarse, canada_crops_fine | +10 to +21 points | Labels are single dates (paper: embedding summarised at that instant). We use the whole-year embedding, which sees the full growing season. Likely cause, not tested: testing it needs embeddings for arbitrary periods, which are not released. |
| lucas_lc | linear +2.6, kNN ≤ +1.7 | Also single-date labels against annual embeddings. Same caveat. |
| aster_ged | kNN +11 to +13, linear +47 | Not explained. Labels and valid period are annual (2017) in both. Our MAE is 0.023-0.027 against roughly 0.03-0.045 read by eye from the paper's Figure S18. Google's linear bar is far below its own kNN bars; fitting least squares without an intercept drops our R² from 0.80 to −0.26 (`results/repro_checks.csv`), so the paper's "pure-linear" probe may have had no intercept, but that does not explain the kNN gap. |
| ethiopia_crops | kNN1 −12.1, kNN3 −8.9, linear +1.5 | The released file has 574 train / 1,956 test rows; the paper and the dataset's own README describe 873 / 1,657. So the released split is not the one behind the paper's figure. Labels are also single dates. Scores are noisy (sd over draws 0.03-0.05). |
| lcmap_luc | kNN1 −4.8, kNN3 −2.0, linear −0.6 | Smallest test set (691 points; our bootstrap sd 0.02, Google's stated sd 0.017). Partly noise; the rest not explained. |
| lcmap_lu | kNN −2.1 to −2.3, linear −1.1 | Not explained. Just over the threshold, with a bootstrap sd of 0.004-0.005. |
| africa_crop_mask | linear +2.4, kNN within 0.9 | Just over the threshold; bootstrap sd 0.009-0.014. |

Three differences apply to every evaluation and could not be removed:

1. **Model version.** The paper evaluated AlphaEarth v2.0; the released embeddings come from v2.1,
   which the paper says fixed several bugs (S22.3).
2. **Summary period.** The paper summarised each row over its own valid period. We map each row to
   the calendar year containing the midpoint of its valid period. That is exact for the annual
   evaluations and an approximation for single-date, monthly and off-calendar 12-month labels.
3. **Quantisation.** The release is 8-bit; the paper used floats and reports the effect as small.

Two protocol details the paper leaves open were checked (`results/repro_checks.csv`): fitting the
linear probe with or without an intercept moves classification scores by at most 0.6 points; and
breaking kNN (k=3) ties by lowest class index instead of nearest neighbour changes scores by −1.2
to +0.1 points. Neither accounts for a gap above, apart from ASTER's linear probe.

## Lead: are the reproduction gaps caused by our own choices?

Follow-up run on 2026-12-16/17 (`aef_eval/lead_checks.py`; lead note in `leads/`). It rules out our
year mapping as the cause for the seven gaps where a year shift could be run, explains three of the nine gaps and leaves one unexplained.

### Where each evaluation stands

| Status | Evaluations | Basis |
|---|---|---|
| **Reproduces within 2 points** (6) | descals, glance, lcmap_lc, lcmap_lcc, lucas_lu, us_trees | `results/table_max.csv` |
| **Gap explained by a stated cause, with a test** (3) | openet_ensemble; canada_crops_coarse, canada_crops_fine | OpenET: labels are monthly and the annual embedding carries no month; adding the label month restores R² to 0.51-0.72 (below). Canada: the paper's embeddings were built from the 12 months *ending* on the survey date, so they saw little of the surveyed season; ours see the whole calendar year. Replacing our embedding with the previous year's brings the scores to within 0.8-3.9 points of the paper's (from +11 to +23 on the same rows). That is a stand-in for the paper's input period, not the same thing. |
| **Gap consistent with documented differences, not testable from the release** (5) | lucas_lc, lcmap_lu, lcmap_luc, africa_crop_mask, ethiopia_crops | lucas_lc (+2.6 linear): single-date label against a calendar-year embedding. lcmap_lu (−2.3), lcmap_luc (−4.8 kNN1, 691 test points, about 2 combined sd) and africa_crop_mask (+2.4 linear): annual labels in both, so only the model version (v2.0 in the paper, v2.1 released) differs. ethiopia_crops (−12 kNN1): the released split (574 / 1,956) is not the paper's (873 / 1,657). None moves toward the paper when the year is shifted. |
| **Gap unexplained** (1) | aster_ged | kNN R² is 11-13 points above the paper and MAE lower (table below). Same year, same annual period; shifting the year changes R² by under 0.01. The model version is the only documented difference left, and nothing here tests it. |

### 1. Year choice

Google's three probes at the max trial, with each row's embedding taken from the calendar year
before or after the one used in the main run; base and shifted scores use the same rows and
training draws (seed 0; lucas_lc on all 12,000 train rows and a fixed 20,000-row test subset).
185,797 extra point-years were pulled. Source: `results/lead_year_sensitivity.csv`.

| Evaluation | Change in score, previous year (kNN1 / kNN3 / linear) | Change in score, next year | Gap to the paper: our year → previous year (linear) |
|---|---|---|---|
| canada_crops_coarse | −0.199 / −0.201 / −0.175 | −0.154 / −0.155 / −0.142 | +0.183 → +0.008 |
| canada_crops_fine | −0.161 / −0.158 / −0.131 | −0.144 / −0.142 / −0.130 | +0.113 → −0.018 |
| lucas_lc | −0.088 / −0.090 / −0.057 | −0.075 / −0.088 / −0.061 | +0.023 → −0.034 |
| ethiopia_crops | −0.028 / −0.005 / −0.036 | −0.028 / −0.005 / −0.051 | +0.013 → −0.023 |
| aster_ged | 2016 is not in the product | −0.007 / +0.001 / −0.002 | n/a |
| lcmap_lu | +0.004 / +0.006 / −0.001 | −0.009 / −0.003 / −0.009 | −0.015 → −0.016 |
| lcmap_luc | −0.054 / −0.067 / −0.050 | +0.013 / +0.024 / −0.007 | −0.037 → −0.088 |

The year we mapped to is the right one wherever the year matters: crop and single-date land-cover
scores fall by 6 to 20 points with either neighbouring year, and nothing improves by more than 2.4
points (lcmap_luc kNN3, next year, on 691 test points). Rows labelled 2017 have no previous year
in the product, so the previous-year column uses 76-80% of the rows for Canada and LCMAP. No label
period in these seven evaluations straddles two calendar years (single dates or Jan-to-Jan years),
so there was no "both years" case to run.

### 2. OpenET with the label month (what the annual product can recover; not a reproduction)

Max trial (3,000 training labels), test split of 32,683. Source: `results/lead_openet_month.csv`.

| Probe | Features | R² | MAE (mm) |
|---|---|---|---|
| Google linear (paper, Figures S17/S18) | month-specific embedding | 0.576 | 22.2 |
| Least squares | annual embedding | −0.135 | 37.4 |
| Least squares | month one-hot only (no embedding) | 0.042 | 32.9 |
| Least squares | annual embedding + month one-hot | 0.514 | 24.5 |
| Ridge, CV-tuned | annual embedding + month one-hot | 0.516 | 24.4 |
| kNN k=3 | annual embedding, neighbours from the same month | 0.604 | 20.1 |
| Ridge, CV-tuned | annual embedding × seasonal harmonics + month one-hot | 0.716 | 16.8 |

### 3. ASTER emissivity

Google's values are measured from Figures S17 and S18 with the figure reader
(`google_reported_mae.csv`). Source: `results/lead_aster.csv`.

| Probe | R² ours / Google | MAE ours / Google |
|---|---|---|
| kNN k=1 | 0.762 / 0.632 | 0.027 / 0.035 |
| kNN k=3 | 0.826 / 0.720 | 0.024 / 0.030 |
| Least squares, with intercept | 0.804 / 0.335 | 0.026 / 0.045 |
| Least squares, no intercept | −0.261 / 0.335 | 0.064 / 0.045 |

Neither linear variant matches Google's bar, so the intercept does not explain the linear gap, and
the kNN gap stays unexplained.

### 4. Housekeeping

- `run_all.sh` was run end to end as one command into `results_rerun/` (cached embeddings, 2
  workers). Every number in `table_max.csv`, `table_lowshot.csv`, `repro_checks.csv` and
  `one_label_c_sensitivity.csv` matches the committed files to within 1e-6.
- W&B group `wp2` holds 45 runs with 45 distinct names (15 evaluations × 3 seeds); nothing is
  logged twice.

## Protocol

**Datasets.** All 15 evaluations were obtained; none is substituted. They come in one archive:
DeepMind, *Supplemental Evaluation Datasets* v1.0.0,
<https://doi.org/10.5281/zenodo.16585402> (`evaluation.zip`, md5 `dabf937b8b404ce399afc19fb041dcc4`),
downloaded 2026-12-16 to `data/zenodo_16585402/` (git-ignored). Each is a CSV of points with a
label, a valid period and a fixed train/test split, plus a JSON of the trials Google ran.

| Evaluation(s) | Underlying source | License |
|---|---|---|
| lcmap_lc, lcmap_lu, lcmap_lcc, lcmap_luc | USGS LCMAP CONUS Reference Data 1984-2021, <https://doi.org/10.5066/P933Z1TK> | Public domain (USGS) |
| lucas_lc, lucas_lu | JRC LUCAS Harmonized (Theoretical Location, 2006-2018) V1, Earth Engine `JRC/LUCAS_HARMO/THLOC/V1` | CC-BY 4.0 |
| glance | GLanCE Global Land Cover Training Dataset, <https://source.coop/repositories/boston-university/bu-glance> | CC-BY 4.0 |
| africa_crop_mask | Kerner et al., cropland reference data, <https://zenodo.org/records/10694610> | CC-BY 4.0 |
| canada_crops_coarse, canada_crops_fine | AAFC Annual Crop Inventory Ground Truth, <https://open.canada.ca/data/en/dataset/503a3113-e435-49f4-850c-d70056788632> | Open Government Licence Canada |
| ethiopia_crops | EthCT2020, <https://data.mendeley.com/datasets/mfpvmk8cnm/1> | CC-BY 4.0 |
| us_trees | iNaturalist research-grade observations via GBIF, <https://www.gbif.org/dataset/50c9509d-22c7-4a22-a47d-8c48425ef4a7> | CC-BY-NC 4.0 |
| descals | Descals, global oil palm validation points, <https://zenodo.org/records/11034131> | CC-BY 4.0 |
| openet_ensemble | OpenET Ensemble Monthly ET v2.0, Earth Engine `OpenET/ENSEMBLE/CONUS/GRIDMET/MONTHLY/v2_0` | CC-BY 4.0 |
| aster_ged | ASTER GED AG100 v003, Earth Engine `NASA/ASTER_GED/AG100_003` | No restrictions on reuse |

The Zenodo record itself is CC-BY 4.0 (its software Apache 2.0). Licenses are as stated in the
archive's README files.

**Embeddings.** `GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL` sampled on Earth Engine at 446,903 unique
(point, year) pairs, on each UTM zone's native 10 m grid (checked equal to a native-projection read
at five points). Seven point-years are masked in the product, which drops 4 rows from each LCMAP
classification set and 3 from us_trees. Change detection uses the before-year and after-year
embeddings concatenated, as in the paper.

**Google's probes (the reproduction).** From paper section S18.1 and the released trial JSONs:
kNN with k=1 and k=3 under L2 distance, and an unregularised least-squares linear probe
(one-vs-rest on ±1 targets for classification). Each trial draws n labels per class (per value bin
for regression) from the train split and scores on the whole test split: 1000 draws at n=1, 500 at
n=10, and the max trial (one draw where the train split is balanced; 273, 310 and 281 draws for
canada_crops_coarse, ethiopia_crops and canada_crops_fine). Metrics are balanced accuracy and R².

**Tuned probe.** Multinomial logistic regression (ridge regression for the two regression tasks).
Chosen by stratified 5-fold cross-validation on the drawn training labels only, scored by balanced
accuracy: feature scaling (raw or standardised on the training rows), L2 strength (six values of C
per scaling; seven ridge penalties) and class weight (none or balanced). Feature scaling was added
to the sweep the spec names (L2 strength and class weights) after the first evaluation ran. Test
labels are used only to score.
- *One label per class:* cross-validation is impossible, because holding out a class's only label
  removes the class. The probe then uses one fixed setting (raw features, C=100, no class
  weights), chosen before any result was seen. Scores move by at most 1.6 points across the whole
  C grid (`results/one_label_c_sensitivity.csv`, a check, not a selection).
- *Ten labels per class:* 5 folds of 2 labels per class.
- *Class weights:* every trial in Google's protocol draws a class-balanced training set, so the
  class-weight sweep changes nothing there. It matters only in the whole-train-split variant above.

**Seeds and spread.** Seeds 0, 1, 2 set the training draws and the CV folds; all models in a draw
see the same labels. Where the max trial is a single draw of the whole train split, Google's
probes are deterministic and the seed only changes the tuned probe's CV folds, so the spread given
is a bootstrap of the test split (100 resamples, as in the paper).

## Google's reported numbers

The paper has no results table. Per-probe AlphaEarth scores exist only as bar charts for the max
trial: Figure S16 (classification), S17 (R²) and S19 (change). `aef_eval/read_figures.py` measures
the bar heights from the figure PNGs (`google_reported_figures.csv`). The numbers the paper does
print agree with the measured bars to within 0.006: four change-detection scores and two R² values
in the text of sections 6 and 7, and the best-probe score on each bar of Figure 1A
(`google_reported_printed.csv`, with the source of each). Reading error is about ±0.005. The paper
reports no per-evaluation AlphaEarth numbers at 1 or 10 labels per class.

## Files

- `aef_eval/datasets.py` dataset registry and loaders; `sample_embeddings.py` Earth Engine sampler
  (3 workers, cached per batch); `probes.py` the probes; `run_eval.py` trials; `make_tables.py`
  tables; `read_figures.py` figure reader; `repro_checks.py`, `sensitivity.py` the two checks.
- `results/summary.csv` shared team format, one row per evaluation, model, label count and seed
  (`region` holds the evaluation name, `n_labels` the number of training labels).
  `results/trials.csv` has the same rows with all diagnostics, including the chosen settings.
- `results/table_max.*`, `results/table_lowshot.*`, `results/by_model.csv` the tables above.
- `OLMOEARTH_CHECK.md`, `aef_eval/olmoearth_check.py`, `results/olmoearth_check/`: why OlmoEarth
  v1.3's Ethiopia and Africa crop mask scores differ from ours (they pool train and test).
- `leads/` lead notes. `tests/test_wp2.py` synthetic-data tests.

## Reproduce

```bash
cd wp/2_google_logreg
PY=/a/anaconda3/envs/gee/python.exe bash run_all.sh
# which runs, in order:
#   python -m aef_eval.read_figures --figdir data/paper_figures --out google_reported_figures.csv
#   python -m aef_eval.sample_embeddings --workers 3          (about 2 hours on a shared quota)
#   python -m aef_eval.run_eval --seeds 0 1 2 --jobs 3 --commit <hash> --wandb
#   python -m aef_eval.make_tables
#   python -m aef_eval.sensitivity --repeats 200 --jobs 3
#   python -m aef_eval.repro_checks
# lead checks (after the above):
#   python -m aef_eval.lead_checks pull && python -m aef_eval.lead_checks years
#   python -m aef_eval.lead_checks openet && python -m aef_eval.lead_checks aster
PYTHONPATH=../../src python -m pytest tests -q
```

W&B: project `alphaearth-mangrove-paper`, group `wp2`, one run per evaluation and seed.
