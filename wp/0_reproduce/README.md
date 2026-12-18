# WP0 Reproduction

**Question:** do the README numbers reproduce from one commit?

**Answer:** no, not from a clean checkout. The README agrees with the CSVs committed under
`results/` (164 of 164 checked numbers), and the code and the embeddings are stable: where the
input chips are the same as in October, results come back identical. But the chips for four of
the eleven regions (everglades, jamaica, mekong, sundarbans, the four LORO hold-out regions)
cannot be regenerated, and every table in the README trains or tests on them. On the Dec 16,
2026 data pull, 77 of the 168 rerun numbers are within 0.01 of the README, 46 are off by 0.01-0.03
and 45 by more than 0.03.

- Command: `bash wp/0_reproduce/reproduce_all.sh` (stages listed at the top of the script)
- Commit: e46d9e5 (`change-sweep-results`)
- Data pull: Dec 16, 2026 (shared default extraction, plus Baja north and temporal chips pulled
  into this folder the same day). Runs: Dec 16-17, 2026.
- Every number: `results/comparison.csv` (README value, value recomputed from the committed
  CSVs, regenerated value, gaps); `results/comparison.md` is the same table sorted by status.
  Team summary: `results/summary.csv`.

## Why it does not reproduce: the chip footprints

Lead note: `leads/2026-12-16-chip-footprints.md` (first reported by WP6).

The first chip sampler (commit a02f73a) came up short in the four original regions (Jamaica got
5 chips, Mekong 27). Fifteen minutes later commit 4c05785 changed the sampler and added a
top-up that keeps existing chips and draws the rest with a different seed. The four original
regions are a mix of both; the other seven regions and Baja north were pulled once with the
second sampler. A clean pull uses only the second sampler, so it returns different footprints
for those four regions. The chip index files were never committed.

Evidence that this, and not the code, labels or embeddings, is the cause:

| check | result |
|---|---|
| Baja north chips, pulled fresh | 694,277 mangrove px and 4,542,790 valid px, identical to the committed CSV |
| shipped model (`models/change_logreg_k2.pt`) run on today's temporal chips, mangrove area 2017-18 | identical to the committed report to 0.0 ha in mahakam, matang, mexico_pacific, niger_delta, papua, para and rufiji; different by 200-1,100 ha in everglades, jamaica, mekong and sundarbans |
| seed-42 LORO training-chip counts (depend only on the chip index) | committed 824 / 784 / 789 / 790, today 788 / 772 / 768 / 759 |
| W&B export behind figure 2 (`scripts/export_rf_wandb.py`) | identical to the committed `rf_runs.csv` |

Because the pooled and change splits draw test blocks region by region from one random stream,
a different chip index in four regions also changes the test blocks of the other seven.

## Results by README section

Mean mangrove IoU unless noted; "README" is the value in `README.md` or `results/README.md`.

### Model choice, LORO over the 4 original regions (README 2.1)

| model | README | regenerated | Jamaica: README | Jamaica: regenerated |
|---|---|---|---|---|
| dilated FCN, 630 m (seeds 0-2) | 0.845 | 0.815 | 0.78 | 0.67 |
| per-pixel FCN (seeds 0-2) | 0.834 | 0.816 | 0.79 | 0.61 |
| SegFormer-B0 (seed 42) | 0.832 | 0.792 | 0.73 | 0.48 |
| logistic regression (seed 0) | 0.825 | 0.787 | 0.575 | 0.462 |
| pixel MLP 128-64, sklearn (seeds 0-2) | 0.824 | 0.742 | 0.77 | 0.56 |
| kNN, k = 5 (seed 0) | 0.758 | 0.747 | 0.43 | 0.38 |

- The drop is almost all Jamaica: every model loses 0.05-0.29 there, and under 0.05 in most
  other folds.
- The pixel MLP no longer ties the others. Seed 2 falls to 0.656 (Sundarbans 0.47, Jamaica
  0.48); its seed sd is 0.075 against the README's 0.043.
- The ordering "FCNs and logreg on top, kNN last" holds. "All within 0.02" does not.

### Pooled, 10 regions without mexico_pacific (README 2.1, results README 4)

| model | README | regenerated | Jamaica | Rufiji: README | Rufiji: regenerated |
|---|---|---|---|---|---|
| per-pixel FCN | 0.910 | 0.928 | 0.842 | 0.762 | 0.871 |
| MLP + BatchNorm + dropout | 0.898 | 0.924 | 0.837 | 0.732 | 0.880 |
| logistic regression | 0.898 | 0.912 | 0.815 | 0.756 | 0.862 |

Pooled scores are 0.01-0.03 higher than the README. Rufiji is no longer the weakest region by
a wide margin: its score depends on which blocks land in the test split.

### Unseen region, Baja north (README 2.3)

| model | README IoU | regenerated IoU | by seed | README AP | regenerated AP |
|---|---|---|---|---|---|
| per-pixel FCN | 0.850 | 0.832 | 0.841, 0.859, 0.797 | 0.968 | 0.964 |
| MLP + BatchNorm + dropout | 0.849 | 0.766 | 0.812, 0.821, 0.665 | 0.969 | 0.951 |
| logistic regression | 0.846 | 0.822 | 0.850, 0.798, 0.818 | 0.966 | 0.956 |
| MLP, no regularization (train-seg) | 0.747 | 0.791 | 0.793, 0.805, 0.776 | 0.946 | 0.955 |
| MLP, no regularization (sklearn) | 0.636 | 0.772 | 0.685, 0.775, 0.857 | | |

The Baja test chips are identical to October's, so this difference comes from the training
chips and seeds alone. **The README's claim that the regularized MLP is the safest choice on a
new coast does not hold here:** it scores below logistic regression and below the unregularized
MLP, and one seed drops to 0.665.

### Receptive field (README 2.2)

| | README | regenerated |
|---|---|---|
| 630 m minus 10 m, LORO mean, seeds 0 / 1 / 2 / 42 | +0.025 / -0.005 / +0.014 / -0.031 | -0.010 / -0.015 / +0.022 / -0.047 |
| Mekong held out, 10 m / 110 m / 310 m / 630 m / 1.27 km | 0.806 / 0.767 / 0.789 / 0.793 / 0.808 | 0.774 / 0.780 / 0.777 / 0.794 / 0.789 |
| MLP + mean-pooled context minus per-pixel, pooled | +0.001 to +0.006 | 0.000 to +0.004 |
| same, on Baja north | -0.017 to 0.000 | -0.042 to +0.038 |

The conclusion reproduces: no gain from spatial context (mean difference about -0.01, Mekong
curve flat within 0.02). The Baja context differences are seed noise (the per-pixel baseline
itself ranges 0.665-0.821 across seeds).

The committed sweep was trained on an Apple laptop (MPS, no mixed precision) and exists only in
W&B. The rerun here trained on the nine regions other than Mekong and mexico_pacific. That was
the wrong set: the recovered indexes show the original trained on jamaica, mahakam, matang,
mexico_pacific, niger_delta, papua, para, rufiji and sundarbans (no Everglades), from a second
chip set with its own jamaica, mekong and sundarbans chips. `rerun_original.sh` uses the right
set.

### Change forecasting (README 2.4, results README 6)

| | README | regenerated |
|---|---|---|
| logreg targets, change AP, forecaster, 2023 / 2024 / 2025 | 0.46 / 0.50 / 0.49 | 0.44 / 0.50 / 0.48 |
| same, persistence | 0.41 / 0.43 / 0.42 | 0.42 / 0.42 / 0.42 |
| durable change AP, forecaster, 2023 / 2024 | 0.38 / 0.42 | 0.36 / 0.43 |
| durable mangrove loss AP, forecaster, 2023 / 2024 | 0.31 / 0.42 | 0.24 / 0.44 |
| variants: base next_class change AP / durable AP | 0.482 / 0.399 | 0.474 / 0.391 |
| classifier targets (2025): best change / gain / loss AP | 0.495 / 0.370 / 0.518 | 0.485 / 0.261 / 0.525 |
| regularized-MLP targets: best change AP vs persistence | 0.494 vs 0.399 | 0.509 vs 0.400 |
| tidal flat to water, share of change | 21% | 23% |
| GMW labels: highest gain / loss AP | 0.05 | 0.08 |
| shipped model run: change AP / mangrove IoU | 0.49 / 0.95 | 0.496 / 0.937 |

The headline reproduces: the forecaster beats persistence by 0.02-0.08 change AP in every year,
the any-change APs are within 0.02, and the variants table reproduces (27 of 30 cells within
0.02; no variant helps next_class change AP). Mangrove-specific APs move by up to 0.11, as the
README's own seed spread (±0.09) predicts. One cell changes sign: dropping uncertain pixels now
raises next_class durable AP by 0.028 (README: -0.009).

### Change report (README 2.5)

| | README | rebuilt model | shipped model, today's chips |
|---|---|---|---|
| change caught at 10% flagged: forecast vs today's map | 75% vs 71% | 71% vs 65% | 71% vs 65% |
| mangrove loss caught at 10%: forecast vs today's map | 85% vs 86% | 81% vs 80% | 79% vs 79% |
| 2025 loss, forecast vs observed (ha) | 1,720 vs 2,111 | 2,125 vs 2,291 | 1,985 vs 2,358 |
| per-region forecast / observed | 0.2-3.1x | 0.12-4.1x | 0.11-3.1x |
| confirmed loss: Baja / Rufiji / Mahakam / Mekong | 0.10 / 5.4 / 4.2 / 4.0% | 0.11 / 6.2 / 4.3 / 5.0% | 0.10 / 5.4 / 4.2 / 5.0% |
| Baja: mapped, lost, gained (ha) | 10,733 / 11 / 14 | 10,726 / 11 / 15 | 10,733 / 11 / 14 |

Observed-change numbers for the seven unchanged regions reproduce exactly with the shipped
model. The forecast-skill numbers depend on the test blocks and are 4-7 points lower; the
conclusions (a small gain for any change, none for mangrove loss) hold.

### Storm check (README 2.5)

Not rerun (15 numbers, rows `storm.*` in `results/comparison.md`, status "not run"). The first
attempt failed on a relative config path (fixed in `reproduce_all.sh storm`); the second hung on
Dec 17 because the Earth Engine project had exceeded its noncommercial compute quota and was in
restricted mode. It wrote no rows. The README's storm numbers do match the committed
`results/change_report/storm_check.csv` and `storm_damage_by_confidence.csv`. Two things will
keep a rerun from matching exactly even with quota: the Jamaica, Everglades and Sundarbans
pixels are sampled from chips that have changed, and `storm_check.py` has a fixed
`TODAY = 2026-11-10` cut-off.

### Side probes (results README 5)

Calibration probe: logreg raw 0.797 (README 0.813); EM prior in Jamaica 0.51 to 0.71 (README
0.54 to 0.76). kNN k sweep, k = 5-200: 0.748-0.758 (README 0.755-0.763). Point diagnostics were
rerun (`results/point_diagnostics/`); the README quotes no numbers from them. The pixel-sample
fraction for the probes is not recorded; 0.04 from the script's usage line was used.

## The Jamaica logistic-regression gap (0.575 in the README, 0.828 in WP3)

Lead note: `leads/2026-12-16-jamaica-logreg.md`. Both numbers are right; they answer different
questions. Same model, sampler and argmax rule, on today's chips, Jamaica held out, seeds 0-2
(`results/lead_jamaica_logreg/`):

| training regions | IoU by seed | mean | precision | recall |
|---|---|---|---|---|
| 3 (everglades, mekong, sundarbans: the README protocol) | 0.462, 0.507, 0.533 | 0.501 | 0.47-0.55 | 0.96 |
| 10 (all others: WP3's protocol) | 0.817, 0.834, 0.833 | 0.828 | 0.87-0.90 | 0.92-0.93 |

With three training regions precision is about 0.5 (the committed calibration probe lists
coastal forest as 78% of the false positives); seven more regions fix that. Solver, regularization, standardization, class weights and
decision rule are the same in both. The October chips add a further 0.07 (README 0.575 against
0.50 here). So the README sentence that logistic regression falls behind in Jamaica is true only
for the 4-region protocol. With 10 training regions, logreg (0.828) is above WP3's MLP (0.766).

## README numbers tied to chips that cannot be regenerated

All of them except the Baja test set and the per-region observed-change numbers of the seven
unchanged regions: table 2.1 (LORO and pooled), figure 2 right, table 2.3 (training side), every
change number in 2.4, the forecast-skill numbers in 2.5, and `models/change_logreg_k2.pt`
itself. They can be regenerated only from the original `data/chips/<region>/index.csv` of
everglades, jamaica, mekong and sundarbans (4 files, about 300 rows each).

## Original chips (rerun pending)

Gage recovered the October chip indexes (branch `chip-indexes-original`, commit fb69a39) and is
copying the original chip rasters to this machine.

- **Seven single-pass regions** (mahakam, matang, mexico_pacific, niger_delta, papua, para,
  rufiji): the Dec 16 pull has the same 300 chips at the same grid corners in every one. Five
  index files are byte-identical to the originals; para and rufiji differ in bytes only.
- **Four LORO regions:** 0, 3, 0 and 0 of 300 footprints shared (everglades, jamaica, mekong,
  sundarbans). Jamaica and Mekong are the two-pass mixes; Everglades and Sundarbans were single
  pass with the first sampler.
- **Two original chip sets:** `data/chips2` (the four LORO regions) and `data/chips` (10 regions,
  no Everglades, with its own jamaica, mekong and sundarbans chips; used by the receptive-field
  sweep). Which jamaica / mekong / sundarbans chips the pooled and change runs used is not
  recorded; `rerun_original.sh` uses the `chips2` versions for them.
- **To rerun:** `bash wp/0_reproduce/rerun_original.sh <original_data>` (stages loro, pooled,
  unseen, rf, change, in that order). It checks every index against the recorded sha256 before
  running, writes to `orig/results/`, and `collect.py` then adds an "original chips" column to
  `results/comparison.csv` and `.md`.
- `chip_indexes_dec16/` holds the indexes of the Dec 16 pull, so the regenerated numbers here
  can be pulled again. `chips_from_index.py` pulls chips at the footprints of any index.

## Other things that do not come from the README commands

- **Settings not in the README:** the 4-region restriction (`--regions`), `--fcn-width 184` for
  the per-pixel FCN, seed 42 for SegFormer, the Mekong sweep dilations, and the flags the early
  change runs need to match their date (`--no-merge-tide --select mangrove_iou`). All are in
  `reproduce_all.sh`, recovered from the committed JSONs.
- **Stale path:** README figure 4 points to `results/change/change_model_k2_s0/`; the current
  code writes `change_model_k2_y2025_s0/`.
- **Scripts need the repo root as working directory** (`results/`, `data/`, `configs/` are
  relative), so they cannot write anywhere but the repo's own `results/` without a wrapper.
- **`change-report` cache** (`data/temporal/_report`) is keyed on the chip list, not on the
  model file: switching bundles silently reuses the old maps.
- **One temporal chip** (jamaica/chip_0210) failed with an Earth Engine memory error on the first
  pass and succeeded on retry.

## How the runs were made

- Working directory `wp/0_reproduce/`, so the repo's relative defaults write here. `data/chips`
  and `data/processed` are links to the shared extraction; `data/test` and `data/temporal` were
  pulled here.
- Machine limits applied through `capped.py`: 1 BLAS thread, 2 DataLoader workers (repo default
  4), below-normal priority. The worker count changes the augmentation random stream, so seeded
  train-seg runs are not bit-identical across worker counts. The size of that effect was not
  measured separately from the chip change.
- Not rerun: `pooled_fcn_rf1` and `pooled_fcn_rf1_no_mexpac` at seed 42, and `loro_mlp_s*` (no
  README number uses them); `scripts/loss_precision.py` (not cited).
- W&B: project `alphaearth-mangrove-paper`, group `wp0`, 172 runs logged after the fact by
  `wandb_log.py` (ledger in `results/wandb_runs.csv`).
- Longest single stage about 3.5 hours; no run came near the 12 GPU hour limit.
- Tests: `pytest wp/0_reproduce/tests` (synthetic data).

## Files

| file | contents |
|---|---|
| `reproduce_all.sh` | every command, by stage |
| `repro.py` | one function per README number; summary rows; receptive-field table |
| `collect.py` | writes `results/summary.csv`, `comparison.csv`, `comparison.md` |
| `rf_table.py` | `results/receptive_field/rf_runs.csv` from local runs (`rf_runs_wandb_export.csv` is the fresh W&B export) |
| `capped.py` | CPU caps for a shared machine |
| `wandb_log.py` | logs finished runs to W&B |
| `leads/` | lead notes |
