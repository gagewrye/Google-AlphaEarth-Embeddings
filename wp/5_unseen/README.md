# WP5: more unseen regions

Does performance hold on coasts far from training? Run Dec 16, 2026 on branch `wp/5_unseen`
(cut from `change-sweep-results` at e46d9e5). The commit of each run is in `results/summary.csv`
(3ec00a4 to 3dc8924; the changes between them do not touch model or scoring code).

## Answer

Partly. Trained on all 11 regions, every model keeps its Baja north score on a semi-arid West
African estuary (Saloum), loses some mangrove on an arid Persian Gulf coast (Qeshm), and fails
on temperate mangrove in New Zealand. All numbers below are measured, mangrove IoU at argmax,
mean ± std over seeds 0, 1, 2 (`results/tables.md`, `results/summary.csv`).

| model | Baja north | Saloum | Qeshm | NZ Northland | in training regions (held-out blocks) |
|---|---|---|---|---|---|
| kNN (k = 5) | 0.844 ± 0.009 | 0.855 ± 0.021 | 0.717 ± 0.048 | 0.423 ± 0.006 | 0.905 ± 0.021 |
| logistic regression | 0.846 ± 0.015 | 0.915 ± 0.018 | 0.803 ± 0.054 | 0.567 ± 0.022 | 0.902 ± 0.021 |
| pixel MLP (sklearn 128-64) | 0.866 ± 0.021 | 0.899 ± 0.041 | 0.576 ± 0.165 | 0.526 ± 0.120 | 0.918 ± 0.019 |
| MLP 128-64 | 0.875 ± 0.005 | 0.953 ± 0.003 | 0.800 ± 0.021 | 0.601 ± 0.024 | 0.900 ± 0.023 |
| MLP 128-64 + BatchNorm + dropout 0.1 | 0.874 ± 0.008 | 0.951 ± 0.008 | 0.748 ± 0.042 | 0.510 ± 0.207 | 0.911 ± 0.024 |
| per-pixel FCN | 0.873 ± 0.005 | 0.934 ± 0.008 | 0.796 ± 0.010 | 0.475 ± 0.058 | 0.913 ± 0.023 |
| dilated FCN, 630 m | 0.866 ± 0.007 | 0.939 ± 0.014 | 0.562 ± 0.419 | 0.326 ± 0.153 | 0.922 ± 0.017 |
| SegFormer-B0 | 0.862 ± 0.007 | 0.957 ± 0.003 | 0.814 ± 0.029 | 0.454 ± 0.121 | 0.916 ± 0.021 |

The last column is the mean over the 11 training regions of the held-out 20% of blocks, from the
same runs. Balanced accuracy (mangrove vs rest) is in `results/tables.md`: 0.94-0.96 on Baja
north, 0.95-0.98 on Saloum, 0.78-0.93 on Qeshm, 0.67-0.87 on NZ Northland.

- **Saloum holds** (0.90-0.96 for every model but kNN), at or above the in-training score.
- **Qeshm loses recall, not precision.** The six models that are stable across seeds score
  0.72-0.81. Precision is 0.97-1.00 for every model except kNN and the sklearn MLP; recall is
  0.75-0.82 for those five. The dilated FCN (one seed at 0.08) and the sklearn MLP are unstable
  here.
- **NZ Northland fails for every model** (0.33-0.60), with seed spread up to 0.21.
- **Training diversity matters more than the model.** Without the one arid training region,
  Qeshm falls from 0.75-0.80 to 0.26-0.52 and Saloum from 0.92-0.95 to 0.73-0.89 (arid ablation,
  below).
- **No model is safest everywhere.** Logistic regression and the unregularized MLP 128-64 are the
  steadiest across the four regions. The regularized MLP, the README's recommendation for a new
  coast, has one seed at 0.28 on NZ Northland. Spatial context does not help on any unseen region.

## How the regions were chosen

Chosen from label statistics only, before any model was trained or scored.
`pick_regions.py` counts label area per class (GMW v3 2020 mangrove; other classes within 5 km)
for ten candidate boxes and the distance to the nearest training box (`results/candidates.csv`).

| region | box (W, S, E, N) | why | mangrove in box | nearest training box |
|---|---|---|---|---|
| `qeshm` | 55.2, 26.5, 56.2, 27.2 | Arid. Persian Gulf, Hara forest: single-species Avicennia marina on bare tidal flats, sabkha and rock, no forest or crops nearby. The one arid training region is on another ocean. | 11,242 ha | Sundarbans, 3,406 km |
| `nz_northland` | 173.2, -36.6, 174.6, -35.0 | Farthest of the ten candidates, and a mangrove type training lacks: temperate, low Avicennia at its southern limit, beside pasture, pine and native forest, salt marsh. Training spans 8.2° S to 25.8° N. | 26,056 ha | Papua, 5,044 km |
| `saloum` | -16.9, 13.3, -16.0, 14.2 | West Africa north of the Niger Delta. Semi-arid Sahel: hypersaline bare flats (tannes), dry cropland, savanna. | 107,231 ha | Niger Delta, 2,698 km |
| `baja_north` | -113.6, 25.5, -111.3, 27.0 | The README's unseen region, same box as `configs/baja_test.yaml`. | | Mexico Pacific, adjacent |

Each has enough of the other classes to score (pixels per class in the 300 extracted chips:
`results/chip_label_px.csv`). Thin classes: Qeshm has almost no forest, cropland or wetland
labels; NZ has little barren. Passed over: Red Sea Farasan (1,860 ha of mangrove in thin
strips), northwest Australia (arid, but Qeshm is farther from the arid training region in
species and setting), Fiji (no tidal-flat labels), Pacific Colombia, Guayas and Guinea-Bissau
(wet tropical settings close to Papua, Pará and the Niger Delta), west Madagascar (1,191 km from
Rufiji).

One caveat on NZ: the box crosses the UTM 59/60 boundary at 174° E, so chips east of it are
resampled (nearest neighbour) onto the zone 59 grid. Jamaica, in training, has the same property.

## Protocol

The README's Baja protocol (`train-seg --protocol pooled`, then scoring the saved checkpoint on
the unseen chips), with all 11 regions in training.

- **Train:** 80% of each training region's blocks (0.1°), minus 10% of those as validation.
  Shared extraction at `A:\Desktop\AlphaEarth\repo\data\chips` (300 chips per region).
- **Model selection:** best validation epoch, on training regions only. The unseen regions take
  no part in training, epoch selection, thresholds or hyperparameters. Scores are argmax.
- **Test:** all 300 chips of each unseen region (4.2-4.6 M valid pixels). The sklearn models
  (kNN, logreg, pixel MLP) train on 30,000 pixels per region from the same training chips and
  are scored on a uniform sample of 500,000 valid pixels per region (kNN: 100,000, because
  brute-force cosine search is slow).
- **Models and seeds:** WP4's eight models and names, seeds 0, 1, 2. WP5 trained its own.
- **Balanced accuracy:** (mangrove recall + non-mangrove recall) / 2, as in WP4.

### How the Baja north number differs from the README's

The README (2.3) trains **without** Mexico Pacific (10 regions) and reports 0.850 (per-pixel
FCN), 0.849 (regularized MLP) and 0.846 (logistic regression). The table above trains on all 11,
so Mexico Pacific, the neighbouring arid region, is in training. That is the only protocol
difference for the train-seg models; for logistic regression the README also used
`compare-pixel --test-chips` (85% of blocks, 100,000 test pixels).

I also ran the README's protocol as a control (`--train-set no_mexpac`), and **it does not
reproduce the README numbers on the shared extraction**:

| Baja north IoU, trained without Mexico Pacific | README | this package (3 seeds) | per seed |
|---|---|---|---|
| per-pixel FCN | 0.850 | 0.708 ± 0.110 | 0.750, 0.791, 0.583 |
| MLP 128-64 + BatchNorm + dropout 0.1 | 0.849 | 0.766 ± 0.088 | 0.812, 0.821, 0.664 |
| logistic regression, pooled split | 0.846 | 0.791 ± 0.012 | 0.777, 0.793, 0.802 |
| logistic regression, README's exact command | 0.846 (0.852, 0.820, 0.865) | 0.822 | 0.851, 0.796, 0.820 |

The gaps exceed 0.03 IoU. Decision (coordinator, for Gage, Dec 16): the paper reports the
numbers measured on the shared Dec 16 extraction, with all three seeds and their spread. The
README's Baja north figures came from an earlier chip draw that can no longer be regenerated: a
fresh pull does not return the original chip footprints for Everglades, Jamaica, Mekong and
Sundarbans (found independently by WP6), so the training set behind the README differs from
today's. Here, the README's seed 0 run had 2,075 training chips and this one 2,167, while the
Baja north test chips are unchanged (694,277 mangrove of 4,542,790 valid pixels, identical to
`results/generalization/baja_north.csv`). WP0 owns finding the cause.

**The unseen-region score depends on the training chip draw and the seed by more than the
README implies.** Without Mexico Pacific, the per-pixel FCN ranges from 0.583 to 0.791 across
three seeds on the same test chips, against a single README figure of 0.850.

### Arid ablation: one arid training region carries the transfer to dry coasts

The same control, read the other way. Mangrove IoU, mean ± std over 3 seeds, with and without
Mexico Pacific (the only arid region) in training:

| model | train set | Baja north | Qeshm | Saloum | NZ Northland |
|---|---|---|---|---|---|
| logistic regression | all 11 | 0.846 ± 0.015 | 0.803 ± 0.054 | 0.915 ± 0.018 | 0.567 ± 0.022 |
| | no Mexico Pacific | 0.791 ± 0.012 | 0.258 ± 0.146 | 0.726 ± 0.129 | 0.334 ± 0.079 |
| MLP 128-64 + BN + dropout | all 11 | 0.874 ± 0.008 | 0.748 ± 0.042 | 0.951 ± 0.008 | 0.510 ± 0.207 |
| | no Mexico Pacific | 0.766 ± 0.088 | 0.508 ± 0.439 | 0.886 ± 0.070 | 0.290 ± 0.210 |
| per-pixel FCN | all 11 | 0.873 ± 0.005 | 0.796 ± 0.010 | 0.934 ± 0.008 | 0.475 ± 0.058 |
| | no Mexico Pacific | 0.708 ± 0.110 | 0.517 ± 0.442 | 0.802 ± 0.137 | 0.376 ± 0.105 |

Removing one region of eleven drops Qeshm, 14,100 km from Mexico Pacific on another ocean, from 0.75-0.80 to
0.26-0.52, and makes every unseen score unstable across seeds. Scores inside the ten remaining
training regions stay at 0.91-0.93 on held-out blocks. Training diversity, not model
choice, decides transfer to a new coast.

## Where the errors fall

From the confusion matrices of every run (`results/errors.csv`, per model in
`results/tables.md`; shares below are the mean over models and seeds).

- **NZ Northland: the embeddings as trained miss temperate mangrove.** Recall is 0.36-0.76
  (kNN 0.92, at 0.44 precision). Missed mangrove is predicted other land (28%, shrub and grass),
  herbaceous wetland (26%), coastal forest (19%), tidal flat (14%) and salt marsh (7%). False
  mangrove is 86% coastal forest: 11% of all forest pixels within 5 km are called mangrove.
- **Qeshm: sparse mangrove on bare ground is called barren.** 67% of missed mangrove is predicted
  barren, 15% seasonal water, 12% tidal flat. The little false mangrove is tidal flat (60%).
- **Saloum: errors sit at the water's edge.** Seasonal water is 47% of missed mangrove and 49%
  of false mangrove; herbaceous wetland is 42% of false mangrove (15% of its pixels). The tannes
  (barren) and dry cropland are almost never called mangrove (under 2% and 0.1% of their
  pixels), though 15% of missed mangrove is predicted cropland.
- **Baja north:** missed mangrove goes to tidal flat (47%) and barren (20%); 47% of the few
  coastal-forest pixels are called mangrove.

### Lead followed: is NZ a missing signal or a transfer failure?

Note: `leads/2026-12-16-nz-temperate-mangrove.md` (closed). Logistic regression trained and
tested **inside** each unseen region with 5-fold block cross-validation
(`within_region.py`, `results/within_region.csv`; a diagnostic, not an unseen-region score):

| region | within-region IoU | all-11 transfer IoU (logreg) |
|---|---|---|
| nz_northland | 0.839 | 0.567 |
| qeshm | 0.918 | 0.803 |
| saloum | 0.961 | 0.915 |
| baja_north | 0.881 | 0.846 |

The embeddings separate New Zealand's mangrove from its neighbours once the model has seen it,
so the failure is one of transfer: the training set has no temperate, low Avicennia. The same
holds more mildly for Qeshm. Not tested: whether one temperate training region closes the gap,
and how much of the NZ error is GMW v3 label noise.

### Lead followed: how many local labels repair transfer?

Note: `leads/2026-12-16-local-labels.md` (closed). `fewshot.py` adds k local labelled pixels,
drawn from 3 whole 0.1° blocks of the unseen region, to the 11-region pool, or uses them alone,
and tests on every other block of that region. Mean of 9 repeats (seeds 0-2 × 3 block draws);
spreads are in `results/fewshot_tables.md`, per-seed rows in `results/fewshot_summary.csv`.
The labels are the same global products as in training, so this is agreement with the label
source, not accuracy against ground truth.

Two weightings of local against pooled pixels: **weight 1** (a local pixel counts like any of
the 330,000 pooled pixels) and **region-equal** (the k local pixels together count as one
training region, 30,000 / k each).

Logistic regression, mangrove IoU:

| region | use of local labels | k = 0 | 10 | 30 | 100 | 300 | 1,000 | 3,000 | within-region |
|---|---|---|---|---|---|---|---|---|---|
| NZ Northland | pool, region-equal | 0.527 | 0.613 | 0.667 | 0.768 | 0.796 | 0.797 | 0.799 | 0.840 |
| | pool, weight 1 | | 0.529 | 0.528 | 0.532 | 0.545 | 0.714 | 0.723 | |
| | local alone | | 0.137 | 0.286 | 0.693 | 0.793 | 0.816 | 0.819 | |
| Qeshm | pool, region-equal | 0.815 | 0.800 | 0.869 | 0.881 | 0.904 | 0.909 | 0.910 | 0.918 |
| | pool, weight 1 | | 0.815 | 0.815 | 0.816 | 0.843 | 0.884 | 0.898 | |
| | local alone | | 0.544 | 0.682 | 0.827 | 0.867 | 0.877 | 0.882 | |
| Saloum | pool, region-equal | 0.909 | 0.930 | 0.949 | 0.951 | 0.950 | 0.952 | 0.952 | 0.961 |
| | pool, weight 1 | | 0.908 | 0.909 | 0.910 | 0.923 | 0.937 | 0.940 | |
| | local alone | | 0.512 | 0.701 | 0.832 | 0.907 | 0.931 | 0.946 | |
| Baja north | pool, region-equal | 0.835 | 0.845 | 0.860 | 0.861 | 0.869 | 0.868 | 0.868 | 0.881 |
| | pool, weight 1 | | 0.835 | 0.839 | 0.840 | 0.842 | 0.851 | 0.854 | |
| | local alone | | 0.152 | 0.443 | 0.620 | 0.732 | 0.816 | 0.844 | |

Per-pixel MLP 128-64 (a pixel-sampled re-implementation, not the chip-trained model of the main
table; its zero-shot score on NZ Northland is lower, 0.300 against 0.601):

| region | use of local labels | k = 0 | 10 | 30 | 100 | 300 | 1,000 | 3,000 | within-region |
|---|---|---|---|---|---|---|---|---|---|
| NZ Northland | pool, region-equal | 0.300 | 0.659 | 0.753 | 0.763 | 0.783 | 0.801 | 0.804 | 0.843 |
| | pool, weight 1 | | 0.412 | 0.501 | 0.626 | 0.679 | 0.743 | 0.782 | |
| | local alone | | 0.513 | 0.649 | 0.739 | 0.754 | 0.768 | 0.798 | |
| Qeshm | pool, region-equal | 0.762 | 0.787 | 0.851 | 0.855 | 0.883 | 0.898 | 0.907 | 0.925 |
| | pool, weight 1 | | 0.790 | 0.813 | 0.853 | 0.874 | 0.889 | 0.902 | |
| | local alone | | 0.745 | 0.815 | 0.772 | 0.857 | 0.882 | 0.901 | |
| Saloum | pool, region-equal | 0.938 | 0.941 | 0.953 | 0.955 | 0.955 | 0.959 | 0.960 | 0.966 |
| | pool, weight 1 | | 0.932 | 0.936 | 0.936 | 0.948 | 0.954 | 0.956 | |
| | local alone | | 0.873 | 0.910 | 0.941 | 0.942 | 0.954 | 0.958 | |
| Baja north | pool, region-equal | 0.863 | 0.856 | 0.863 | 0.864 | 0.865 | 0.873 | 0.874 | 0.888 |
| | pool, weight 1 | | 0.868 | 0.864 | 0.868 | 0.871 | 0.873 | 0.875 | |
| | local alone | | 0.390 | 0.689 | 0.777 | 0.764 | 0.791 | 0.811 | |

- **A few hundred local pixels repair most of the transfer failure.** With region-equal
  weighting, 300 local pixels (about 40 of them mangrove in NZ Northland) lift logistic
  regression from 0.53 to 0.80 on NZ Northland and from 0.82 to 0.90 on Qeshm. More than 300
  adds little. A gap of 0.01-0.04 to the within-region score remains at 3,000.
- **The weighting decides whether small label sets help.** At weight 1, 300 pixels are 0.1% of
  the pool and logistic regression barely moves (NZ Northland 0.545); it takes 1,000 or more.
  The MLP responds to weight-1 labels sooner, but on NZ Northland region-equal is still better
  at every k.
- **Ten to thirty pixels are a gamble.** Region-equal weighting at k = 10 or 30 has a std of
  0.21 on NZ Northland and 0.09-0.12 on Qeshm across draws, and at k = 10 on Qeshm the mean is
  below zero-shot. From k = 100 the spread is 0.05 or less for logistic regression.
- **Local labels alone need 300 to 1,000 pixels** to match pool plus local labels, and are
  erratic below 100 (std 0.2-0.3). In NZ Northland from 1,000 pixels they are slightly ahead of
  the pooled logistic regression (0.816 against 0.797); elsewhere the pool still helps at 3,000.
- **Where transfer already works, local labels add little:** Saloum gains 0.04 and Baja north
  0.03 at most.

Not done: local pixels are drawn uniformly within the blocks, so mangrove is not oversampled; a
labeller who targets mangrove edges might do better or worse. The within-region end uses 30,000
pixels from 80% of the region's blocks.

## Reproduce

From the repository root, with `PYTHONPATH=src` and the `gee` interpreter:

```bash
python wp/5_unseen/pick_regions.py                       # results/candidates.csv (Earth Engine)
python -m mangrove_embed.cli --config wp/5_unseen/configs/unseen.yaml chips   # 4 x 300 chips
python wp/5_unseen/chip_stats.py                         # results/chip_label_px.csv
python wp/5_unseen/unseen.py run --models logreg pixel_mlp --seeds 0 1 2 --wandb
python wp/5_unseen/unseen.py run --models knn --seeds 0 1 2 --n-test 100000 --wandb
python wp/5_unseen/unseen.py run --models mlp_h128-64_bn_do0.1 mlp_h128-64 fcn_rf1 fcn_rf63 segformer --seeds 0 1 2 --wandb
python wp/5_unseen/unseen.py run --train-set no_mexpac --models logreg mlp_h128-64_bn_do0.1 fcn_rf1 --seeds 0 1 2 --wandb
python wp/5_unseen/within_region.py                      # results/within_region.csv
python wp/5_unseen/unseen.py summarize                   # summary.csv, errors.csv, tables.md
python wp/5_unseen/fewshot.py run                         # lead: results/fewshot/<region>_s<seed>.csv
python wp/5_unseen/fewshot.py within                      # results/fewshot/within.csv
python wp/5_unseen/fewshot.py summarize                   # fewshot_summary.csv, fewshot_curve.csv, fewshot_tables.md
python wp/5_unseen/fewshot_wandb.py                       # one W&B run per model with the curve
# README's exact logistic-regression command, seeds 0 1 2 -> results/readme_protocol/
python -m mangrove_embed.cli compare-pixel --chips A:/Desktop/AlphaEarth/repo/data/chips \
    --test-chips wp/5_unseen/data/chips --out wp/5_unseen/results/readme_protocol --models logreg \
    --seed 0 --regions everglades jamaica mahakam matang mekong niger_delta papua para rufiji sundarbans
python -m pytest wp/5_unseen/tests
```

`run` is resumable and waits for free GPU memory. `WP5_THREADS` caps CPU threads (default 2).

- **Compute:** 8.46 GPU hours in total on the shared RTX 5090 (`results/timing.csv`), 20-30
  minutes per train-seg run; under the 12 hour limit.
- **W&B:** project `alphaearth-mangrove-paper`, group `wp5`, one run per model, seed and train
  set, each with a one-line description.
- **Files:** `results/runs/<train_set>/<run>/unseen.json` holds the 11 × 11 confusion matrix per
  test region; checkpoints and chips are not committed.

## Limits

- Labels are the same global products as in training, so a low score mixes model error with
  label error. No independent truth was used here.
- One box per setting. "Arid" and "temperate" each rest on a single region.
- kNN is scored on a 100,000 pixel sample, the other sklearn models on 500,000, the train-seg
  models on every pixel.
- The no-Mexico-Pacific train-seg runs ran on the GPU at the same time as the seed 1 runs (a
  queue I had stopped kept going); this affects wall time in `timing.csv`, not scores.
