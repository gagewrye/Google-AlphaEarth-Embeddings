# WP1: Google-matched baselines

**Question:** how much do the AlphaEarth embeddings add over raw and other learned features for
mapping mangroves?

**Answer (measured, 2020, leave-one-region-out over all 11 regions, seeds 0-2):** a little with
plenty of labels, more with few, and nothing once a small CNN is allowed to read the raw
composite.

| | AlphaEarth | best alternative | gap |
|---|---|---|---|
| logistic regression, all labels (mangrove IoU) | 0.850 ± 0.002 | 0.835 ± 0.001 MOSAIKS; 0.825 ± 0.002 S2 + S1 composite | +0.015 / +0.025 |
| MLP, all labels | 0.868 ± 0.014 | 0.838 ± 0.008 MOSAIKS | +0.030 |
| kNN k=1, all labels | 0.802 ± 0.009 | 0.785 ± 0.001 MOSAIKS | +0.017 |
| regularised linear probe, 10 labels per class | 0.666 ± 0.013 | 0.575 ± 0.013 MOSAIKS | +0.091 |
| kNN k=1, 10 labels per class | 0.606 ± 0.007 | 0.554 ± 0.001 MOSAIKS | +0.052 |
| kNN k=1, 1 label per class | 0.358 ± 0.008 | 0.354 ± 0.001 S2 + S1 composite | +0.004 |
| dilated FCN, all labels, README's 4 held-out regions | 0.864 ± 0.015 | 0.875 ± 0.005 S2 + S1 composite | −0.011 |

Full tables (IoU and balanced accuracy, every feature set, probe and label count, per region):
[`results/table.md`](results/table.md). One row per model, seed, region and metric:
[`results/summary.csv`](results/summary.csv).

Commits that produced the numbers: `1f4896d` (point table), `8f4fbcf` (chip probes), `f10cc10`
(ridge probe, FCN); the `commit` column of `summary.csv` says which for each row. Run Dec 16-17, 2026.

## What was compared

Every feature set is read at the same pixels as the AlphaEarth row, which this package computes
itself.

| feature set | dim | source | status |
|---|---|---|---|
| AlphaEarth | 64 | shared extraction (`GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL`, 2020) | run |
| S2 composite | 12 | Sentinel-2 SR 2020 median, 10 bands + NDVI + MNDWI | run |
| S2 + S1 composite | 14 | the above + Sentinel-1 2020 mean VV, VH | run |
| CCDC | 54 | `projects/CCDC/v4`, segment covering mid-2020: 6 bands × 8 harmonic coefficients + 6 RMSE | run; 84% of Niger Delta pixels have no CCDC fit |
| MOSAIKS | 1024 | 512 random 3×3 filters on the S2 composite, ± ReLU, 9×9 mean pool | run, chips only |
| Clay v1.5 | 1024 | open weights, S2 composite 256×256 px, 80 m tokens bilinear to 10 m | run, chips only |
| Prithvi-EO-1.0-100M | 2304 | open weights, 3 HLS L30 frames 224×224 px at 30 m, 480 m tokens bilinear to 10 m | run, chips only |
| SatCLIP ViT16-L40 | 256 | open weights, location encoder on (lon, lat) | run |
| XY | 4 | sin/cos of latitude and longitude | run |
| XYZ | 5 | XY + Copernicus GLO-30 elevation | run |

Nothing in the plan was skipped. Two things were not run and are named here so they are not
assumed: Google's ViT-ImageNet control (not in the WP1 plan), and the FCN on MOSAIKS, Clay and
Prithvi features (1024-2304 channels on 80-480 m tokens; the FCN was run on AlphaEarth, S2 + S1 and
CCDC, the rasters with native 10-30 m detail).

**Same pixels.** Two keys, both taken from the shared extraction and never re-drawn:

- *Chips* (`loro_chips`): each chip's CRS and corner from `<shared>/chips/<region>/index.csv`;
  baseline rasters are requested with `computePixels` on that exact grid. The test pixels of a
  held-out region are the ones `mangrove compare-pixel` scores (same sampler, same seed: a test
  checks this draw for draw). 100,000 test pixels per region, 30,000 training pixels per training
  region.
- *Points* (`loro_points`): the rows of `<region>_labeled.parquet`. Re-sampling AlphaEarth at their
  coordinates returns the stored embedding exactly (max abs difference 0.0 over all 64 bands), so
  S2, S1, DEM and CCDC sampled the same way are the same pixels. Patch models need a patch per
  point and were not pulled for points.

**Probes.** kNN (k = 1 and 3, L2, majority vote) and a one-vs-rest least-squares linear probe with
no regularisation, as in the AlphaEarth Foundations paper (S18.1), at 1, 10 and max labels per
class; a regularised linear probe (ridge) at 1 and 10; logistic regression (scikit-learn's default
objective) and a 128-64 MLP with BatchNorm and dropout at max; the repo's dilated FCN (630 m) at
max. 1- and 10-label rows are means over 100 and 50 random draws per fold and seed.

**Metrics.** `mangrove_iou` and `balanced_accuracy` (mangrove vs rest) from the 11-class argmax;
`balanced_accuracy_11class`; `mangrove_iou_tuned` (validation-tuned threshold) for logreg, MLP, FCN.

## Findings

1. **AlphaEarth is the best single feature set for per-pixel models, by a small margin.** With all
   labels the gap to the 14-band S2 + S1 composite is 0.025 IoU for logistic regression and 0.036
   for the MLP; MOSAIKS features of the same composite are within 0.015-0.030. Clay reaches 0.819
   with logreg, Prithvi 0.676.
2. **A small CNN on the raw composite matches it.** On the README's four held-out regions the
   dilated FCN scores 0.875 ± 0.005 on S2 + S1 and 0.864 ± 0.015 on AlphaEarth (0.851 ± 0.006 on
   CCDC). The embeddings' advantage is that a per-pixel linear model is enough, not that they hold
   information the composite lacks. See `leads/2026-12-17-s2-fcn-matches-alphaearth.md`.
3. **The gap opens at 10 labels per class**, where AlphaEarth leads the best alternative by 0.05
   (kNN) to 0.09 (ridge) IoU, and closes again at 1 label per class, where AlphaEarth, the composites
   and MOSAIKS all score 0.33-0.36 with kNN (CCDC, Clay and Prithvi 0.17-0.25).
4. **Google's unregularised linear probe fails when labels ≈ dimensions.** At 10 labels per class
   (about 110 labels) AlphaEarth (64-d) scores 0.403 with least squares and 0.666 with ridge on the
   same draws. Clay (0.297 → 0.491) and Prithvi (0.301 → 0.437) are affected too. The 12-14 band
   composites are not (0.57-0.59 with least squares), which makes them look better than
   AlphaEarth in the least-squares column for a reason unrelated to content. Use the ridge column.
5. **Location alone does not transfer.** XY and SatCLIP sit at balanced accuracy 0.50 under LORO
   (their IoU of 0.2-0.4 with linear models is the mangrove share of the test pixels, from
   predicting mangrove everywhere). Elevation lifts XYZ to 0.65 balanced accuracy with logreg.
6. **Papua is where AlphaEarth's linear models fail.** Held out, AlphaEarth logreg scores 0.501
   while AlphaEarth kNN scores 0.871 and every imagery baseline's logreg scores 0.52-0.71. See
   `leads/2026-12-17-papua-linear-failure.md`.
7. **Points agree with chips.** On the class-balanced labeled points the order is the same and the
   margins are smaller still: logreg 0.709 AlphaEarth, 0.697 S2 + S1, 0.685 S2, 0.598 CCDC.

## Against the README

- 4-region means agree: logreg 0.848 here vs 0.825; FCN 0.864 vs 0.83-0.87; kNN 0.74-0.75 (k = 1, 3)
  vs 0.76 (k = 5).
- **Jamaica does not.** The README's `pixel_logreg` has Jamaica at 0.575 held out. On the shared
  extraction this harness gives 0.826 (seed 0), and the repo's own
  `mangrove compare-pixel --models logreg --holdout jamaica --seed 0` gives 0.819
  (`results/repo_compare_pixel/`). So the difference is in the data, not the harness: the
  README's "logistic regression falls behind in Jamaica" does not reproduce on today's extraction.
  Mekong moves the other way (0.756 here, 0.843 in the README). This belongs to WP0.

## Where this deviates from Google's baselines

- **Composites:** Google concatenates Sentinel-2 L1C, Landsat 8/9 and Sentinel-1 composites (16-d,
  standardised with AlphaEarth pretraining statistics). Here: Sentinel-2 SR median (Cloud Score+
  ≥ 0.6) + NDVI + MNDWI, with and without Sentinel-1 mean VV/VH, no Landsat; z-scored with
  training-region statistics.
- **CCDC:** Google's `projects/CCDC/measures/v4` is not readable from this project;
  `projects/CCDC/v4` (1985-2024, no thermal band) is. 54-d instead of 56-d. The intercept is
  re-referenced to mid-2020 so it is a reflectance. Pixels with no fit get the training mean.
- **MOSAIKS:** Sentinel-2 composite only (Google also feeds Sentinel-1 and Landsat); features are
  pooled over a 9×9 window around each pixel to give a dense map. The pool size was fixed in
  advance, not tuned.
- **Prithvi:** frames are least-cloudy-first mosaics of Fmask-cleaned HLS L30 scenes per
  four-month period, not single scenes under 20% cloud.
- **Clay:** v1.5 (1024-d; Google's 768-d suggests v1) on the annual S2 composite as one frame, not
  per-scene embeddings averaged over time, and no Sentinel-1 or Landsat. Tokens are interpolated
  to the pixel (as Google does for ViT and Prithvi) rather than averaged over the patch.
- **Normalisation:** AlphaEarth is used as released (unit vectors); everything else is z-scored
  with the training regions' statistics, including in the 1- and 10-label rows. Google tuned
  baseline hyperparameters on its evaluation suite; nothing here was tuned on test regions.
- **Label regimes:** "max" is all 300,000 training pixels (or all labeled points), not a
  class-balanced set. Low-label draws: 100 and 50 per fold and seed (Google: 1000 and 500).
- **Split:** leave-one-region-out, which Google does not use; it is why the location controls
  score at chance.
- **Validation blocks** of a training region are fixed per seed rather than redrawn per held-out
  region as `compare-pixel` does (features are then extracted once per region and seed).
- **FCN inputs** other than AlphaEarth are z-scored with label-free statistics over all chips.

## Caveat on the labels

Classes 2-11 come largely from ESA WorldCover, itself a Sentinel-1/2 product, so Sentinel-2
composites predicting these labels is partly circular. Mangrove (GMW v3) is from ALOS PALSAR and
Landsat. WP3's drone labels are the independent check.

## Reproduce

Setup (extra packages go in the package venv, not the shared environment):

```bash
cd wp/1_baselines
uv venv --python A:/anaconda3/envs/gee/python.exe --system-site-packages .venv
uv pip install --python .venv/Scripts/python.exe --no-deps timm einops vit-pytorch
uv pip install --python .venv/Scripts/python.exe --no-deps torchvision --index-url https://download.pytorch.org/whl/cu130
git clone --depth 1 https://github.com/microsoft/satclip.git weights/ext/satclip
git clone --depth 1 https://github.com/Clay-foundation/model.git weights/ext/clay
# weights (free, Hugging Face): microsoft/SatCLIP-ViT16-L40 (MIT),
# ibm-nasa-geospatial/Prithvi-EO-1.0-100M (Apache-2.0), made-with-clay/Clay v1.5 (Apache-2.0)
# into weights/SatCLIP-ViT16-L40, weights/Prithvi-EO-1.0-100M, weights/Clay/v1.5
bash run_all.sh        # every stage is resumable; see the script for the individual commands
```

`run_all.sh` runs, in order: `baselines.pull` (Earth Engine, 3 workers: 9,900 chip rasters and the
point samples), `baselines.embed prithvi|clay`, `baselines.harness pools|feats|probe|ridge` for
points and chips, `baselines.fcn prepare|train|rows`, `baselines.harness wandb|summarize`,
`baselines.table`. Jobs run with 3 CPU threads at below-normal priority and under 8 GB RAM and
6 GB GPU. Tests: `PYTHONPATH=src python -m pytest` from the repo root (13 tests here, synthetic
data only).

W&B: project `alphaearth-mangrove-paper`, group `wp1`, 138 runs (one per feature set, split and
seed for the probes; one per fold for the FCN), each with a description.

Not in git: `data/` (rasters, pools, token embeddings), `weights/`, FCN checkpoints.
