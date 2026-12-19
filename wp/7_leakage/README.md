# WP7 Spatial leakage check

**Question:** do 5 km blocks inflate pooled scores?

**Answer:** barely. Removing every training chip within 5 km of a test chip lowers pooled mangrove
IoU by 0.004 (logistic regression), 0.007 (per-pixel FCN) and 0.007 (regularized MLP) against a
control that drops the same number of training chips at random, so 5 km blocks inflate pooled IoU
by less than 0.01, well under the spread between block assignments (0.006 to 0.009).

Run on 2026-12-16 from branch `wp/7_leakage` (code at commit 31095ed, cut from
`change-sweep-results` e46d9e5), on the shared extraction (11 regions, 3300 chips, year 2020).
All numbers below are measured here; nothing is carried over from earlier runs.

## Two things to know before reading the numbers

1. **The README's pooled numbers were not made with 5 km blocks.** `block_deg: 0.05` in
   `configs/default.yaml` only reaches `mangrove diagnose` (point diagnostics). `train-seg
   --protocol pooled` and `compare-pixel --protocol pooled` take the block size from
   `TrainConfig.block_deg = 0.1` (about 11 km), and the committed run files record
   `block_deg: 0.1`. The README text says "held-out ~5 km blocks". So the question "do 5 km
   blocks inflate" is answered below for both sizes.
2. **The per-pixel FCN's 0.91 depends on leaving one region out of the mean.** The committed run
   (`results/model_comparison/pooled_fcn_rf1`, one split, seed 42) has 4 Papua test chips with no
   mangrove pixel, so Papua's IoU is 0. The mean over the other 10 regions is 0.908; over all 11
   it is 0.826. This package reports the mean over regions that have mangrove in their test chips.

## Reproduction of the README pooled numbers (repo protocol, 0.1 degree blocks)

`python wp/7_leakage/wp7_repro.py` calls the functions behind the CLI commands unchanged.
Source: `results/repro_table.csv`, run folders under `results/repro/model_comparison/`.

| model | README | rerun here | committed run files |
|---|---|---|---|
| logistic regression, seeds 0 / 1 / 2 | 0.90 | 0.888 / 0.890 / 0.926, mean 0.901 | 0.902 / 0.891 / 0.927 |
| MLP 128-64 + BN + dropout, seed 0 | 0.90 | 0.899 | 0.907 |
| per-pixel FCN, seed 42 | 0.91 | 0.932 over the 10 regions with test mangrove; 0.847 over all 11 | 0.908; 0.826 |

All three are within 0.03 of the README under the convention in point 2. The rerun differs from
the committed files by up to 0.024 per run although seeds and code are the same; the chips were
re-extracted for this project and I could not compare them with the chips behind the committed
runs, which are not on this machine.

## Autocorrelation range

`python wp/7_leakage/wp7_variogram.py` -> `results/variogram.csv`, `results/autocorr_range.csv`,
`results/variogram.png`.

Estimator: empirical semivariogram per region over 64 labelled pixels from each of 300 chips
(19 200 pixels per region), log-spaced lag bins. For the embeddings the semivariance is the mean
of 1 - cosine similarity (half the squared distance between unit vectors); for labels it is the
probability that two pixels differ in class; for residuals it is half the squared difference of
1[mangrove] - p(mangrove), with p from logistic regression that never saw the pixel's 0.2 degree
block. The sill is the variable's variance over the region's sample. The range is where the
semivariogram first reaches 95% of the sill; intervals are a bootstrap over chips (200 draws).

| variable | 95% range, median over regions (min to max) | 50% range, median | correlation left at 1.28 / 5 / 10 / 20 km, median |
|---|---|---|---|
| embedding | 14.6 km (4.8 to 53) | 0.77 km | 0.39 / 0.21 / 0.11 / 0.01 |
| label, 11 classes | 12.3 km (4.6 to 45) | 0.79 km | 0.45 / 0.21 / 0.09 / 0.02 |
| mangrove vs rest | 8.0 km (1.1 to 46) | 1.0 km | 0.45 / 0.16 / 0.02 / -0.03 |
| held-out logreg residual | 1.1 km (0.12 to 17) | 0.08 km | 0.05 / -0.01 / -0.01 / 0.01 |

- The embeddings and labels stay correlated well past 5 km: the embedding range exceeds one
  0.05 degree block in 10 of 11 regions, and exceeds 20 km in Mekong (53 km), Sundarbans (36 km)
  and Niger Delta (24 km). By this measure alone 5 km blocks look too small.
- The residuals, which are what a nearby training chip can actually leak, lose most of their
  correlation within a chip width: about 40% of residual variance is already there at the
  smallest lag (about 50 m), and the median correlation at 1.28 km is 0.05. Everglades (range
  17 km, correlation 0.15 at 5 km) and Sundarbans (0.23 at 5 km) are the exceptions; their
  intervals are wide (Everglades 1.1 to 25 km).
- What the sampling supports: pairs inside a chip cover about 50 m to 1.8 km; pairs between
  chips start at 0.64 km (chips may overlap by half) and are read up to the longest lag with at
  least 30 distinct chip pairs, which is 44 km (Papua) to 262 km (Mekong) depending on the
  region's extent. Chips are placed half on mangrove and the rest within 5 km of mangrove, so
  these are ranges within the coastal zone as sampled, not of the landscape.

## Score against block size

`python wp/7_leakage/wp7_sweep.py run --exp blocks --models logreg fcn_rf1 mlp_bn` ->
`results/block_table.csv`, `results/block_size.png`.

Design: at each block size the test set is 20% of each region's *chips* (whole blocks, picked in
random order until the chip count is closest to 20%), and validation is 10% of the rest, so test
and training sizes stay equal across block sizes (2360 to 2380 training chips at 0, 0.05 and
0.1 degrees; 2217 at 0.2 degrees, where blocks are coarse and a region's test share ranges from
7% to 40%). Each block assignment (split seed) also shifts the grid origin. Models, losses and
training settings are the repo's (`pixel.make`, `seg.train.fit`). Every valid pixel of every test
chip is scored. IoU is the mean over regions.

| model | single chips | 0.05° (5.6 km) | 0.1° (11 km) | 0.2° (22 km) | spread over block assignments at 0.05° | spread over model seeds |
|---|---|---|---|---|---|---|
| logistic regression (10 assignments) | 0.919 | 0.915 | 0.905 | 0.896 | 0.009 | 0.0003 |
| per-pixel FCN (3 assignments) | 0.938 (1 run) | 0.920 | 0.927 | 0.916 | 0.007 | 0.0008 |
| MLP 128-64 + BN + dropout (3 assignments) | not run | 0.915 | 0.921 | 0.915 | 0.006 | 0.0010 |

Balanced accuracy (mangrove vs rest) moves the same way. At single chips / 0.05 / 0.1 / 0.2
degrees: logreg 0.961 / 0.959 / 0.956 / 0.953; FCN 0.969 / 0.961 / 0.966 / 0.960; at 0.05 / 0.1 /
0.2 degrees: MLP 0.959 / 0.962 / 0.959.

- Logistic regression: 5.6 -> 11 km blocks, -0.010 (standard error 0.005); 5.6 -> 22 km, -0.019
  (0.007). The spread over block assignments grows from 0.009 to 0.020 as blocks get larger,
  because fewer, larger test areas are sampled.
- Torch models: no trend that three assignments can resolve (differences of +0.007 and -0.004
  for the FCN, +0.006 and 0.000 for the MLP, standard errors 0.007 to 0.012). On those same three
  assignments logistic regression shows no drop either (0.905 / 0.907 / 0.900), so the two model
  families agree where they share splits; the logreg trend comes from the other seven.
- The model-seed spread is 10 times smaller than the block-assignment spread for every model.
  A pooled number from one split, as in the README, carries about ±0.01 to ±0.02 from the choice
  of test blocks alone.
- Larger blocks do not only remove leakage: they also test on fewer distinct places and, in the
  small regions, take a different share of the data. The buffer check below separates these.

## Buffer check (same test chips)

`python wp/7_leakage/wp7_sweep.py run --exp buffer --models logreg fcn_rf1 mlp_bn` ->
`results/buffer_table.csv`, `results/buffer.png`.

Test chips are fixed. Training and validation chips whose centre is within the buffer of a test
chip centre are dropped; the control drops the same number per region at random. The difference
between the two is the effect of proximity alone.

| model, test blocks | buffer | buffered | control | buffered - control (SE) | training chips left |
|---|---|---|---|---|---|
| logreg, 0.05° | 1.81 km | 0.915 | 0.915 | -0.0004 (0.0002) | 2234 of 2380 |
| logreg, 0.05° | 5 km | 0.911 | 0.915 | -0.004 (0.001) | 1386 |
| logreg, 0.05° | 10 km | 0.863 | 0.901 | -0.038 (0.007) | 459 |
| logreg, 0.1° | 1.81 km | 0.905 | 0.905 | -0.0001 (0.0002) | 2280 of 2363 |
| logreg, 0.1° | 5 km | 0.903 | 0.905 | -0.002 (0.001) | 1789 |
| logreg, 0.1° | 10 km | 0.887 | 0.902 | -0.014 (0.005) | 963 |
| per-pixel FCN, 0.05° | 5 km | 0.909 | 0.916 | -0.007 (0.004) | 1349 |
| MLP + BN + dropout, 0.05° | 5 km | 0.905 | 0.912 | -0.007 (0.002) | 1349 |

- Chips overlap: with 0.05 degree blocks 13% of test chips share pixels with a training or
  validation chip (7% at 0.1 degrees, 41% with a random chip split), because chips may overlap
  by half and blocks cut between them. Removing every such chip (1.81 km buffer, the chip
  diagonal) changes IoU by 0.0004. Shared pixels are not what holds the score up.
- A 5 km buffer costs 0.002 to 0.007. That is the leakage attributable to 5 km (and 11 km)
  blocks.
- At 10 km the buffer removes most of the training data of the small regions (the smallest
  region keeps 4 chips on average, and some keep none), so the 0.038 drop is the model losing
  the region, not leakage; it is the start of the slide from the pooled score towards the
  leave-one-region-out score (0.83 in the README). A 20 km buffer leaves no training chips in about 6 of
  11 regions and was not run (`results/split_geometry.csv`).

## What this means for the paper

- Pooled numbers can stay as they are. A caption should give the block size actually used (0.1
  degrees, about 11 km), the number of block assignments, and the convention for regions without
  test mangrove.
- Reporting pooled scores as a mean over several block assignments would remove a ±0.01 to ±0.02
  swing that currently looks like a difference between models.

## Files

| file | what |
|---|---|
| `wp7_leakage.py` | splits, buffers, chip cache, model runs, semivariogram |
| `wp7_sweep.py`, `config.yaml` | the block-size and buffer experiments |
| `wp7_variogram.py` | autocorrelation ranges |
| `wp7_repro.py` | the repo's own pooled protocol, rerun |
| `wp7_tables.py`, `wp7_figures.py` | run files -> `results/*.csv`, `results/*.png` |
| `run_torch.sh` | the torch runs for one model, with retries |
| `tests/test_wp7_leakage.py` | synthetic-data tests (8) |
| `results/summary.csv` | shared WP format, 9665 rows |
| `results/runs.csv`, `per_region.csv` | one row per run, and per run and region |
| `leads/` | lead notes |

## Commands

From the worktree root, with `PYTHONPATH=<worktree>/src` and Python `A:\anaconda3\envs\gee\python.exe`:

```
python wp/7_leakage/wp7_sweep.py cache
python wp/7_leakage/wp7_sweep.py splits
python wp/7_leakage/wp7_sweep.py run --exp blocks --models logreg --jobs 2
python wp/7_leakage/wp7_sweep.py run --exp buffer --models logreg --jobs 2
python wp/7_leakage/wp7_variogram.py
python wp/7_leakage/wp7_repro.py --models logreg
bash wp/7_leakage/run_torch.sh fcn_rf1 42
bash wp/7_leakage/run_torch.sh mlp_bn 0
python wp/7_leakage/wp7_tables.py
python -m pytest
```

Every training run is in W&B, project `alphaearth-mangrove-paper`, group `wp7`, with a one-line
description. Run files (per test chip) are under `data/runs/`, which is gitignored; the CSVs in
`results/` are built from them.

## Not done, and limits

- Torch models have three block assignments per block size and one model at each; their
  block-size trend is not resolved. The paired buffer check is the evidence for them.
- The torch buffer check was run at 5 km only, on 0.05 degree blocks.
- SegFormer, kNN and the dilated FCN have no pooled number in the README and were not run.
- Labels are the global-product labels, as everywhere in the repo. Label errors that are
  spatially smooth would count as signal here, not leakage.
- The per-pixel FCN reproduction is one run at seed 42, as in the README.
