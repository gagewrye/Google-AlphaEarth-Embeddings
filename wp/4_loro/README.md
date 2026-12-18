# WP4: leave-one-region-out over all 11 regions, with seeds

Question: how stable is cross-region performance across all regions and seeds?

Run on Dec 16-17, 2026 from branch `wp/4_loro` (cut from `change-sweep-results` at e46d9e5; the
commit of each fold is in `results/timing.csv`), shared chips from `configs/default.yaml`, year 2020.

## Commands
Run from the worktree root with `PYTHONPATH=src`.

```bash
# pixel models (CPU): 11 regions x seeds 0-2, then the README's 4-region protocol as a control
WP4_THREADS=2 python wp/4_loro/run_loro.py --wandb --models logreg pixel_mlp knn
WP4_THREADS=2 python wp/4_loro/run_loro.py --wandb --models logreg pixel_mlp knn --train-set orig4
# GPU models (as run: seed 0 first under a 12 GPU-hour stop, then seeds 1 and 2 under a 36-hour
# stop; one command with --seeds 0 1 2 gives the same folds)
WP4_THREADS=1 python wp/4_loro/run_loro.py --wandb --seeds 0 1 2 --limit-hours 36 --min-free-mb 3000 \
    --models mlp_h128-64_bn_do0.1 fcn_rf63 segformer fcn_rf1 mlp_h128-64
python wp/4_loro/wandb_backfill.py    # log folds whose W&B run is missing (2 were)
python wp/4_loro/region_stats.py      # class mix per region -> results/region_stats.csv
python wp/4_loro/aggregate.py         # results/summary.csv, per_region.csv, overall.csv, ranking.csv,
                                      # readme_check.csv, tables.md
pytest tests wp/4_loro/tests
```

`run_loro.py` calls the package's own LORO code fold by fold (`pixel.run` for compare-pixel,
`seg.train.run` for train-seg), so splits and hyperparameters are the CLI defaults: 30,000
training pixels per region and 100,000 test pixels for the pixel models; 40 epochs, batch 16,
0.1-degree validation blocks for the rest. Three things differ from running the CLI by hand, none
of which change a setting: chips are read from an uncompressed memmap copy in the main process
(identical tensors, tested), kNN runs with `n_jobs=1`, and checkpoints are deleted after scoring.

| label | command equivalent |
|---|---|
| `knn`, `logreg`, `pixel_mlp` | `mangrove compare-pixel --models knn logreg mlp --seed N` |
| `mlp_h128-64` | `train-seg --model mlp --mlp-hidden 128,64` |
| `mlp_h128-64_bn_do0.1` | the same with `--mlp-norm --mlp-dropout 0.1` (the regularized MLP) |
| `fcn_rf1` / `fcn_rf63` | `train-seg --model fcn --fcn-dilations 0,0,0,0,0` / default dilations (630 m) |
| `segformer` | `train-seg` (SegFormer-B0) |

Balanced accuracy is binary, mangrove against everything else, rebuilt from each fold's stored
precision, recall and pixel counts. `split` in `summary.csv` is `loro` (train on the other 10
regions) or `loro_orig4` (train on the other 3 of Everglades, Jamaica, Mekong, Sundarbans).

## What is and is not complete
- All 8 models on all 11 regions with seeds 0-2: 264 folds. The five GPU models took 29.0 GPU
  hours over 165 folds (median 8 minutes a fold on the shared GPU; `results/timing.csv`). The
  first 12 hours were the spec's cap; the coordinator approved up to 24 more for seeds 1 and 2.
- The README's 4-region protocol (train on 3) as a control, seeds 0-2, for kNN, logistic
  regression and the sklearn MLP only (36 folds). It was not approved for the GPU models, so
  **the README comparison for the FCNs, the torch MLPs and SegFormer mixes two differences:
  protocol (10 training regions against 3) and chips (today's footprints against the README's)**.

## Logistic regression in Jamaica: trained on 3 regions vs trained on 10
| trained on | training pixels | Jamaica IoU | precision | recall | seeds |
|---|---|---|---|---|---|
| 3 other original regions, checked-in README fold | 90,024 | 0.575 | 0.595 | 0.946 | 1 |
| 3 other original regions, today's chips | 90,002 | 0.501 ± 0.039 | 0.512 | 0.961 | 3 |
| 10 other regions, today's chips | 300,026 | 0.828 ± 0.008 | 0.888 | 0.925 | 3 |

The README's "logistic regression falls behind in Jamaica" belongs to the 3-region training set,
not to the model. This also settles WP3's note: their 0.828 ± 0.009 is the 10-region number.
Settings: sklearn `LogisticRegression(max_iter=3000)`, so lbfgs, multinomial over 11 classes, L2
with C = 1, no standardization, no class weights; 30,000 pixels per training region; argmax
decision. The IoU at the validation-tuned threshold is in the fold files but not used here.

## Overall (mean mangrove IoU over 11 held-out regions, seeds 0-2)
From `results/overall.csv`. Seed std is over the three seed means; "regions std" is the spread of
the per-region scores.

| model | IoU | seed std | balanced acc. | regions std | weakest region |
|---|---|---|---|---|---|
| MLP 128-64 + BatchNorm + dropout 0.1 | 0.873 | 0.016 | 0.927 | 0.079 | Papua 0.708 |
| SegFormer-B0 | 0.867 | 0.014 | 0.916 | 0.101 | Papua 0.599 |
| per-pixel FCN | 0.864 | 0.018 | 0.919 | 0.089 | Papua 0.648 |
| dilated FCN, 630 m | 0.864 | 0.021 | 0.922 | 0.080 | Papua 0.693 |
| MLP 128-64, no regularization (torch) | 0.853 | 0.005 | 0.903 | 0.128 | Papua 0.506 |
| logistic regression | 0.850 | 0.001 | 0.906 | 0.131 | Papua 0.500 |
| pixel MLP 128-64 (sklearn) | 0.846 | 0.018 | 0.920 | 0.083 | Niger Delta 0.685 |
| kNN (k=5) | 0.814 | 0.007 | 0.906 | 0.152 | Jamaica 0.425 |

Per-region means and standard deviations for every model are in `results/per_region.csv` and
`results/tables.md`.

## Findings
- **Seven of the eight models are within 0.03 mean IoU (0.846-0.873), and the top four are
  within one seed std of each other.** Only kNN (0.814) is clearly behind. The README's "a
  per-pixel model is enough" holds over 11 regions; nothing here separates the regularized MLP,
  the FCNs and SegFormer.
- **No region fails for every model, but Papua is hard for all but kNN.** Mean IoU there:
  kNN 0.891 ± 0.025, sklearn MLP 0.800 ± 0.182, regularized MLP 0.708 ± 0.160, dilated FCN
  0.693 ± 0.168, per-pixel FCN 0.648 ± 0.173, SegFormer 0.599 ± 0.112, torch MLP 0.506 ± 0.005,
  logistic regression 0.500 ± 0.002. The failing runs call nearly all forest mangrove (recall
  0.99-1.00, precision 0.50-0.70; logreg's coastal-forest IoU is 0.00). Papua's chips are 47%
  mangrove and 46% coastal forest, the largest forest share of any region (Jamaica is next at
  26%), with 1.5% water (`results/region_stats.csv`). Papua supplies most of every trained
  model's seed variance: the regularized MLP scores 0.863, 0.716 and 0.544 there by seed.
  See `leads/2026-12-17-papua-coastal-forest.md`.
- **Jamaica fails for kNN only** (0.425 ± 0.018; precision 0.43 at recall 0.95). Every other
  model scores 0.79-0.86 there.
- **Niger Delta: the sklearn MLP is unstable** (0.805, 0.806, 0.443 by seed, from low recall);
  the other models score 0.90-0.95.
- **Model ranking is not stable across regions.** Outside Papua, the best model in a region
  leads the second by under 0.03, and by more than twice the seed std only in Mahakam (logistic
  regression). In Papua kNN leads by 0.09. kNN is last in 6 of 11 regions and first in Papua;
  logistic regression is first in Mahakam, Mexico Pacific and Niger Delta and last in Papua. A
  region's ordering agrees with the all-region ordering at Spearman 0.7 or more in only 2 regions
  (Matang, Rufiji) and is near zero or negative in Everglades, Mahakam, Mexico Pacific and Papua
  (`results/ranking.csv`).
- **Ranking is not stable across seeds either.** The same model is best in all three seeds in
  only 3 regions: Jamaica (SegFormer), Mahakam (logistic regression) and Para (torch MLP).

## Lead: a few local labels fix Papua for logistic regression
`python wp/4_loro/papua_labels.py run | summarize | wandb`; note in
`leads/2026-12-17-papua-local-labels.md`, tables in `results/papua_labels/`. Adding 30 Papua
pixels (15 mangrove, 15 coastal forest; weighted as one region, WP5's protocol) lifts logistic
regression on the other Papua chips from 0.464 ± 0.192 to 0.920 ± 0.078 mangrove IoU, and the
share of forest called mangrove from 99.6% to 1.4%. kNN goes from 0.838 to 0.900. A pixel-sampled
regularized MLP is already at 0.918 with no local labels and stable across seeds, so the seed
instability of the chip-trained MLP in the main table is not explained or cured here.

## Check against the README (4 held-out regions)
The checked-in LORO folds trained on only the 3 other original regions (`train_px` 90,024 and 900
chips in `results/model_comparison/*/holdout_*.json`), not on 10. The `loro_orig4` control repeats
that protocol on today's chips for the pixel models; `results/readme_check.csv` has every row.

| model | README mean of 4 | 4-region control, today's chips | train on 10, same 4 regions |
|---|---|---|---|
| logistic regression | 0.825 | 0.791 | 0.849 ± 0.002 |
| pixel MLP (sklearn) | 0.824 | 0.759 | 0.848 ± 0.009 |
| kNN | 0.758 | 0.750 | 0.749 ± 0.008 |
| dilated FCN | 0.845 | not run | 0.862 ± 0.013 |
| per-pixel FCN | 0.834 | not run | 0.867 ± 0.007 |
| SegFormer-B0 | 0.832 (seed 42) | not run | 0.882 ± 0.018 |

Gaps over 0.03 IoU against the checked-in numbers:
- Same protocol (control): logreg Jamaica 0.501 vs 0.575 and mean 0.791 vs 0.825; kNN Everglades
  +0.034, Jamaica -0.044; sklearn MLP Jamaica 0.640 vs 0.770, Sundarbans 0.704 vs 0.943,
  Everglades +0.042, Mekong +0.066. The control does not reproduce the README within 0.03. WP6
  reports that today's chips for these four regions are not the footprints behind the README.
- Train on 10: logreg Jamaica +0.253, Everglades -0.053, Mekong -0.087; kNN Everglades +0.034,
  Mekong -0.058; sklearn MLP Everglades +0.052, Mekong +0.037; per-pixel FCN Mekong +0.128,
  Jamaica +0.034, mean +0.033; dilated FCN Mekong +0.065; SegFormer Jamaica +0.127, Everglades
  +0.075, mean +0.050.
- The README's range "0.82-0.84 for logistic regression, the pixel MLP, the dilated FCN and
  SegFormer" becomes 0.85-0.87 over 11 regions with 10 training regions.

## Files
- `results/summary.csv`: shared schema, one row per model, seed, split, region and metric.
- `results/per_region*.csv`, `overall*.csv`, `ranking*.csv`, `readme_check.csv`, `tables.md`.
- `results/region_stats.csv`: class mix, masked share and mangrove share per region.
- `results/runs/<all11|orig4>/<run>/holdout_<region>.json`: every fold as the package wrote it.
- `results/timing.csv`: wall time, device, commit and date per fold.
- W&B: project `alphaearth-mangrove-paper`, group `wp4`, one run per fold (300). Two pixel-model
  folds lost their run to a W&B timeout and were backfilled from the stored metrics by
  `wandb_backfill.py` (tag `backfill`).
