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
# GPU models, seed 0 across every model before seeds 1 and 2, stopping at 12 GPU hours
WP4_THREADS=1 python wp/4_loro/run_loro.py --wandb --seeds 0 1 2 --limit-hours 12 --min-free-mb 3000 \
    --models mlp_h128-64_bn_do0.1 fcn_rf63 segformer fcn_rf1 mlp_h128-64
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
- kNN, logistic regression and the sklearn pixel MLP: all 11 regions, seeds 0-2 (99 folds), plus
  the 4-region control with seeds 0-2 (36 folds).
- The five GPU models: all 11 regions at **seed 0 only**, plus 5 seed-1 folds of the regularized
  MLP. The queue stopped at the 12 GPU-hour cap (12.02 h logged in `results/timing.csv`). A fold
  took 7 to 54 minutes (median 11) on the shared GPU whatever the model, so seeds 1 and 2 (105 folds) need
  roughly 20 more GPU hours. Every GPU-model number below is therefore a single run with no seed
  spread, and the differences among those models are not resolved.
- No 4-region control for the GPU models.

## Overall (mean mangrove IoU over 11 held-out regions)
From `results/overall.csv`. Seed std is over the seed means; "regions std" is the spread of the
per-region scores.

| model | IoU | seed std | balanced acc. | regions std | weakest region | seeds |
|---|---|---|---|---|---|---|
| MLP 128-64 + BatchNorm + dropout 0.1 | 0.890 | n/a | 0.943 | 0.058 | Mekong 0.812 | 1 |
| dilated FCN, 630 m | 0.867 | n/a | 0.922 | 0.075 | Papua 0.719 | 1 |
| per-pixel FCN | 0.863 | n/a | 0.918 | 0.104 | Papua 0.597 | 1 |
| MLP 128-64, no regularization (torch) | 0.859 | n/a | 0.910 | 0.128 | Papua 0.511 | 1 |
| SegFormer-B0 | 0.853 | n/a | 0.903 | 0.119 | Papua 0.524 | 1 |
| logistic regression | 0.850 | 0.001 | 0.906 | 0.131 | Papua 0.500 | 3 |
| pixel MLP 128-64 (sklearn) | 0.846 | 0.018 | 0.920 | 0.083 | Niger Delta 0.685 | 3 |
| kNN (k=5) | 0.814 | 0.007 | 0.906 | 0.152 | Jamaica 0.425 | 3 |

Per-region means and standard deviations for every model are in `results/per_region.csv` and
`results/tables.md`.

## Findings
- **No region fails for every model.** Papua is the closest: logistic regression (0.500 ± 0.002),
  the unregularized torch MLP (0.511), SegFormer (0.524) and the per-pixel FCN (0.597) call nearly
  all forest mangrove (recall 0.99-1.00, precision 0.50-0.60; logreg's coastal-forest IoU is 0.00),
  while kNN (0.891 ± 0.025) and the regularized MLP (0.863, one seed) hold up. Papua's chips are
  47% mangrove and 46% coastal forest, the largest forest share of any region (Jamaica is next at
  26%), with 1.5% water (`results/region_stats.csv`). See `leads/2026-12-17-papua-coastal-forest.md`.
- **Jamaica fails for kNN only** (0.425 ± 0.018; precision 0.43 at recall 0.95). Every other
  model scores 0.79-0.85 there. Jamaica has the second-lowest mangrove share (21%).
- **Niger Delta: the sklearn MLP is unstable** (0.805, 0.806, 0.443 by seed, from low recall);
  the other models score 0.89-0.96.
- **Ranking is not stable across regions.** The model that is best in a region leads the second
  by less than 0.03 everywhere, and by more than twice the seed std only in Mahakam. kNN is last
  in 7 of 11 regions and first in Papua; logistic regression is first in Mahakam and last in
  Papua. A region's ordering agrees with the all-region ordering at Spearman 0.7 or more in only
  4 regions (Matang, Para, Rufiji, Sundarbans) and is negative in Everglades and Papua
  (`results/ranking.csv`). Among the three models with three seeds, logistic regression is best
  in every seed in Jamaica, Mahakam, Niger Delta and Rufiji; elsewhere the best of the three
  changes with the seed.
- **The regularized MLP has the highest mean and the smallest spread across regions**, but on one
  seed. Its lead over the next model (0.023) is about the size of the sklearn MLP's seed std.

## Check against the README (4 held-out regions)
The checked-in LORO folds trained on only the 3 other original regions (`train_px` 90,024 and 900
chips in `results/model_comparison/*/holdout_*.json`), not on 10. The `loro_orig4` control repeats
that protocol on today's chips; `results/readme_check.csv` has every row.

| model | README mean of 4 | 4-region control, today's chips | train on 10, same 4 regions |
|---|---|---|---|
| logistic regression | 0.825 | 0.791 | 0.849 |
| pixel MLP (sklearn) | 0.824 | 0.759 | 0.848 |
| kNN | 0.758 | 0.750 | 0.749 |
| dilated FCN | 0.845 | not run | 0.864 (seed 0) |
| per-pixel FCN | 0.834 | not run | 0.859 (seed 0) |
| SegFormer-B0 | 0.832 (seed 42) | not run | 0.861 (seed 0) |

Gaps over 0.03 IoU against the checked-in numbers:
- Same protocol (control): logreg Jamaica 0.501 vs 0.575 and mean 0.791 vs 0.825; kNN Everglades
  +0.034, Jamaica -0.044; sklearn MLP Jamaica 0.640 vs 0.770, Sundarbans 0.704 vs 0.943,
  Everglades +0.042, Mekong +0.066. The control does not reproduce the README within 0.03. WP6
  reports that today's chips for these four regions are not the footprints behind the README.
- Train on 10: logreg Jamaica 0.828 vs 0.575 (+0.253), Everglades -0.053, Mekong -0.087; kNN
  Mekong -0.058; SegFormer Jamaica +0.123, Sundarbans -0.055; per-pixel FCN Mekong +0.124,
  Everglades -0.076; dilated FCN Mekong +0.057.

**Jamaica logreg (WP3's note).** Trained on 10 regions it scores 0.828 ± 0.008, matching WP3's
0.828 ± 0.009; trained on the 3 other original regions it scores 0.501 ± 0.039, on the README's
side (0.575). The README's "logreg falls behind in Jamaica" comes from the 3-region training
set, not from the model. Settings: sklearn `LogisticRegression(max_iter=3000)`, so lbfgs,
multinomial over 11 classes, L2 with C = 1, no standardization, no class weights; 30,000 pixels
per training region (about 300,000 for 10 regions, 90,000 for 3); argmax decision. The IoU at
the validation-tuned threshold is in the fold files but not used here.

## Files
- `results/summary.csv`: shared schema, one row per model, seed, split, region and metric.
- `results/per_region*.csv`, `overall*.csv`, `ranking*.csv`, `readme_check.csv`, `tables.md`.
- `results/region_stats.csv`: class mix, masked share and mangrove share per region.
- `results/runs/<all11|orig4>/<run>/holdout_<region>.json`: every fold as the package wrote it.
- `results/timing.csv`: wall time, device, commit and date per fold.
- W&B: project `alphaearth-mangrove-paper`, group `wp4`. One pixel-model queue died on a W&B
  init timeout before retries were added, so at least one sklearn-MLP fold has results on disk
  but no W&B run.
