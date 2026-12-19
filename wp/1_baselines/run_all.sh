#!/usr/bin/env bash
# WP1 end to end. Run from wp/1_baselines with the package venv (see README.md, "Setup").
# Every stage is resumable: finished chips, pools, features and jobs are skipped.
set -euo pipefail
PY=${PY:-.venv/Scripts/python.exe}
export PYTHONPATH=".;../../src"
# shared machine: 3 CPU threads per job, one job at a time (baselines.limits also lowers priority)
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3

# 1. Earth Engine pulls keyed to the shared extraction (3 workers)
$PY -m baselines.pull --kinds points s2 ccdc hls

# 2. Token embeddings from open weights (GPU, < 3 GB)
$PY -m baselines.embed prithvi
$PY -m baselines.embed clay

# 3. Labeled-point table: pools, features, probes
$PY -m baselines.harness pools  --kind points
$PY -m baselines.harness feats  --kind points
$PY -m baselines.harness probe  --kind points --wandb

# 4. Chip-pixel table
$PY -m baselines.harness pools  --kind chips
$PY -m baselines.harness feats  --kind chips
$PY -m baselines.harness probe  --kind chips --wandb

# 4b. Regularised linear probe at 1 and 10 labels per class (same draws as the least-squares one)
$PY -m baselines.harness ridge --kind points --wandb
$PY -m baselines.harness ridge --kind chips --wandb

# 5. FCN on dense rasters, the README's four held-out regions
$PY -m baselines.fcn prepare --features s2s1 ccdc
$PY -m baselines.fcn train   --features aef s2s1 ccdc --wandb
$PY -m baselines.fcn rows
$PY -m baselines.harness wandb          # backfill probe jobs whose W&B logging failed

# 6. summary.csv and table.md
$PY -m baselines.harness summarize
$PY -m baselines.table
