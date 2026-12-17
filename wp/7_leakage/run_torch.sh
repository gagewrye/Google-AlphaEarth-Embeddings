#!/usr/bin/env bash
# Torch part of WP7 for one model (fcn_rf1 or mlp_bn): block sweep, 5 km buffer with control,
# model seeds, then the repo's own pooled command. Run from the worktree root; resumes.
set -u
M=$1; SEED=$2          # repro seed: 42 for fcn_rf1 (the committed run), 0 for mlp_bn
PY=${PY:-A:/anaconda3/envs/gee/python.exe}
export PYTHONPATH="$(pwd -W 2>/dev/null || pwd)/src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 WANDB_SILENT=true
mkdir -p wp/7_leakage/data/logs
for e in blocks buffer model_seeds; do
  $PY wp/7_leakage/wp7_sweep.py run --exp $e --models $M >> wp/7_leakage/data/logs/torch_$M.log 2>&1
done
$PY wp/7_leakage/wp7_repro.py --models $M --seeds $SEED --loader-workers 0 >> wp/7_leakage/data/logs/repro_$M.log 2>&1
