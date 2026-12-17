#!/usr/bin/env bash
# Torch part of WP7 for one model (fcn_rf1 or mlp_bn): block sweep, 5 km buffer with control,
# model seeds, then the repo's own pooled command. Run from the worktree root; resumes.
# Each step is retried (W&B outages abort a run); after 3 failures W&B goes offline
# (`wandb sync wandb/offline-run-*` uploads those runs later).
set -u
M=$1; SEED=$2          # repro seed: 42 for fcn_rf1 (the committed run), 0 for mlp_bn
PY=${PY:-A:/anaconda3/envs/gee/python.exe}
export PYTHONPATH="$(pwd -W 2>/dev/null || pwd)/src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 WANDB_SILENT=true
mkdir -p wp/7_leakage/data/logs
try() {
  for n in 1 2 3 4 5 6 7 8; do
    [ "$n" -gt 3 ] && export WANDB_MODE=offline
    "$@" && return 0
    sleep 60
  done
  return 1
}
for e in blocks buffer model_seeds; do
  try $PY wp/7_leakage/wp7_sweep.py run --exp $e --models $M >> wp/7_leakage/data/logs/torch_$M.log 2>&1
done
try $PY wp/7_leakage/wp7_repro.py --models $M --seeds $SEED --loader-workers 0 >> wp/7_leakage/data/logs/repro_$M.log 2>&1
