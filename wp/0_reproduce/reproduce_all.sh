#!/usr/bin/env bash
# WP0: rerun every command behind the README tables and figures from one commit.
#
#   bash wp/0_reproduce/reproduce_all.sh [stage ...]        (default: every stage, in order)
#
# Stages: data loro pooled unseen rf context probes temporal change sweep report storm plots collect
#         (+ lead_jamaica, not in the default list)
#
# Everything runs with wp/0_reproduce/ as the working directory, so the repo's relative defaults
# (data/, results/, models/) land inside this package and the repo's own results/ is never touched.
# Each step is skipped when its output already exists; delete the output folder to rerun it.
#
# Environment:
#   PY           python interpreter (default: python)
#   SHARED_DATA  folder holding the output of `mangrove extract` + `mangrove chips` with
#                configs/default.yaml. If set, data/chips and data/processed are linked to it
#                (read-only use). If unset, both are extracted here from Earth Engine.
#   EE_WORKERS   concurrent Earth Engine requests (default 3)
#   CPU_THREADS, LOADER_WORKERS  optional CPU caps, see capped.py (unset = the repo's defaults)
#   GPU_FREE_MB  wait until this much GPU memory is free before a GPU job (default 8000; 0 = no wait)
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
PY="${PY:-python}"
EE_WORKERS="${EE_WORKERS:-3}"
GPU_FREE_MB="${GPU_FREE_MB:-8000}"
if command -v cygpath >/dev/null 2>&1; then   # Git Bash on Windows: python wants a Windows path
  export PYTHONPATH="$(cygpath -w "$REPO/src")"
else
  export PYTHONPATH="$REPO/src"
fi
export PYTHONUNBUFFERED=1
cd "${WORKDIR:-$HERE}"      # WORKDIR: another data/ + results/ tree, e.g. orig/ (original chips)
mkdir -p logs results data models

R4="everglades jamaica mekong sundarbans"
R10="everglades jamaica mahakam matang mekong niger_delta papua para rufiji sundarbans"
MC=results/model_comparison

mg() { "$PY" "$HERE/capped.py" -m mangrove_embed.cli "$@"; }
py() { "$PY" "$HERE/capped.py" "$@"; }
say() { echo; echo "=== $(date '+%F %T') $* ==="; }
gpu_wait() {
  [ "$GPU_FREE_MB" = 0 ] && return 0
  command -v nvidia-smi >/dev/null 2>&1 || return 0
  while :; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    [ "$free" -ge "$GPU_FREE_MB" ] && return 0
    echo "GPU has ${free} MiB free, waiting for ${GPU_FREE_MB}"; "$PY" -c "import time; time.sleep(120)"
  done
}
# seg <summary-folder> <train-seg args...>: one train-seg run, skipped when its summary exists
seg() {
  local tag="$1"; shift
  if [ -f "$MC/$tag/summary.csv" ]; then echo "skip $tag (done)"; return 0; fi
  gpu_wait; say "train-seg $tag"; mg train-seg "$@" --tag "$tag"
}
link() {  # link <target> <name>
  [ -e "$2" ] && return 0
  if command -v cygpath >/dev/null 2>&1; then
    cmd //c mklink //J "$(cygpath -w "$2")" "$(cygpath -w "$1")"
  else
    ln -s "$1" "$2"
  fi
}

stage_data() {
  if [ -n "${SHARED_DATA:-}" ]; then
    link "$SHARED_DATA/chips" data/chips
    link "$SHARED_DATA/processed" data/processed
  else
    say "extract (points)"; mg extract --workers "$EE_WORKERS"
    say "chips";            mg chips --workers "$EE_WORKERS"
  fi
  say "Baja north test chips"   # configs/baja_test.yaml writes to data/test (relative)
  mg --config "$REPO/configs/baja_test.yaml" chips --workers "$EE_WORKERS"
}

# README 2.1 / results README 1: LORO over the 4 original regions
stage_loro() {
  gpu_wait; say "bench: dilated FCN (630 m), seeds 0-2"
  mg bench --models fcn --seeds 0 1 2 --regions $R4
  gpu_wait; say "bench: per-pixel FCN (10 m, width 184 = matched parameters), seeds 0-2"
  mg bench --models fcn --seeds 0 1 2 --regions $R4 --fcn-dilations 0,0,0,0,0 --fcn-width 184
  seg loro --protocol loro --regions $R4                     # SegFormer-B0, seed 42 (config seed)
  if [ ! -f $MC/pixel_logreg/summary.csv ]; then
    say "compare-pixel: kNN, logreg, MLP (seed 0)"; mg compare-pixel --regions $R4
  fi
  for s in 1 2; do
    [ -f $MC/pixel_mlp_s$s/summary.csv ] || { say "compare-pixel mlp seed $s"; mg compare-pixel --regions $R4 --models mlp --seed $s; }
  done
}

# README 2.1 pooled column / results README 4: pooled, 10 regions (no mexico_pacific), seeds 0-2
stage_pooled() {
  for s in 0 1 2; do
    seg pooled_fcn_rf1_no_mexpac_s$s --protocol pooled --model fcn --fcn-dilations 0,0,0,0,0 \
        --fcn-width 184 --seed $s --regions $R10
    seg pooled_mlp_h128-64_bn_do0.1_no_mexpac_s$s --protocol pooled --model mlp --mlp-hidden 128,64 \
        --mlp-norm --mlp-dropout 0.1 --seed $s --regions $R10
    seg pooled_mlp_h128-64_no_mexpac_s$s --protocol pooled --model mlp --mlp-hidden 128,64 \
        --seed $s --regions $R10
    [ -f $MC/pooled_pixel_logreg_no_mexpac_s$s/summary.csv ] || \
      mg compare-pixel --protocol pooled --models logreg --seed $s --regions $R10 --tag no_mexpac
    [ -f $MC/pooled_pixel_logreg_s$s/summary.csv ] || \
      mg compare-pixel --protocol pooled --models logreg --seed $s       # all 11 regions
  done
  # all 11 regions: the frozen label model of the "regularized-MLP maps as targets" change run
  seg pooled_mlp_h128-64_bn_do0.1_s0 --protocol pooled --model mlp --mlp-hidden 128,64 --mlp-norm \
      --mlp-dropout 0.1 --seed 0
}

# README 2.3 / results README 3: Baja north, never seen in training
stage_unseen() {
  gpu_wait; say "eval-seg on Baja north"
  rm -f results/generalization/baja_north.csv
  mg eval-seg --chips data/test/chips --runs $MC/pooled_*_no_mexpac_s[0-9]
  for s in 0 1 2; do
    say "compare-pixel --test-chips, seed $s"
    mg compare-pixel --test-chips data/test/chips --regions $R10 --models logreg mlp --seed $s
  done
}

# README 2.2 / results README 2: receptive field. The committed numbers are a W&B export of runs
# trained on another machine (results/receptive_field/rf_runs.csv); these are the same settings.
stage_rf() { stage_rf_matched; stage_rf_sweep; "$PY" "$HERE/rf_table.py"; }
stage_rf_matched() {
  seg loro_fcn_pc      --protocol loro --model fcn --regions $R4                       # 630 m, seed 42
  seg loro_fcn_rf1_all --protocol loro --model fcn --fcn-dilations 0,0,0,0,0 --fcn-width 184 --regions $R4
}
# Mekong held out, 9 training regions (the committed sweep trained on 2,700 chips).
# SWEEP_TRAIN: the nine training regions. The original sweep used jamaica mahakam matang
# mexico_pacific niger_delta papua para rufiji sundarbans (chip_indexes_original/README.md).
stage_rf_sweep() {
  local RS="mekong ${SWEEP_TRAIN:-everglades jamaica mahakam matang niger_delta papua para rufiji sundarbans}"
  seg rf_sweep_10m   --protocol loro --model fcn --holdout mekong --regions $RS --fcn-dilations 0,0,0,0,0 --fcn-width 184
  seg rf_sweep_110m  --protocol loro --model fcn --holdout mekong --regions $RS --fcn-dilations 1,1,1,1,1
  seg rf_sweep_310m  --protocol loro --model fcn --holdout mekong --regions $RS --fcn-dilations 1,2,4,4,4
  seg rf_sweep_630m  --protocol loro --model fcn --holdout mekong --regions $RS --fcn-dilations 1,2,4,8,16
  seg rf_sweep_1270m --protocol loro --model fcn --holdout mekong --regions $RS --fcn-dilations 1,2,8,20,32
}

# results README 2, third bullet: regularized MLP + mean-pooled neighbourhoods
stage_context() {
  gpu_wait; say "context sweep"
  py "$REPO/scripts/context_sweep.py"
}

# results README 5: side probes (CPU)
stage_probes() {
  if [ ! -f data/pxsample/sundarbans.npz ]; then
    for r in $R4; do py "$REPO/scripts/sample_pixels.py" data/chips data/pxsample $r 0.04; done
  fi
  mkdir -p results/calibration
  say "calibration probe"; py "$REPO/scripts/calibration_probe.py"
  say "kNN k sweep";       py "$REPO/scripts/knn_k_sweep.py"
  if [ -d data/processed ]; then say "point diagnostics"; mg diagnose; fi
}

# Lead (leads/2026-12-16-jamaica-logreg.md): held-out Jamaica logreg, 3 vs 10 training regions
stage_lead_jamaica() {
  for s in 0 1 2; do
    say "Jamaica held out, logreg, trained on the 3 other original regions, seed $s"
    mg compare-pixel --models logreg --holdout jamaica --regions $R4 --seed $s --out results/lead_jamaica_logreg/train3
    say "Jamaica held out, logreg, trained on the 10 other regions, seed $s"
    mg compare-pixel --models logreg --holdout jamaica --seed $s --out results/lead_jamaica_logreg/train10
  done
}

# Rerun on the original October chips: see rerun_original.sh, which sets WORKDIR and calls this
stage_orig_core() {
  stage_loro
  for s in 0 1 2; do
    seg pooled_fcn_rf1_no_mexpac_s$s --protocol pooled --model fcn --fcn-dilations 0,0,0,0,0 \
        --fcn-width 184 --seed $s --regions $R10
    seg pooled_mlp_h128-64_bn_do0.1_no_mexpac_s$s --protocol pooled --model mlp --mlp-hidden 128,64 \
        --mlp-norm --mlp-dropout 0.1 --seed $s --regions $R10
    [ -f $MC/pooled_pixel_logreg_no_mexpac_s$s/summary.csv ] || \
      mg compare-pixel --protocol pooled --models logreg --seed $s --regions $R10 --tag no_mexpac
  done
  stage_unseen
}

stage_temporal() {
  say "temporal chips (2017-2025)"; mg temporal-chips --workers "$EE_WORKERS"
}

# chg <folder> <change args...>
chg() {
  local tag="$1"; shift
  if [ -f "results/change/$tag/change.json" ]; then echo "skip $tag (done)"; return 0; fi
  gpu_wait; say "change $tag"; mg change "$@"
}

# README 2.4 / results README 6
stage_change() {
  # runs that predate the tide merge and change-AP epoch selection: both switched off to match
  local OLD="--no-merge-tide --select mangrove_iou"
  chg change_k1_s0 --history 1 $OLD                          # GMW labels, forecast 2020
  chg change_k2_s0 --history 2 $OLD
  chg change_k1_gmwonly_s0 --history 1 --no-pseudo --tag gmwonly $OLD
  chg change_k2_gmwonly_s0 --history 2 --no-pseudo --tag gmwonly $OLD
  for k in 1 2 3; do chg change_clf_k${k}_s0 --labels classifier --history $k $OLD; done
  chg change_model_k2_y2025_s0 --labels model --history 2 $OLD \
      --label-run $MC/pooled_mlp_h128-64_bn_do0.1_s0
  # robustness: logreg maps as targets, tide merged, 3 seeds x 3 forecast years.
  # 2025 / seed 0 is also the shipped model (README section 6).
  chg change_logreg_k2_y2025_s0 --labels logreg --history 2 --save-bundle models/change_logreg_k2.pt
  for y in 2023 2024 2025; do for s in 0 1 2; do
    chg change_logreg_k2_y${y}_s$s --labels logreg --history 2 --test-year $y --seed $s
  done; done
}

stage_sweep() {
  gpu_wait; say "change training-variant sweep"
  py "$REPO/scripts/change_sweep.py"
}

# README 2.5: partner report, with the bundle rebuilt in stage_change and with the shipped bundle
stage_report() {
  gpu_wait
  say "change-report, rebuilt bundle"
  rm -rf data/temporal/_report      # the cache is keyed on the chip list, not on the bundle
  mg change-report --bundle models/change_logreg_k2.pt --out results/change_report
  mkdir -p data/_report_rebuilt && cp data/temporal/_report/*.npz data/_report_rebuilt/
  say "change-report, shipped bundle"
  rm -rf data/temporal/_report
  mg change-report --bundle "$REPO/models/change_logreg_k2.pt" --out results/change_report_shipped
}

# README 2.5 storm check (Sentinel-2, Earth Engine). Reads the report cache left by stage_report
# (shipped bundle) and writes results/change_report/storm_*.csv.
stage_storm() {
  mkdir -p configs && cp "$REPO/configs/default.yaml" configs/   # the storm scripts read this relative path
  say "storm check"; py "$REPO/scripts/storm_check.py"
  say "storm damage by confidence"; py "$REPO/scripts/storm_damage_by_confidence.py"
}

stage_plots() { say "figures"; mg plots; }
stage_collect() { say "summary + comparison"; (cd "$HERE" && "$PY" collect.py); }

ALL="data loro pooled unseen rf context probes temporal change sweep report storm plots collect"
for st in ${@:-$ALL}; do
  "stage_$st" 2>&1 | tee -a "logs/$st.log"
done
