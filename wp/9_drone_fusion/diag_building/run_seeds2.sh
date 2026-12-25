#!/bin/bash
# Building-IoU diagnostic queue 2 (W&B group wp9_building_diag). within8_old9 = the original 9 training chunks
# (within8 now resolves to 20 chunks because chunks8.json grew); within8_r8b = within8_r8 under a new name.
cd "$(dirname "$0")/.." || exit 1
export WANDB_ENTITY=gagepersonal
PY=${PY:-python}        # set PY to another interpreter if needed
NOTE="Building-IoU diagnostic (Dec 20): extra seed / rerun to measure how often the building class collapses to zero predictions; not a paper result."
T="$PY -I diag_building/run_train8.py --config diag_building/config_diag.yaml --out-sub runs"
$T --split within8_r8b --arm drone_ae --seed 1 --note "$NOTE rerun of seed 1 (reproducibility)."
$T --split within8_old9 --arm drone_ae --seed 1 --note "$NOTE rerun of seed 1 on the 9 old chunks (reproducibility)."
for s in 4 5 6 7; do $T --split within8_r8 --arm drone_ae --seed $s --note "$NOTE"; done
for s in 3 4 5 6 7; do $T --split within8_old9 --arm drone_ae --seed $s --note "$NOTE"; done
for s in 3 4 5; do $T --split within8_r8 --arm drone --seed $s --note "$NOTE"; done
echo QUEUE_DONE
