#!/bin/bash
# Building-IoU diagnostic: extra seeds (3-7) to measure how often the building class dies. W&B group wp9_building_diag.
cd "$(dirname "$0")/.." || exit 1
export WANDB_ENTITY=gagepersonal
PY=${PY:-python}        # set PY to another interpreter if needed
NOTE="Building-IoU diagnostic (Dec 20): extra seed to measure how often the building class collapses to zero predictions; not a paper result."
for s in 3 4 5 6 7; do
  for sp in within8_r8 within8; do
    $PY -I diag_building/run_train8.py --config diag_building/config_diag.yaml --split $sp --arm drone_ae --seed $s --out-sub runs --note "$NOTE"
  done
done
for s in 3 4 5; do
  $PY -I diag_building/run_train8.py --config diag_building/config_diag.yaml --split within8_r8 --arm drone --seed $s --out-sub runs --note "$NOTE"
done
echo QUEUE_DONE
