#!/bin/bash
# Round nine (external data), E0-E3: one training process at a time on the shared GPU, each run scored right after.
# bash diag_external/queue_e0_e3.sh  (from wp/9_drone_fusion)
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-python}        # set PY to another interpreter if needed
GROUP=wp9_external_data
mkdir -p logs/ext

# E0: score the existing checkpoints (no retraining) on the 0.3 m proxy and the external hold-outs
$PY -m fusion.eval_external results/runs8_r8/resnet18_8class_drone_within8_r8_s{0,1,2}.json \
    results/runs8_r8/resnet18_8class_drone_ae_bottleneck_drop0.3_within8_r8_s{0,1,2}.json --out-sub ext_r9/eval >> logs/ext/eval.log 2>&1

run() {  # $1 ext spec, $2 tag, $3 note
  for seed in 0 1 2; do
    for model in drone fused; do
      if [ $model = drone ]; then args="--arm drone"; else args="--arm drone_ae --aux-dropout 0.3"; fi
      $PY -m fusion.train8 --split within8_r8 $args --seed $seed --ext "$1" --out-sub ext_r9/runs --wandb-group $GROUP \
          --note "$3" >> logs/ext/train_$2.log 2>&1
      $PY -m fusion.eval_external results/ext_r9/runs/*.json --out-sub ext_r9/eval >> logs/ext/eval.log 2>&1   # scores runs not yet scored
    done
  done
}
run "floodnet=0.25" e1 "E1: does adding the FloodNet subset (25% of crops, 0.1 m) to the 20 hand-labelled chunks help? Same step count as E0."
run "oem=0.25" e2 "E2: does adding OpenEarthMap (25% of crops, native 0.25-0.5 m) to the 20 hand-labelled chunks help? Same step count as E0."
run "floodnet=0.125,oem=0.125" e3 "E3: does adding FloodNet (12.5% of crops) and OpenEarthMap (12.5%) to the 20 hand-labelled chunks help? Same step count as E0."
echo queue done >> logs/ext/eval.log
