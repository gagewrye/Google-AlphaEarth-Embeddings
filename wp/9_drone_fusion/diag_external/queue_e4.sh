#!/bin/bash
# Round nine, E4 (scale augmentation, no external data): 25% of crops from the training chunks downsampled to 0.3 m.
# Usage: bash diag_external/queue_e4.sh "<ext spec>" <log tag> "<note>" [seeds]
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-python}        # set PY to another interpreter if needed
GROUP=wp9_external_data
mkdir -p logs/ext
SPEC=${1:-drone03=0.25}
TAG=${2:-e4}
NOTE=${3:-"E4: does scale augmentation help (25% of crops are the 20 training chunks downsampled to 0.3 m, the partner resolution)? No external data; same step count as E0."}
SEEDS=${4:-"0 1 2"}
for seed in $SEEDS; do
  for model in drone fused; do
    if [ $model = drone ]; then args="--arm drone"; else args="--arm drone_ae --aux-dropout 0.3"; fi
    $PY -m fusion.train8 --split within8_r8 $args --seed $seed --ext "$SPEC" --out-sub ext_r9/runs --wandb-group $GROUP \
        --note "$NOTE" >> logs/ext/train_$TAG.log 2>&1
    $PY -m fusion.eval_external results/ext_r9/runs/*.json --out-sub ext_r9/eval >> logs/ext/eval.log 2>&1
  done
done
echo "queue $TAG done" >> logs/ext/eval.log
