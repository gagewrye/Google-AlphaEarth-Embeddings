#!/bin/bash
# Loss comparison (2026-12-21, Gage asked): fused ResNet18, AlphaEarth bottleneck, input dropout 0.3, split within8_r8,
# the 20 hand-labelled chunks only, seeds 0-2. Baseline (default loss) runs exist: results/runs8_r8 or ext_r9/runs.
#   mlm          the ml-mangrove JaccardLoss without the boundary term (what its runs before 2026-12-15 trained, whatever boundary_weight said)
#   mlm_abl0.3   the same with the ActiveBoundaryLoss of ml-mangrove master 33a923b2 at boundary_weight 0.3
#   abl0.3       the default loss with 0.3 of its Jaccard term given to the boundary loss
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-python}        # set PY to another interpreter if needed
for loss in mlm mlm_abl0.3 abl0.3; do
  for seed in 0 1 2; do
    $PY -m fusion.train8 --split within8_r8 --arm drone_ae --aux-dropout 0.3 --seed $seed --loss $loss --out-sub loss_r10/runs \
        --wandb-group wp9_loss --note "Loss comparison against the default CE + Jaccard loss; same data, steps and class weights." >> logs/loss/train_$loss.log 2>&1
  done
done
$PY -m fusion.eval_boundary results/loss_r10/runs/*.json $(ls results/runs8_r8/resnet18_8class_drone_ae_bottleneck_drop0.3_within8_r8_s*.json results/ext_r9/runs/resnet18_8class_drone_ae_bottleneck_drop0.3_within8_r8_s*.json 2>/dev/null) --out-sub loss_r10/boundary >> logs/loss/boundary.log 2>&1
echo "queue loss done" >> logs/loss/boundary.log
