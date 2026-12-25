#!/bin/bash
# Round fourteen control (2026-12-24, Gage: "what is the iou of the resnet model without alphaearth"): the ResNet18 U-Net on the
# round-thirteen recipe (within8_r8; zone189 0.15, agent_m42 0.30, drone03 0.15) with the drone image only, seeds 0-2, default
# ResNet settings (lr 1e-4, batch 16). Run files go to results/seg_r14/runs so report_seg8 lists them beside the SegFormer rows.
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-python}        # set PY to another interpreter if needed
for seed in 0 1 2; do
  $PY -m fusion.train8 --split within8_r8 --arm drone --seed $seed --ext zone189=0.15,agent_m42=0.3,drone03=0.15 --out-sub seg_r14/runs --wandb-group wp9_agent \
      --note "Round 14 control: ResNet18 U-Net without AlphaEarth on the round-13 recipe (guideline 4.2 agent labels), to compare with the fused ResNet18 and the SegFormer runs." >> logs/seg8/train.log 2>&1
done
bash diag_zone/queue_seg8_eval.sh
