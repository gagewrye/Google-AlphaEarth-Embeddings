#!/bin/bash
# Round eleven (2026-12-24): the hand relabel of partner Zone 189 as training data. Fused ResNet18, AlphaEarth bottleneck,
# input dropout 0.3, split within8_r8, seeds 0-2. Two test blocks of the zone are held out (data/zone189/meta.json).
#   z0.3                 30% of crops from the zone, 70% drone
#   oem0.25-d030.25-z    the mixed recipe (OpenEarthMap 25%, 0.3 m drone crops 25%) plus 25% from the zone
# Compared on the held-out blocks with the existing drone-only and mixed-recipe runs (no zone data).
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-python}        # set PY to another interpreter if needed
for ext in zone189=0.3 oem=0.25,drone03=0.25,zone189=0.25; do
  for seed in 0 1 2; do
    $PY -m fusion.train8 --split within8_r8 --arm drone_ae --aux-dropout 0.3 --seed $seed --ext $ext --out-sub zone_r11/runs \
        --wandb-group wp9_zone --note "Partner zone hand relabel as training data; two blocks of the zone held out for scoring." >> logs/zone/train.log 2>&1
  done
done
B=resnet18_8class_drone_ae_bottleneck_drop0.3
$PY -m fusion.eval_zone results/zone_r11/runs/*.json results/runs8_r8/${B}_within8_r8_s[012].json results/ext_r9/runs/${B}_extoem0.25-d030.25_within8_r8_s[012].json --out-sub zone_r11/eval >> logs/zone/eval.log 2>&1
$PY -m fusion.eval_external results/zone_r11/runs/*.json --out-sub zone_r11/proxy --skip oem_val,fn_val >> logs/zone/eval.log 2>&1
echo "queue zone done" >> logs/zone/eval.log
