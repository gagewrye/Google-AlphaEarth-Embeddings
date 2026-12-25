#!/bin/bash
# Round twelve (2026-12-24): agent-labelled tiles of partner Zones 191-193 as training data (data/agentz, 384 tiles).
# Fused ResNet18, AlphaEarth bottleneck, input dropout 0.3, split within8_r8, seeds 0-2.
#   z0.15-ag0.3          15% of crops from the Zone 189 hand relabel, 30% from the agent tiles, 55% drone
#   z0.15-ag0.3 fine0.5  the same plus a second head on the 17 agent fine codes (cross-entropy weight 0.5)
# Scored on: the drone test chunks (train8), the Zone 189 held-out blocks (eval_zone), the Zone 190 agent tiles
# (eval_agent; never trained on). Compared with the round-eleven zone189=0.3 runs and the drone-only runs.
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-python}        # set PY to another interpreter if needed
for seed in 0 1 2; do
  for fine in 0.5 0; do
    $PY -m fusion.train8 --split within8_r8 --arm drone_ae --aux-dropout 0.3 --seed $seed --ext zone189=0.15,agent=0.3 --fine $fine \
        --out-sub agent_r12/runs --wandb-group wp9_agent \
        --note "Agent-labelled tiles of partner Zones 191-193 as training data; Zone 190 agent tiles and two Zone 189 blocks held out for scoring." >> logs/agent/train.log 2>&1
  done
done
B=resnet18_8class_drone_ae_bottleneck_drop0.3
$PY -m fusion.eval_agent results/agent_r12/runs/*.json results/zone_r11/runs/${B}_extz1890.3_within8_r8_s[012].json results/runs8_r8/${B}_within8_r8_s[012].json --out-sub agent_r12/eval_agent >> logs/agent/eval.log 2>&1
$PY -m fusion.eval_zone results/agent_r12/runs/*.json --out-sub agent_r12/eval_zone >> logs/agent/eval.log 2>&1
echo "queue agent done" >> logs/agent/eval.log
