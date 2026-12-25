#!/bin/bash
# Round twelve c (2026-12-24): mangrove from the partner boxes in the agent tiles (data/agentz_mbox: tree inside a
# partner mangrove box -> mangrove). Fused ResNet18, AlphaEarth bottleneck, input dropout 0.3, split within8_r8, seeds 0-2.
#   z0.15-agm0.3    tree outside the boxes is other tree
#   z0.15-agmt0.3   tree outside the boxes trained as "mangrove or other tree"
# Scored as round twelve, plus eval_agent --mbox: Zone 190 tiles with box mangrove as a class (never trained on), also for
# the zone189=0.3 and agent_t runs.
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-python}        # set PY to another interpreter if needed
for seed in 0 1 2; do
  for src in agent_m agent_mt; do
    $PY -m fusion.train8 --split within8_r8 --arm drone_ae --aux-dropout 0.3 --seed $seed --ext zone189=0.15,$src=0.3 \
        --out-sub agent_r12/runs --wandb-group wp9_agent \
        --note "Agent tiles with tree inside the partner mangrove boxes set to mangrove ($src). Zone 190 agent tiles and two Zone 189 blocks held out for scoring." >> logs/agent/train.log 2>&1
  done
done
$PY -m fusion.eval_agent results/agent_r12/runs/*agm*.json --out-sub agent_r12/eval_agent >> logs/agent/eval.log 2>&1
$PY -m fusion.eval_zone results/agent_r12/runs/*agm*.json --out-sub agent_r12/eval_zone >> logs/agent/eval.log 2>&1
$PY -m fusion.eval_agent results/agent_r12/runs/*agm*.json results/agent_r12/runs/*agt0.3*.json results/zone_r11/runs/*_extz1890.3_*.json --mbox --out-sub agent_r12/eval_agent_mbox >> logs/agent/eval.log 2>&1
$PY -m fusion.report_agent _c >> logs/agent/eval.log 2>&1
echo "queue agent c done" >> logs/agent/eval.log
