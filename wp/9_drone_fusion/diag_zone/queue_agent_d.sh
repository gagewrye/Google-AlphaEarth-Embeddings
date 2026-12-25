#!/bin/bash
# Round twelve d (2026-12-24): fine-code head on the guideline version 4 codes (13 codes, data/agentz_v2: SHRUB, SAVANNA,
# PAST -> GRASS; MUD, CLEAR, YARD, ROCK -> BARE), with box mangrove and tree outside the boxes as other tree (as agent_m).
# Fused ResNet18, AlphaEarth bottleneck, input dropout 0.3, split within8_r8, seeds 0-2.
# Scored as before plus eval_agent --v2: Zone 190 consensus test patches (two labellers agree), box mangrove, version 4 codes.
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-python}        # set PY to another interpreter if needed
for seed in 0 1 2; do
  $PY -m fusion.train8 --split within8_r8 --arm drone_ae --aux-dropout 0.3 --seed $seed --ext zone189=0.15,agent_m2=0.3 --fine 0.5 \
      --out-sub agent_r12/runs --wandb-group wp9_agent \
      --note "Fine-code head on the merged guideline version 4 codes; box mangrove. Zone 190 agent tiles and two Zone 189 blocks held out for scoring." >> logs/agent/train.log 2>&1
done
$PY -m fusion.eval_zone results/agent_r12/runs/*agm2*.json --out-sub agent_r12/eval_zone >> logs/agent/eval.log 2>&1
$PY -m fusion.eval_agent results/agent_r12/runs/*agm*.json results/zone_r11/runs/*_extz1890.3_*.json --v2 --out-sub agent_r12/eval_agent_v2 >> logs/agent/eval.log 2>&1
$PY -m fusion.report_agent _e >> logs/agent/eval.log 2>&1
echo "queue agent d done" >> logs/agent/eval.log
