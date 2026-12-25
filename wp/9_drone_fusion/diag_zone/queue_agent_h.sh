#!/bin/bash
# Round thirteen (2026-12-24): the best recipe of round twelve g with the agent tiles replaced by the guideline 4.2 production
# relabel (data/agentz_v42, source agent_m42): zone189 0.15, agent_m42 0.30, drone03 0.15 (drone 40%).
# Seeds 0-2, fused ResNet18 (AlphaEarth bottleneck, input dropout 0.3), split within8_r8. The round g runs (agent_m, guideline
# 3.3 labels) are the reference. Both are scored on the drone test, the Zone 189 blocks and three versions of the Zone 190
# tiles: the 3.3 consensus labels (agentz_v2), the 4.2 labels (agentz_v42), and the pixels where the two agree (agentz_both).
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-python}        # set PY to another interpreter if needed
for seed in 0 1 2; do
  $PY -m fusion.train8 --split within8_r8 --arm drone_ae --aux-dropout 0.3 --seed $seed --ext zone189=0.15,agent_m42=0.3,drone03=0.15 \
      --out-sub agent_r13/runs --wandb-group wp9_agent \
      --note "Round 13: best recipe of round 12 g with the partner agent tiles replaced by the guideline 4.2 production relabel (bushes count as tree, marsh and bare rules of 4.2). Zone 190 tiles and two Zone 189 blocks held out for scoring; compared with the 3.3-label model." >> logs/agent/train.log 2>&1
done
NEW=results/agent_r13/runs/*ag42m0.3*.json; OLD=results/agent_r12f/runs/*extz1890.15-agm0.3-d030.15_within8_r8_s*.json
$PY -m fusion.eval_zone $NEW --out-sub agent_r13/eval_zone >> logs/agent/eval.log 2>&1
$PY -m fusion.eval_agent $NEW --v2 --out-sub agent_r13/eval_agent_v2 >> logs/agent/eval.log 2>&1
for sub in agentz_v42 agentz_both; do
  $PY -m fusion.eval_agent $NEW $OLD --sub $sub --out-sub agent_r13/eval_$sub >> logs/agent/eval.log 2>&1
done
echo "queue agent h done" >> logs/agent/eval.log
