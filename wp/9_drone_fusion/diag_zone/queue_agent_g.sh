#!/bin/bash
# Round twelve g (2026-12-24): after round f (0.3 m drone copies gave the best drone and Zone 190 scores, OpenEarthMap the
# best Zone 189 score, a larger drone share did not help), keep the partner shares of the best recipe and add the copies:
#   a) zone189 0.15, agent_m 0.30, drone03 0.15 (drone 40%)
#   b) zone189 0.15, agent_m 0.30, drone03 0.10, oem 0.10 (drone 35%)
# Seeds 0-2, fused ResNet18 (AlphaEarth bottleneck, input dropout 0.3), split within8_r8. Scored as round f.
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-python}        # set PY to another interpreter if needed
for ext in zone189=0.15,agent_m=0.3,drone03=0.15 zone189=0.15,agent_m=0.3,drone03=0.1,oem=0.1; do for seed in 0 1 2; do
  $PY -m fusion.train8 --split within8_r8 --arm drone_ae --aux-dropout 0.3 --seed $seed --ext $ext \
      --out-sub agent_r12f/runs --wandb-group wp9_agent \
      --note "Box-mangrove recipe plus 0.3 m drone copies (and OpenEarthMap). Zone 190 agent tiles and two Zone 189 blocks held out for scoring." >> logs/agent/train.log 2>&1
done; done
$PY -m fusion.eval_zone results/agent_r12f/runs/*agm0.3*.json --out-sub agent_r12f/eval_zone >> logs/agent/eval.log 2>&1
$PY -m fusion.eval_agent results/agent_r12f/runs/*agm0.3*.json --v2 --out-sub agent_r12f/eval_agent_v2 >> logs/agent/eval.log 2>&1
echo "queue agent g done" >> logs/agent/eval.log
