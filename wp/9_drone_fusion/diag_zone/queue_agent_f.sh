#!/bin/bash
# Round twelve f (2026-12-24): mixing shares and public data on top of the box-mangrove agent tiles (agent_m).
# Every agent mix so far lowered building IoU on the drone test chunks (0.556 -> 0.47). Three mixes, seeds 0-2, fused
# ResNet18 (AlphaEarth bottleneck, input dropout 0.3), split within8_r8:
#   a) drone 70%: zone189 0.10, agent_m 0.20
#   b) a + OpenEarthMap 0.15 (external building labels; drone 55%)
#   c) a + drone chunks at 0.3 m 0.15 (scale copies; drone 55%)
# Waits for queue e. Scored on the drone test chunks, Zone 189 blocks and the Zone 190 consensus tiles.
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-python}        # set PY to another interpreter if needed
until grep -q "queue agent e done" logs/agent/eval.log; do sleep 60; done
for ext in zone189=0.1,agent_m=0.2 zone189=0.1,agent_m=0.2,oem=0.15 zone189=0.1,agent_m=0.2,drone03=0.15; do for seed in 0 1 2; do
  $PY -m fusion.train8 --split within8_r8 --arm drone_ae --aux-dropout 0.3 --seed $seed --ext $ext \
      --out-sub agent_r12f/runs --wandb-group wp9_agent \
      --note "Mixing-share test on the box-mangrove recipe (drone share 70%, with and without OpenEarthMap or 0.3 m drone copies). Zone 190 agent tiles and two Zone 189 blocks held out for scoring." >> logs/agent/train.log 2>&1
done; done
$PY -m fusion.eval_zone results/agent_r12f/runs/*.json --out-sub agent_r12f/eval_zone >> logs/agent/eval.log 2>&1
$PY -m fusion.eval_agent results/agent_r12f/runs/*.json --v2 --out-sub agent_r12f/eval_agent_v2 >> logs/agent/eval.log 2>&1
echo "queue agent f done" >> logs/agent/eval.log
