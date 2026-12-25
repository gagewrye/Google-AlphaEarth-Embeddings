#!/bin/bash
# Round twelve e (2026-12-24): tell the model the image resolution. The best recipe (zone189=0.15, agent_m=0.3, input
# dropout 0.3) plus --gsd: log2(metres per pixel / 0.1) as one more channel at the fusion point (drone 0.1 m, partner
# crops 0.3 m). Second arm adds --gsd-aug 0.5: half the batches shrunk by a random factor 1-2, so the input is not just
# a two-valued source flag. Seeds 0-2. Scored on the drone test chunks, Zone 189 blocks and the Zone 190 consensus tiles.
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-python}        # set PY to another interpreter if needed
for aug in 0 0.5; do for seed in 0 1 2; do
  $PY -m fusion.train8 --split within8_r8 --arm drone_ae --aux-dropout 0.3 --seed $seed --ext zone189=0.15,agent_m=0.3 --gsd --gsd-aug $aug \
      --out-sub agent_r12/runs --wandb-group wp9_agent \
      --note "Resolution-input test on the box-mangrove recipe. Zone 190 agent tiles and two Zone 189 blocks held out for scoring." >> logs/agent/train.log 2>&1
done; done
$PY -m fusion.eval_zone results/agent_r12/runs/*_gsd*.json --out-sub agent_r12/eval_zone >> logs/agent/eval.log 2>&1
$PY -m fusion.eval_agent results/agent_r12/runs/*_gsd*.json --v2 --out-sub agent_r12/eval_agent_v2 >> logs/agent/eval.log 2>&1
$PY -m fusion.report_agent _g >> logs/agent/eval.log 2>&1
echo "queue agent e done" >> logs/agent/eval.log
