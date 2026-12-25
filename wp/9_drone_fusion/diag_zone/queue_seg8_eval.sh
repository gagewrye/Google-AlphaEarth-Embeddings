#!/bin/bash
# Scores every run file of results/seg_r14/runs that has no score yet (the scorers skip finished ones) on the Zone 189 blocks
# and the three versions of the Zone 190 tiles, as in queue_agent_h.sh.
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-python}        # set PY to another interpreter if needed
R=results/seg_r14/runs/*.json
$PY -m fusion.eval_zone $R --out-sub seg_r14/eval_zone >> logs/seg8/eval.log 2>&1
$PY -m fusion.eval_agent $R --v2 --out-sub seg_r14/eval_agent_v2 >> logs/seg8/eval.log 2>&1
for sub in agentz_v42 agentz_both; do
  $PY -m fusion.eval_agent $R --sub $sub --out-sub seg_r14/eval_$sub >> logs/seg8/eval.log 2>&1
done
echo "queue seg8 eval done" >> logs/seg8/eval.log
