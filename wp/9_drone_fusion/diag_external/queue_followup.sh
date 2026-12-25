#!/bin/bash
# Round nine follow-ups, decided after E0-E3 (fused + OpenEarthMap was the leading arm):
#   more seeds for the close comparison E0 vs E2 (fused), OEM share 0.5 and 0.125, and OEM with agriculture ignored.
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-python}        # set PY to another interpreter if needed
GROUP=wp9_external_data
mkdir -p logs/ext
fused() {  # $1 ext spec ("" = none), $2 seeds, $3 log tag, $4 note
  for seed in $2; do
    if [ -n "$1" ]; then e="--ext $1"; else e=""; fi
    $PY -m fusion.train8 --split within8_r8 --arm drone_ae --aux-dropout 0.3 --seed $seed $e --out-sub ext_r9/runs \
        --wandb-group $GROUP --note "$4" >> logs/ext/train_$3.log 2>&1
    $PY -m fusion.eval_external results/ext_r9/runs/*.json --out-sub ext_r9/eval >> logs/ext/eval.log 2>&1
  done
}
fused "" "3 4" e0more "E0 extra seeds: the 20 hand-labelled chunks only (baseline for the external-data tests), seeds 3-4 to firm up a close comparison."
fused "oem=0.25" "3 4" e2more "E2 extra seeds: OpenEarthMap at 25% of crops (native 0.25-0.5 m), seeds 3-4 to firm up a close comparison with E0."
fused "oem=0.5" "0 1 2" e2s50 "E2 share test: OpenEarthMap at 50% of crops instead of 25%; same step count, so half the drone crops."
fused "oem=0.125" "0 1 2" e2s12 "E2 share test: OpenEarthMap at 12.5% of crops instead of 25%; same step count."
fused "oem_noagri=0.25" "0 1 2" e2na "E2 mapping test: OpenEarthMap at 25% with 'agriculture land' ignored instead of low vegetation."
echo "queue followup done" >> logs/ext/eval.log
