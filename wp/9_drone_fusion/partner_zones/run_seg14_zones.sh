#!/bin/bash
# Full 8-class maps of the five partner zones from the round-fourteen model: the mean of six networks trained on the
# round-thirteen recipe (guideline 4.2 agent labels): SegFormer-B2 with AlphaEarth as input channels (seeds 0-2) and the
# fused ResNet18 U-Net (seeds 0-2). Chosen on the held-out scores of fusion.eval_ens (results/seg_r14/ens).
# Raw model output. Output: <zones_dir>/pairs_seg14/_model/Zone_<n>.tif (+ confidence). Finished zones are skipped.
#   ZONES_DIR=/path/to/partner_zones bash partner_zones/run_seg14_zones.sh
HERE="$(cd "$(dirname "$0")" && pwd)"
PY=${PY:-python}
cd "${ZONES_DIR:?set ZONES_DIR to the partner zones folder (zones_dir of config.local.yaml)}" || exit 1
SEG='seg_r14/runs/segformer_8class_drone_ae_early_drop0.3_lr6e-05_b8_extz1890.15-ag42m0.3-d030.15_within8_r8_s{}'
RES='agent_r13/runs/resnet18_8class_drone_ae_bottleneck_drop0.3_extz1890.15-ag42m0.3-d030.15_within8_r8_s{}'
mkdir -p pairs_seg14/_model
for z in 189 190 191 192 193; do
  [ -f pairs_seg14/_model/Zone_$z.tif ] && continue
  $PY -I "$HERE/predict_ae.py" mosaics/Zone_$z.tif ae/Zone_${z}_ae2024.tif pairs_seg14/_model/Zone_$z.tif --full --models seg_res --run "$SEG" "$RES" --split within8_r8 --up 1 2>&1 | tail -2
done
