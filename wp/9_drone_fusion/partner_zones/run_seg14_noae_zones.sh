#!/bin/bash
# Image-only twin of run_seg14_zones.sh, for with / without AlphaEarth comparisons: the mean of six networks trained on the
# same recipe and labels as the delivered model but with no embedding input: SegFormer-B2 (seeds 0-2) and the ResNet18
# U-Net (seeds 0-2). Raw model output. Output: <zones_dir>/pairs_seg14_noae/_model/Zone_<n>.tif (+ confidence).
#   ZONES_DIR=/path/to/partner_zones bash partner_zones/run_seg14_noae_zones.sh
HERE="$(cd "$(dirname "$0")" && pwd)"
PY=${PY:-python}
cd "${ZONES_DIR:?set ZONES_DIR to the partner zones folder (zones_dir of config.local.yaml)}" || exit 1
SEG='seg_r14/runs/segformer_8class_drone_lr6e-05_b8_extz1890.15-ag42m0.3-d030.15_within8_r8_s{}'
RES='seg_r14/runs/resnet18_8class_drone_extz1890.15-ag42m0.3-d030.15_within8_r8_s{}'
mkdir -p pairs_seg14_noae/_model
for z in 190 189 191 192 193; do
  [ -f pairs_seg14_noae/_model/Zone_$z.tif ] && continue
  $PY -I "$HERE/predict_ae.py" mosaics/Zone_$z.tif ae/Zone_${z}_ae2024.tif pairs_seg14_noae/_model/Zone_$z.tif --full --models seg_res_image_only --run "$SEG" "$RES" --split within8_r8 --up 1 2>&1 | tail -2
done
