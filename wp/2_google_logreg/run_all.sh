#!/usr/bin/env bash
# WP2 end to end. Run from wp/2_google_logreg/ with the team interpreter:
#   PY=/a/anaconda3/envs/gee/python.exe bash run_all.sh
# Steps 1-3 need the network (Zenodo, arXiv, Earth Engine); steps 4-5 run offline on CPU.
set -euo pipefail
PY=${PY:-python}
UA="Mozilla/5.0"
COMMIT=${COMMIT:-$(git rev-parse --short HEAD)}
RESULTS=${RESULTS:-results}   # set RESULTS=results_rerun to rerun without touching results/
JOBS=${JOBS:-3}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$RESULTS"

# 1. Evaluation datasets (Zenodo 10.5281/zenodo.16585402), kept out of git under data/.
D=data/zenodo_16585402
if [ ! -d "$D/extracted/evaluation" ]; then
  mkdir -p "$D/extracted"
  curl -sL -A "$UA" -o "$D/evaluation.zip" "https://zenodo.org/records/16585402/files/evaluation.zip?download=1"
  echo "dabf937b8b404ce399afc19fb041dcc4  $D/evaluation.zip" | md5sum -c -
  unzip -q -o "$D/evaluation.zip" -d "$D/extracted"
fi

# 2. Google's reported numbers, measured from the paper's result figures (max trial only).
F=data/paper_figures
mkdir -p "$F"
for f in classification_aef regression-r2_aef changedetection_aef regression-mae_aef; do
  [ -f "$F/$f.png" ] || curl -sL -A "$UA" -o "$F/$f.png" "https://arxiv.org/html/2507.22291v2/figures/supplement/$f.png"
done
"$PY" -m aef_eval.read_figures --figdir "$F" --out google_reported_figures.csv

# 3. AlphaEarth annual embeddings at every point and year (3 workers, cached per batch).
"$PY" -m aef_eval.sample_embeddings --workers 3

# 4. Google's trial groups plus the tuned probe, seeds 0 1 2, logged to W&B.
"$PY" -m aef_eval.run_eval --seeds 0 1 2 --jobs "$JOBS" --commit "$COMMIT" --wandb --out "$RESULTS/per_dataset"

# 5. summary.csv and the comparison tables.
"$PY" -m aef_eval.make_tables --per-dataset "$RESULTS/per_dataset" --out "$RESULTS"

# 6. Checks: C sensitivity with one label per class, and two open protocol details.
"$PY" -m aef_eval.sensitivity --repeats 200 --jobs "$JOBS" --out "$RESULTS/one_label_c_sensitivity.csv"
"$PY" -m aef_eval.repro_checks --out "$RESULTS/repro_checks.csv"
