#!/usr/bin/env bash
# WP3 drone-label validation, end to end. Run from the repo root on the machine that holds the
# drone data. Paths come from wp/3_drone/config.yaml; override with the flags shown.
#   LABELS=/path/to/0_1m_relabelled KEY=/path/to/LABEL_KEY.txt CHIPS=/path/to/data/chips bash wp/3_drone/run_all.sh
set -euo pipefail
PY="${PY:-python}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT/wp/3_drone"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"   # on Windows Git Bash use ';' via PYTHONPATH=... before the call
L=${LABELS:+--labels-dir "$LABELS"}
$PY -m drone_val.inventory $L ${KEY:+--label-key "$KEY"}   # 1. value counts vs LABEL_KEY.txt, one file per chunk
$PY -m drone_val.aggregate $L                              # 2. fractional cover on the UTM 10 m grid
$PY -m drone_val.fetch_ee --workers 3                      # 3. embeddings + label-source layers per chunk
$PY -m drone_val.train_models ${CHIPS:+--chips-dir "$CHIPS"}   # 4. logreg / MLP / kNN, held-out and pooled, seeds 0-2
$PY -m drone_val.score                                     # 5. all tables in results/
$PY -m drone_val.greenness $L                              # lead: label vs drone disagreement, checked on the imagery
