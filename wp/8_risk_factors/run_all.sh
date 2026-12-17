#!/usr/bin/env bash
# WP8 end to end. Run from the repo root on the machine that holds the drone aggregates.
# Step 1 is the only long one (about 40 minutes of Earth Engine requests, 3 at a time, cached).
set -euo pipefail
export PYTHONPATH="$PWD/wp/8_risk_factors:$PWD/src"      # on Windows Git Bash use ";" as separator
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
cd wp/8_risk_factors
python -m risk.pull            # data/<area>/ and data/drone/ (gitignored)
python -m risk.classifier      # data/logreg_pooled.joblib, results/classifier_check.csv, W&B group wp8
python -m risk.drone_check     # results/drone_*.csv, results/drone_threshold.json (aggregate tables only)
python -m risk.indicators      # results/indicators.csv, events.csv, series/
python -m risk.figures         # results/figures/, storm_table.csv, summary.csv
