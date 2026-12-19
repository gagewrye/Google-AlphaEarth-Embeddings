#!/usr/bin/env bash
# Lead fcn11 queue. Run from wp/1_baselines with the package venv. Resumable.
set -euo pipefail
PY=${PY:-.venv/Scripts/python.exe}
export PYTHONPATH=".;../../src" OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
$PY -m baselines.lead_fcn11 run --budget-hours ${BUDGET_HOURS:-3.75}
$PY -m baselines.lead_fcn11 report
