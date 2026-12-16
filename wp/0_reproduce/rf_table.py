"""Build results/receptive_field/rf_runs.csv from the local receptive-field runs
(loro_fcn_pc, loro_fcn_rf1_all, rf_sweep_*), in the schema of the committed W&B export.

usage (from wp/0_reproduce/): python rf_table.py [results]
"""
import sys
from pathlib import Path

from repro import rf_table

res = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
df = rf_table(res / "model_comparison")
out = res / "receptive_field" / "rf_runs.csv"
out.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(out, index=False)
print(df.drop(columns=["run_id", "created"]).round(3).to_string(index=False))
print(f"-> {out}")
