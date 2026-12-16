"""Collect the regenerated results into the team summary and the README comparison.

  results/summary.csv      one row per model, seed, split, region and metric (team columns)
  results/comparison.csv   one row per README number: README text, the value recomputed from the
                           committed CSVs under <repo>/results, the regenerated value, the gaps
  results/comparison.md    the same as a table, grouped by status

usage (from wp/0_reproduce/): python collect.py [--committed ../../results] [--regenerated results]
"""
import argparse
import datetime
import subprocess
from pathlib import Path

import pandas as pd

from repro import compare, summary_rows

ap = argparse.ArgumentParser()
ap.add_argument("--committed", default=str(Path(__file__).resolve().parents[2] / "results"))
ap.add_argument("--regenerated", default="results")
ap.add_argument("--date", default=datetime.date.today().isoformat())
a = ap.parse_args()

repo = Path(__file__).resolve().parents[2]
commit = subprocess.run(["git", "-C", str(repo), "merge-base", "HEAD", "origin/change-sweep-results"],
                        capture_output=True, text=True).stdout.strip()[:7] or "unknown"
out = Path(a.regenerated)
s = summary_rows(a.regenerated, commit, a.date)
s.to_csv(out / "summary.csv", index=False)
print(f"{len(s)} rows -> {out / 'summary.csv'}")

c = compare(a.committed, a.regenerated)
c.to_csv(out / "comparison.csv", index=False)
f = lambda v: "" if pd.isna(v) else f"{v:.3f}" if abs(v) < 10 else f"{v:,.1f}"
g = lambda v: "" if pd.isna(v) else f"{v:+.3f}"
lines = ["| id | README | committed CSV | regenerated | regenerated - README | status | quoted in |",
         "|---|---|---|---|---|---|---|"]
order = {"LARGE": 0, "gap": 1, "match": 2, "not run": 3}
for r in c.assign(o=c.reproduces.map(order)).sort_values("o", kind="stable").itertuples():
    lines.append(f"| {r.id} | {f(r.readme)} | {f(r.committed)} | {f(r.regenerated)} | "
                 f"{g(r.regenerated_minus_readme)} | {r.reproduces} | {r.where} |")
(out / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(c.reproduces.value_counts().to_string())
print("README vs committed CSVs:", c.readme_vs_committed.value_counts().to_dict())
print(f"-> {out / 'comparison.csv'}, {out / 'comparison.md'}")
