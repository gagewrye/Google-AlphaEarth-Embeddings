"""Step 4: held-out-site splits over the prepared chunks, written in WP9's `splits8` form.

  official   the FLAIR-HUB benchmark split: every chunk of its 16 test departements is held out, the
             rest (its train + validation departements) trains. Comparable to the dataset paper's
             aerial-only against aerial + Sentinel-2 rows (LC-A, LC-D).
  region<k>  k = 0..4: departements grouped into five geographic regions (k-means on the departement
             centroids, seed 0); one region held out at a time, so the test area has no neighbouring
             training departement inside the region.
  within     one ROI per domain held out (seed 0), the domain's other ROIs train: the WP9 "chunks held
             out within site" case. Distance from every held-out ROI to the nearest training ROI is
             reported.
A departement flown in two years (D017, D033, D044, D080) is always held out as a whole.

Writes data_dir/splits.json and results/flair_splits.csv (per split: chunks, tiles, departements held out).

    python -m pubdrone.splits
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import load_config, new_csv

OFFICIAL_TEST = ["D012", "D015", "D022", "D026", "D036", "D061", "D064", "D068", "D069", "D071", "D073", "D075",
                 "D076", "D083", "D084", "D085"]          # FLAIR-HUB README, "Spatial partition"


def kmeans(xy, k, seed=0, iters=100):
    rng = np.random.default_rng(seed)
    c = xy[rng.choice(len(xy), k, replace=False)]
    for _ in range(iters):
        lab = ((xy[:, None] - c[None]) ** 2).sum(-1).argmin(1)
        new = np.array([xy[lab == j].mean(0) if (lab == j).any() else c[j] for j in range(k)])
        if np.allclose(new, c):
            break
        c = new
    return lab


def roi_gap(a, b):
    dx = max(a[0] - b[2], b[0] - a[2], 0)
    dy = max(a[1] - b[3], b[1] - a[3], 0)
    return float(np.hypot(dx, dy))


def make_splits(chunks, sites, n_regions=5, seed=0):
    depts = sorted({c["dept"] for c in chunks})
    cen = {d: np.mean([[s["lon"] * np.cos(np.radians(46.5)), s["lat"]] for s in sites.values() if s["dept"] == d], 0)
           for d in depts}
    lab = kmeans(np.array([cen[d] for d in depts]), n_regions, seed)
    region = dict(zip(depts, lab.tolist()))
    names = [c["name"] for c in chunks]
    out = {"official": dict(test=[c["name"] for c in chunks if c["dept"] in OFFICIAL_TEST])}
    for k in range(n_regions):
        out[f"region{k}"] = dict(test=[c["name"] for c in chunks if region[c["dept"]] == k])
    rng = np.random.default_rng(seed)
    held = []
    for site in sorted({c["site"] for c in chunks}):
        cs = sorted(c["name"] for c in chunks if c["site"] == site)
        if len(cs) >= 2:
            held.append(cs[rng.integers(len(cs))])
    out["within"] = dict(test=held)
    for s in out.values():
        s["train"] = [n for n in names if n not in s["test"]]
    return out, region


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config")
    a = ap.parse_args()
    cfg = load_config(a.config)
    data = Path(cfg["data_dir"])
    chunks = json.loads((data / "chunks8.json").read_text())
    splits, region = make_splits(chunks, cfg["sites"])
    (data / "splits.json").write_text(json.dumps(splits, indent=1))
    by = {c["name"]: c for c in chunks}
    rows = []
    for name, s in splits.items():
        gaps = [min(roi_gap(by[t]["bounds"], by[r]["bounds"]) for r in s["train"] if by[r]["site"] == by[t]["site"])
                for t in s["test"] if any(by[r]["site"] == by[t]["site"] for r in s["train"])]
        rows.append(dict(split=name, train_chunks=len(s["train"]), test_chunks=len(s["test"]),
                         train_tiles=sum(by[n]["n_tiles"] for n in s["train"]), test_tiles=sum(by[n]["n_tiles"] for n in s["test"]),
                         train_depts=len({by[n]["dept"] for n in s["train"]}), test_depts=len({by[n]["dept"] for n in s["test"]}),
                         test_dept_list=";".join(sorted({by[n]["dept"] for n in s["test"]})),
                         min_gap_to_same_site_train_m=round(min(gaps), 1) if gaps else "",
                         median_gap_to_same_site_train_m=round(float(np.median(gaps)), 1) if gaps else ""))
    out = Path(cfg["results_dir"]) / "flair_splits.csv"
    if out.exists():
        print(f"{out} exists, not rewritten")
    else:
        pd.DataFrame(rows).to_csv(new_csv(out), index=False)
    reg = Path(cfg["results_dir"]) / "flair_regions.csv"
    if not reg.exists():
        pd.DataFrame(sorted(region.items()), columns=["dept", "region"]).to_csv(new_csv(reg), index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
