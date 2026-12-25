"""Round eleven table: models with and without partner-zone training data, on the held-out blocks of the zone
and on the drone test chunks.

    python -m fusion.report_zone  -> results/zone_r11_summary.csv, results/zone_r11_per_seed.csv

Zone rows come from results/zone_r11/eval/*.json (fusion.eval_zone; raw model output at 0.3 m, embedding present).
Drone rows come from each run's own file (train8, 0.1 m test tiles, variant `base`). mIoU is over the classes with at
least min_class_px hand-labelled pixels in the block or at the site.
"""
import csv
import json
import re
from pathlib import Path

import numpy as np

from .common import load_config
from .train8 import CLASSES, iou_from

cfg = load_config()
root = Path(cfg["results_dir"])
ARMS = {"": "drone only", "extoem0.25-d030.25": "mixed recipe", "extz1890.3": "drone + zone 30%", "extoem0.25-d030.25-z1890.25": "mixed recipe + zone 25%"}


def score(cm):
    cm = np.array(cm)
    iou = np.where(cm.sum(1) >= cfg["min_class_px"], iou_from(cm), np.nan)
    return dict(mIoU=float(np.nanmean(iou)), **{c: float(v) for c, v in zip(CLASSES, iou)})


rows = []
for p in sorted((root / "zone_r11" / "eval").glob("*.json")):
    r = json.loads(p.read_text())
    m = re.search(r"drop0\.3_(?:(ext.+?)_)?within8_r8_s(\d+)$", r["name"])
    arm, seed = ARMS[m.group(1) or ""], int(m.group(2))
    both = 0
    for b, d in r["blocks"].items():
        rows.append(dict(arm=arm, seed=seed, test=f"zone189 {b}", **score(d["base"])))
        both = both + np.array(d["base"])
    rows.append(dict(arm=arm, seed=seed, test="zone189 both blocks", **score(both)))
    rows.append(dict(arm=arm, seed=seed, test="zone189 both blocks, embedding missing", **score(sum(np.array(d["mean"]) for d in r["blocks"].values()))))
    run = json.loads(Path(r["run_file"]).read_text())
    for site, cm in run["confusion"].items():
        rows.append(dict(arm=arm, seed=seed, test=f"drone 0.1 m {site}", **score(cm[0])))
cols = ["mIoU"] + CLASSES
with open(root / "zone_r11_per_seed.csv", "w", newline="") as f:
    w = csv.DictWriter(f, ["arm", "seed", "test"] + cols)
    w.writeheader()
    for r in rows:
        w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
with open(root / "zone_r11_summary.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["test", "arm", "metric", "mean", "min", "max", "seeds", "per_seed"])
    for test in dict.fromkeys(r["test"] for r in rows):
        for arm in ARMS.values():
            sel = sorted([r for r in rows if (r["arm"], r["test"]) == (arm, test)], key=lambda r: r["seed"])
            if not sel:
                continue
            for c in cols:
                v = np.array([r[c] for r in sel])
                if np.isnan(v).all():
                    continue
                w.writerow([test, arm, c, f"{np.nanmean(v):.4f}", f"{np.nanmin(v):.4f}", f"{np.nanmax(v):.4f}", len(sel), " ".join(f"{x:.3f}" for x in v)])
            print(f"{test:40s} {arm:24s} " + " ".join(f"{c[:6]} {np.nanmean([r[c] for r in sel]):.3f}" for c in cols if not np.isnan([r[c] for r in sel]).all()))
