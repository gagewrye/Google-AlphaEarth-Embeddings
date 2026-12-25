"""Loss comparison table from results/loss_r10/boundary/*.json (fusion.eval_boundary).

    python -m fusion.report_loss  -> results/loss_r10_summary.csv, results/loss_r10_per_seed.csv

Arms by run name: default (no loss tag), mlm, mlm_abl0.3, abl0.3. Per arm, site and pixel set (all pixels / boundary
band): mIoU over the classes scored at the site (at least min_class_px test pixels, as report_r8) and IoU per class; mean, min and max over seeds.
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
rows = []
for p in sorted((root / "loss_r10" / "boundary").glob("*.json")):
    r = json.loads(p.read_text())
    m = re.search(r"_loss(.+?)_within8_r8_s(\d+)$", r["name"])
    arm, seed = (m.group(1), int(m.group(2))) if m else ("default", int(r["name"].rsplit("_s", 1)[1]))
    for px in ("all", "band"):
        for site, cm in r[px].items():
            cm_all = np.array(r["all"][site])
            iou = np.where(cm_all.sum(1) >= cfg["min_class_px"], iou_from(np.array(cm)), np.nan)   # scored classes as in report_r8
            rows.append(dict(arm=arm, seed=seed, pixels=px if px == "all" else f"band{r['band_px']}px", site=site,
                             mIoU=float(np.nanmean(iou)), **{c: float(v) for c, v in zip(CLASSES, iou)}))
cols = ["mIoU"] + CLASSES
with open(root / "loss_r10_per_seed.csv", "w", newline="") as f:
    w = csv.DictWriter(f, ["arm", "seed", "pixels", "site"] + cols)
    w.writeheader()
    for r in rows:
        w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
with open(root / "loss_r10_summary.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["arm", "pixels", "site", "metric", "mean", "min", "max", "seeds", "per_seed"])
    keys = sorted({(r["arm"], r["pixels"], r["site"]) for r in rows}, key=lambda k: (k[2], k[1], ["default", "mlm", "mlm_abl0.3", "abl0.3"].index(k[0])))
    for arm, px, site in keys:
        sel = sorted([r for r in rows if (r["arm"], r["pixels"], r["site"]) == (arm, px, site)], key=lambda r: r["seed"])
        for c in cols:
            v = np.array([r[c] for r in sel])
            if np.isnan(v).all():
                continue
            w.writerow([arm, px, site, c, f"{np.nanmean(v):.4f}", f"{np.nanmin(v):.4f}", f"{np.nanmax(v):.4f}", len(sel), " ".join(f"{x:.3f}" for x in v)])
            if c in ("mIoU", "mangrove", "building"):
                print(f"{site:18s} {px:8s} {arm:11s} {c:9s} {np.nanmean(v):.3f} [{np.nanmin(v):.3f}-{np.nanmax(v):.3f}]  " + " ".join(f"{x:.3f}" for x in v))
