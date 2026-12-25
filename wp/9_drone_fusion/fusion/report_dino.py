"""Backbone test on the within8_r8 split: ResNet18 U-Net (ImageNet, trained end to end) against a frozen
DINOv3 ViT-L/16 SAT-493M backbone with a small trained decoder.

    python -m fusion.report_dino

Same held-out tiles, training chunks, loss, schedule and scoring as fusion.report_r8 (IoU mean and sd over
seeds 0-2; a class is scored at a site only with at least `min_class_px` hand-labelled test pixels).
Writes results/round8_dino_backbone.csv (aggregate metrics only); an existing file is kept and a dated one written.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .common import load_config
from .train8 import CLASSES, iou_from

ARCHS = {"resnet18": ("ResNet18 U-Net", "runs8_r8"), "dinov3_vitl16_sat": ("DINOv3 ViT-L sat, frozen", "runs8_dino")}
MODELS = {"drone": "drone", "drone_ae_bottleneck": "drone + AlphaEarth, bottleneck"}


def main():
    cfg = load_config()
    res = Path(cfg["results_dir"])
    rows = []
    for arch, (alabel, sub) in ARCHS.items():
        for key, label in MODELS.items():
            runs = [json.loads(p.read_text()) for p in sorted((res / sub).glob(f"{arch}_8class_{key}_within8_r8_s[012].json"))]
            if not runs:
                continue
            for site in runs[0]["confusion"]:
                for var in ("base", "mean"):
                    if var not in runs[0]["variants"]:
                        continue
                    cms = [np.array(r["confusion"][site][r["variants"].index(var)]) for r in runs]
                    ok = cms[0].sum(1) >= cfg["min_class_px"]
                    ious = np.array([iou_from(c) for c in cms])
                    vals = {"mIoU": ious[:, ok].mean(1), **{CLASSES[k]: ious[:, k] for k in np.flatnonzero(ok)}}
                    for name, v in vals.items():
                        rows.append(dict(backbone=alabel, model=label, site=site,
                                         embedding={"base": "present", "mean": "missing"}[var] if key != "drone" else "none",
                                         metric=name, mean=round(float(v.mean()), 4), sd=round(float(v.std(ddof=1)), 4), seeds=len(v),
                                         min_seed=round(float(v.min()), 4), max_seed=round(float(v.max()), 4)))
    df = pd.DataFrame(rows)
    dst = res / "round8_dino_backbone.csv"
    if dst.exists():
        dst = res / f"round8_dino_backbone_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    df.to_csv(dst, index=False)
    wide = df.pivot_table(index=["site", "model", "embedding", "metric"], columns="backbone", values="mean", sort=False)
    wide["change"] = (wide.iloc[:, 1] - wide.iloc[:, 0]).round(4)
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 400)
    print(dst); print(wide.to_string())


if __name__ == "__main__":
    main()
