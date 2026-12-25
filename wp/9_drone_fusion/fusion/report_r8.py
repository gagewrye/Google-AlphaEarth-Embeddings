"""Round eight: did the 11 hand-labelled chunks added on Dec 20 help on the unchanged within8 test chunks?

    python -m fusion.report_r8

Pairs the within8 runs (9 training chunks; results/runs8, runs8_r7) with the within8_r8 runs (20 training
chunks; results/runs8_r8) on the same held-out tiles. Per site, model and class: IoU mean and sd over seeds
0-2, with the embedding present (`base`) and missing (`mean`, the input at its training mean). A class is
scored at a site only with at least `min_class_px` hand-labelled test pixels; mIoU is over those classes.
Writes results/round8_more_labels.csv (aggregate metrics only).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import load_config
from .train8 import CLASSES, iou_from

MODELS = {"drone": ("drone", "runs8"), "drone_ae_bottleneck": ("drone + AlphaEarth, bottleneck", "runs8"),
          "drone_ae_bottleneck_drop0.3": ("drone + AlphaEarth, bottleneck, dropout 0.3", "runs8_r7")}


def main():
    cfg = load_config()
    res = Path(cfg["results_dir"])
    rows = []
    for key, (label, old_sub) in MODELS.items():
        for split, sub, n_train in (("within8", old_sub, 9), ("within8_r8", "runs8_r8", 20)):
            runs = [json.loads(p.read_text()) for p in sorted((res / sub).glob(f"resnet18_8class_{key}_{split}_s?.json"))]
            if not runs:
                continue
            assert all(len(r["train_chunks"]) == n_train for r in runs), (key, split)
            for site in runs[0]["confusion"]:
                for var in ("base", "mean"):
                    if var not in runs[0]["variants"]:
                        continue
                    cms = [np.array(r["confusion"][site][r["variants"].index(var)]) for r in runs]
                    ok = cms[0].sum(1) >= cfg["min_class_px"]
                    ious = np.array([iou_from(c) for c in cms])
                    vals = {"mIoU": ious[:, ok].mean(1), **{CLASSES[k]: ious[:, k] for k in np.flatnonzero(ok)}}
                    for name, v in vals.items():
                        rows.append(dict(model=label, train_chunks=n_train, split=split, site=site,
                                         embedding={"base": "present", "mean": "missing"}[var] if key != "drone" else "none",
                                         metric=name, mean=round(float(v.mean()), 4), sd=round(float(v.std(ddof=1)), 4) if len(v) > 1 else np.nan,
                                         seeds=len(v), test_px=int(cms[0].sum()) if name == "mIoU" else int(cms[0].sum(1)[CLASSES.index(name)])))
    df = pd.DataFrame(rows)
    df.to_csv(res / "round8_more_labels.csv", index=False)
    wide = df.pivot_table(index=["site", "model", "embedding", "metric"], columns="train_chunks", values="mean", sort=False)
    if {9, 20} <= set(wide.columns):
        wide["change"] = (wide[20] - wide[9]).round(4)
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 400)
    print(wide.to_string())


if __name__ == "__main__":
    main()
