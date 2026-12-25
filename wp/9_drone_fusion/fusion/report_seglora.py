"""Round fourteen table: AlphaEarth inside the SegFormer encoder (as extra input channels, `early`, or gating low-rank
updates, `clora`) against the earlier SegFormer and ResNet18 runs. Binary mangrove task, one site held out.

    python -m fusion.report_seglora [tag]  -> results/seglora_r14/summary<tag>.csv   (refuses to overwrite)

Per model and held-out site, mean and sd over the seeds found: mangrove IoU on all labelled pixels, in the 10 px band
around label edges, away from edges, and with the embedding of another tile (shuffle); `reads` = IoU - shuffled IoU,
how much the model depends on the embedding being the right one.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

from .common import load_config

MODELS = {  # label: run name without _loso_<site>_s<seed>
    "ResNet18 U-Net, drone only": "resnet18_drone",
    "ResNet18 U-Net + AlphaEarth at the bottleneck": "resnet18_drone_ae_bottleneck",
    "SegFormer, drone only": "segformer_drone",
    "SegFormer + AlphaEarth block after the encoder": "segformer_drone_ae_bottleneck",
    "SegFormer + AlphaEarth block on every decoder input": "segformer_drone_ae_multi",
    "SegFormer, LoRA 16, encoder frozen, drone only": "segformer_drone_lora16_frz_fuselr5",
    "SegFormer, AlphaEarth-gated LoRA 16, encoder frozen": "segformer_drone_ae_clora_lora16_frz_fuselr5",
    "SegFormer, AlphaEarth-gated LoRA 16, encoder training": "segformer_drone_ae_clora_lora16_fuselr5",
    "SegFormer + AlphaEarth as 64 extra input channels": "segformer_drone_ae_early",
}
SITES = ["jamaica", "la_paz", "puerto_san_carlos"]


def iou(c):
    tp, fp, fn, _ = c
    return tp / max(tp + fp + fn, 1)


def main():
    res = Path(load_config()["results_dir"])
    tag = sys.argv[1] if len(sys.argv) > 1 else ""
    out = res / "seglora_r14" / f"summary{tag}.csv"
    assert not out.exists(), "refusing to overwrite"
    rows = [["model", "held-out site", "seeds", "iou_mean", "iou_sd", "edge_iou_mean", "interior_iou_mean", "shuffled_iou_mean", "reads_mean", "reads_sd"]]
    for label, stem in MODELS.items():
        for site in SITES:
            v = []
            for s in range(3):
                p = res / "runs" / f"{stem}_loso_{site}_s{s}.json"
                if not p.exists():
                    continue
                r = json.loads(p.read_text())["sites"][site]
                sh = iou(r["variants"]["shuffle"]["counts"]) if "shuffle" in r["variants"] else np.nan
                v.append([iou(r["variants"]["base"]["counts"]), iou(r["strata"]["edge"]["counts"]), iou(r["strata"]["interior"]["counts"]), sh])
            if not v:
                continue
            v = np.array(v)
            f = lambda x: "" if np.isnan(x) else f"{x:.4f}"
            rows.append([label, site, len(v), f(v[:, 0].mean()), f(v[:, 0].std()), f(v[:, 1].mean()), f(v[:, 2].mean()), f(v[:, 3].mean()),
                         f((v[:, 0] - v[:, 3]).mean()), f((v[:, 0] - v[:, 3]).std())])
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="") as fh:
        csv.writer(fh).writerows(rows)
    print(f"wrote {out} ({len(rows) - 1} rows)")


if __name__ == "__main__":
    main()
