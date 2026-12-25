"""Round thirteen table: the best round-twelve recipe trained on the guideline 3.3 agent tiles (agent_m) and on the guideline
4.2 production relabel (agent_m42).

    python -m fusion.report_agent13 [tag]  -> results/agent_r13/{iou8<tag>.csv, shift<tag>.csv}   (refuses to overwrite)

iou8.csv: per-class IoU (mean and sd over seeds 0-2, `base` variant) on five test sets:
  drone                 the within8_r8 drone test chunks, confusion pooled over sites (train8 run files; hand labels)
  zone189               the two held-out blocks of the Zone 189 hand relabel, pooled (eval_zone)
  zone190 3.3 consensus Zone 190 tiles, guideline 3.3 label confirmed by a blind labeller (eval_agent --v2)
  zone190 4.2           Zone 190 tiles, guideline 4.2 label, all labelled pixels (eval_agent --sub agentz_v42)
  zone190 both agree    Zone 190 pixels where those two labels give the same class (eval_agent --sub agentz_both)
shift.csv: for the class pairs the two guidelines draw differently, the share of a label class's pixels predicted as the
other class (mean over seeds); the two tree classes are pooled as "tree".
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

from .common import load_config
from .train8 import CLASSES, iou_from

B = "resnet18_8class_drone_ae_bottleneck_drop0.3"
GROUPS = {  # label: (run folder, name, results folder of its eval_zone / eval_agent_v2)
    "agent tiles with guideline 3.3 labels (round 12 g)": ("agent_r12f", B + "_extz1890.15-agm0.3-d030.15_within8_r8_s{}"),
    "agent tiles with guideline 4.2 labels": ("agent_r13", B + "_extz1890.15-ag42m0.3-d030.15_within8_r8_s{}"),
}
PAIRS = [("low vegetation", "tree"), ("tree", "low vegetation"), ("low vegetation", "bare"), ("bare", "low vegetation"), ("road", "bare"), ("bare", "road")]


def pooled(cm):
    """8 x 8 -> rows / columns: tree (mangrove + other tree), low vegetation, water, bare, building, road, car."""
    c = np.array(cm, float)
    c = np.vstack([c[0] + c[1], c[2:]])
    return np.hstack([(c[:, 0] + c[:, 1])[:, None], c[:, 2:]])


def main():
    res = Path(load_config()["results_dir"])
    tag = sys.argv[1] if len(sys.argv) > 1 else ""
    o8, osh = res / "agent_r13" / f"iou8{tag}.csv", res / "agent_r13" / f"shift{tag}.csv"
    assert not o8.exists() and not osh.exists(), "refusing to overwrite"
    rows = [["test set", "group", "seeds", "class", "iou_mean", "iou_sd", "label_px_seed0"]]
    srows = [["test set", "group", "seeds", "label class", "predicted as", "share_of_label_px_mean", "share_sd"]]
    P = ["tree", "low vegetation", "water", "bare", "building", "road", "car"]
    for g, (rf, nm) in GROUPS.items():
        sets = {"drone": [], "zone189": [], "zone190 3.3 consensus": [], "zone190 4.2": [], "zone190 both agree": []}
        for sd in range(3):
            n = nm.format(sd)
            p = res / rf / "runs" / f"{n}.json"
            if not p.exists():
                continue
            sets["drone"].append(sum(np.array(c)[0] for c in json.loads(p.read_text())["confusion"].values()))
            for ts, q in (("zone189", res / rf / "eval_zone" / f"{n}.json"), ("zone190 3.3 consensus", res / rf / "eval_agent_v2" / f"{n}.json"),
                          ("zone190 4.2", res / "agent_r13" / "eval_agentz_v42" / f"{n}.json"), ("zone190 both agree", res / "agent_r13" / "eval_agentz_both" / f"{n}.json")):
                if not q.exists():
                    continue
                r = json.loads(q.read_text())
                sets[ts].append(sum(np.array(b["base"]) for b in r["blocks"].values()) if ts == "zone189" else np.array(r["cm8"]["base"]))
        for ts, cms in sets.items():
            if not cms:
                continue
            ious = np.array([iou_from(c) for c in cms])
            present = [k for k in range(len(CLASSES)) if cms[0][k].sum() > 0]
            for k in present:
                rows.append([ts, g, len(cms), CLASSES[k], f"{np.nanmean(ious[:, k]):.4f}", f"{np.nanstd(ious[:, k]):.4f}", int(cms[0][k].sum())])
            mi = ious[:, present].mean(1)
            rows.append([ts, g, len(cms), "mean over classes present", f"{mi.mean():.4f}", f"{mi.std():.4f}", int(cms[0].sum())])
            acc = [np.diag(c).sum() / c.sum() for c in cms]
            rows.append([ts, g, len(cms), "pixel accuracy", f"{np.mean(acc):.4f}", f"{np.std(acc):.4f}", int(cms[0].sum())])
            pc = [pooled(c) for c in cms]
            for a, b in PAIRS:
                sh = [c[P.index(a), P.index(b)] / max(c[P.index(a)].sum(), 1) for c in pc]
                srows.append([ts, g, len(cms), a, b, f"{np.mean(sh):.4f}", f"{np.std(sh):.4f}"])
    for p, rr in ((o8, rows), (osh, srows)):
        with open(p, "w", newline="") as f:
            csv.writer(f).writerows(rr)
    print(f"wrote {o8} ({len(rows) - 1} rows), {osh} ({len(srows) - 1} rows)")


if __name__ == "__main__":
    main()
