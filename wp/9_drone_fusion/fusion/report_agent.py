"""Round twelve tables: agent-labelled tiles as training data, with and without the fine-code head.

    python -m fusion.report_agent [_b]   -> results/agent_r12/{iou8<tag>.csv, fine<tag>.csv}   (refuses to overwrite)

iou8.csv: per-class IoU (mean and sd over seeds 0-2, `base` variant) of four groups on three test sets:
  drone     the within8_r8 drone test chunks, confusion pooled over sites (train8 run files)
  zone189   the two held-out blocks of the Zone 189 hand relabel, pooled (eval_zone)
  zone190   the agent-labelled Zone 190 tiles (eval_agent; predicted mangrove counted as other tree, no mangrove row)
fine.csv: per fine code on the Zone 190 tiles for the fine-head runs: IoU, recall, precision (mean, sd), label pixels.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

from .common import load_config
from .train8 import CLASSES, iou_from

B = "resnet18_8class_drone_ae_bottleneck_drop0.3"
GROUPS = {  # label: (run folder, name, zone-eval folder)
    "drone only": ("runs8_r8", B + "_within8_r8_s{}", "zone_r11/eval"),
    "zone189 0.3": ("zone_r11/runs", B + "_extz1890.3_within8_r8_s{}", "zone_r11/eval"),
    "zone189 0.15 + agent 0.3": ("agent_r12/runs", B + "_extz1890.15-ag0.3_within8_r8_s{}", "agent_r12/eval_zone"),
    "zone189 0.15 + agent 0.3, tree as mangrove-or-tree": ("agent_r12/runs", B + "_extz1890.15-agt0.3_within8_r8_s{}", "agent_r12/eval_zone"),
    "zone189 0.15 + agent 0.3, box mangrove, tree outside boxes as other tree": ("agent_r12/runs", B + "_extz1890.15-agm0.3_within8_r8_s{}", "agent_r12/eval_zone"),
    "zone189 0.15 + agent 0.3, box mangrove, tree outside boxes as mangrove-or-tree": ("agent_r12/runs", B + "_extz1890.15-agmt0.3_within8_r8_s{}", "agent_r12/eval_zone"),
    "zone189 0.15 + agent 0.3, box mangrove + fine head (version 4 codes)": ("agent_r12/runs", B + "_extz1890.15-agm20.3_fine0.5_within8_r8_s{}", "agent_r12/eval_zone"),
    "zone189 0.15 + agent 0.3, box mangrove + resolution input": ("agent_r12/runs", B + "_extz1890.15-agm0.3_gsd_within8_r8_s{}", "agent_r12/eval_zone"),
    "zone189 0.15 + agent 0.3, box mangrove + resolution input + scale augmentation 0.5": ("agent_r12/runs", B + "_extz1890.15-agm0.3_gsdaug0.5_within8_r8_s{}", "agent_r12/eval_zone"),
    "zone189 0.1 + agent 0.2, box mangrove (drone 70%)": ("agent_r12f/runs", B + "_extz1890.1-agm0.2_within8_r8_s{}", "agent_r12f/eval_zone"),
    "zone189 0.1 + agent 0.2, box mangrove + OpenEarthMap 0.15": ("agent_r12f/runs", B + "_extz1890.1-agm0.2-oem0.15_within8_r8_s{}", "agent_r12f/eval_zone"),
    "zone189 0.1 + agent 0.2, box mangrove + 0.3 m drone copies 0.15": ("agent_r12f/runs", B + "_extz1890.1-agm0.2-d030.15_within8_r8_s{}", "agent_r12f/eval_zone"),
    "zone189 0.15 + agent 0.3, box mangrove + 0.3 m drone copies 0.15": ("agent_r12f/runs", B + "_extz1890.15-agm0.3-d030.15_within8_r8_s{}", "agent_r12f/eval_zone"),
    "zone189 0.15 + agent 0.3, box mangrove + 0.3 m drone copies 0.1 + OpenEarthMap 0.1": ("agent_r12f/runs", B + "_extz1890.15-agm0.3-d030.1-oem0.1_within8_r8_s{}", "agent_r12f/eval_zone"),
    "zone189 0.15 + agent 0.3 + fine head": ("agent_r12/runs", B + "_extz1890.15-ag0.3_fine0.5_within8_r8_s{}", "agent_r12/eval_zone"),
}


def main():
    res = Path(load_config()["results_dir"])
    tag = sys.argv[1] if len(sys.argv) > 1 else ""          # e.g. _b: a later table with more groups, written beside the first
    o8, of = res / "agent_r12" / f"iou8{tag}.csv", res / "agent_r12" / f"fine{tag}.csv"
    assert not o8.exists() and not of.exists(), "refusing to overwrite"
    rows = [["test set", "group", "seeds", "class", "iou_mean", "iou_sd", "label_px_seed0"]]
    frows = [["fine code", "iou_mean", "iou_sd", "recall_mean", "precision_mean", "label_px", "seeds"]]
    for g, (rdir, nm, zdir) in GROUPS.items():
        sets = {"drone": [], "zone189": [], "zone190": [], "zone190 box mangrove": [], "zone190 consensus": [], "zone190 consensus v2": []}
        fine = []
        for sd in range(3):
            n = nm.format(sd)
            p = res / rdir / f"{n}.json"
            if not p.exists():
                continue
            sets["drone"].append(sum(np.array(c)[0] for c in json.loads(p.read_text())["confusion"].values()))
            pz = res / zdir / f"{n}.json"
            if pz.exists():
                sets["zone189"].append(sum(np.array(b["base"]) for b in json.loads(pz.read_text())["blocks"].values()))
            pv = res / ("agent_r12f" if rdir.startswith("agent_r12f") else "agent_r12") / "eval_agent_v2" / f"{n}.json"            # eval_agent --v2: consensus patches, version 4 fine codes
            if pv.exists():
                rv = json.loads(pv.read_text())
                sets["zone190 consensus v2"].append(np.array(rv["cm8"]["base"]))
                if rv["cm_fine"]:
                    fine.append((np.array(rv["cm_fine"]["base"], float), rv["fine_codes"] + [f"(v4 codes) {g}"]))
            pa = res / "agent_r12" / "eval_agent" / f"{n}.json"
            if pa.exists():
                r = json.loads(pa.read_text())
                sets["zone190"].append(np.array(r["cm8"]["base"]))
                pm = res / "agent_r12" / "eval_agent_mbox" / f"{n}.json"      # eval_agent --mbox: mangrove = tree inside the partner boxes
                if pm.exists():
                    sets["zone190 box mangrove"].append(np.array(json.loads(pm.read_text())["cm8"]["base"]))
                pc = res / "agent_r12" / "eval_agent_cons" / f"{n}.json"      # eval_agent --cons: both labellers agree, box mangrove
                if pc.exists():
                    sets["zone190 consensus"].append(np.array(json.loads(pc.read_text())["cm8"]["base"]))
                if r["cm_fine"] and not (res / "agent_r12" / "eval_agent_v2" / f"{n}.json").exists():
                    fine.append((np.array(r["cm_fine"]["base"], float), r["fine_codes"]))
        for ts, cms in sets.items():
            if not cms:
                continue
            ious = np.array([iou_from(c) for c in cms])
            for k, c in enumerate(CLASSES):
                if cms[0][k].sum() == 0:
                    continue
                rows.append([ts, g, len(cms), c, f"{np.nanmean(ious[:, k]):.4f}", f"{np.nanstd(ious[:, k]):.4f}", int(cms[0][k].sum())])
            present = [k for k in range(len(CLASSES)) if cms[0][k].sum() > 0]
            mi = ious[:, present].mean(1)
            rows.append([ts, g, len(cms), "mean over classes present", f"{mi.mean():.4f}", f"{mi.std():.4f}", int(cms[0].sum())])
        if fine:
            fine = [f for f in fine if len(f[1]) == len(fine[0][1])]
            cms, codes = [c for c, _ in fine], [c for c in fine[0][1] if not c.startswith("(v4 codes)")]
            frows.append([f"group: {g}", "", "", "", "", "", ""])
            iou = np.array([iou_from(c) for c in cms])
            rec = np.array([np.diag(c) / np.maximum(c.sum(1), 1) for c in cms])
            pre = np.array([np.diag(c) / np.maximum(c.sum(0), 1) for c in cms])
            for k, c in enumerate(codes):
                frows.append([c, f"{np.nanmean(iou[:, k]):.4f}", f"{np.nanstd(iou[:, k]):.4f}", f"{rec[:, k].mean():.4f}", f"{pre[:, k].mean():.4f}",
                              int(cms[0][k].sum()), len(cms)])
            acc = [np.diag(c).sum() / c.sum() for c in cms]
            frows.append(["pixel accuracy (all codes)", f"{np.mean(acc):.4f}", f"{np.std(acc):.4f}", "", "", int(cms[0].sum()), len(cms)])
    for p, rr in ((o8, rows), (of, frows)):
        with open(p, "w", newline="") as f:
            csv.writer(f).writerows(rr)
    print(f"wrote {o8} ({len(rows) - 1} rows), {of} ({len(frows) - 1} rows)")


if __name__ == "__main__":
    main()
