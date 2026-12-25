"""Round fourteen, 8-class table: SegFormer runs of results/seg_r14 against the fused ResNet18 of round thirteen (same recipe:
within8_r8; zone189 0.15, agent_m42 0.30, drone03 0.15; guideline 4.2 agent labels).

    python -m fusion.report_seg8 [tag]  -> results/seg_r14/iou8<tag>.csv   (refuses to overwrite)

Per model (every run name found in results/seg_r14/runs, seeds pooled) and test set, per-class IoU, mean and sd over seeds:
  drone               the within8_r8 drone test chunks, confusion pooled over sites (run files; hand labels)
  zone189             the two held-out blocks of the Zone 189 hand relabel (eval_zone)
  zone190 4.2         Zone 190 tiles, guideline 4.2 label (eval_agent --sub agentz_v42)
  zone190 both agree  Zone 190 pixels where the 3.3 consensus and 4.2 labels give the same class (eval_agent --sub agentz_both)
`mean without car`: car has under 0.2% of pixels and its IoU swings between 0 and 0.5 from seed to seed.
For models with the embedding, `<test set>, embedding blank` rows give the drone / zone scores with a mean-filled embedding.
"""
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

from .common import load_config
from .train8 import CLASSES, iou_from

REF = ("ResNet18 U-Net + AlphaEarth (round 13)", "agent_r13", "resnet18_8class_drone_ae_bottleneck_drop0.3_extz1890.15-ag42m0.3-d030.15_within8_r8_s{}",
       dict(zone189="agent_r13/eval_zone", v42="agent_r13/eval_agentz_v42", both="agent_r13/eval_agentz_both"))


def main():
    res = Path(load_config()["results_dir"])
    tag = sys.argv[1] if len(sys.argv) > 1 else ""
    out = res / "seg_r14" / f"iou8{tag}.csv"
    assert not out.exists(), "refusing to overwrite"
    groups = [REF]
    stems = sorted({re.sub(r"_s\d+$", "_s{}", p.stem) for p in (res / "seg_r14" / "runs").glob("*.json")})
    groups += [(s.replace("_extz1890.15-ag42m0.3-d030.15_within8_r8_s{}", ""), "seg_r14", s,
                dict(zone189="seg_r14/eval_zone", v42="seg_r14/eval_agentz_v42", both="seg_r14/eval_agentz_both")) for s in stems]
    rows = [["test set", "model", "seeds", "class", "iou_mean", "iou_sd"]]
    for g, rf, nm, ev in groups:
        sets = {}
        for sd in range(3):
            n = nm.format(sd)
            p = res / rf / "runs" / f"{n}.json"
            if not p.exists():
                continue
            r = json.loads(p.read_text())
            names = r["variants"]
            for v, lab in (("base", "drone"), ("mean", "drone, embedding blank")):
                if v in names:
                    sets.setdefault(lab, []).append(sum(np.array(c)[names.index(v)] for c in r["confusion"].values()))
            for ts, key in (("zone189", "zone189"), ("zone190 4.2", "v42"), ("zone190 both agree", "both")):
                q = res / ev[key] / f"{n}.json"
                if not q.exists():
                    continue
                e = json.loads(q.read_text())
                for v, suf in (("base", ""), ("mean", ", embedding blank")):
                    cm = sum(np.array(b[v]) for b in e["blocks"].values() if v in b) if key == "zone189" else (np.array(e["cm8"][v]) if v in e["cm8"] else 0)
                    if not isinstance(cm, int):
                        sets.setdefault(ts + suf, []).append(cm)
        for ts, cms in sets.items():
            ious = np.array([iou_from(c) for c in cms])
            present = [k for k in range(len(CLASSES)) if cms[0][k].sum() > 0]
            for k in present:
                rows.append([ts, g, len(cms), CLASSES[k], f"{np.nanmean(ious[:, k]):.4f}", f"{np.nanstd(ious[:, k]):.4f}"])
            for lab, ks in (("mean over classes present", present), ("mean without car", [k for k in present if CLASSES[k] != "car"])):
                mi = ious[:, ks].mean(1)
                rows.append([ts, g, len(cms), lab, f"{mi.mean():.4f}", f"{mi.std():.4f}"])
            acc = [np.diag(c).sum() / c.sum() for c in cms]
            rows.append([ts, g, len(cms), "pixel accuracy", f"{np.mean(acc):.4f}", f"{np.std(acc):.4f}"])
    with open(out, "w", newline="") as f:
        csv.writer(f).writerows(rows)
    print(f"wrote {out} ({len(rows) - 1} rows)")


if __name__ == "__main__":
    main()
