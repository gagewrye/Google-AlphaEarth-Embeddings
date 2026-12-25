"""Predicted-class pixel totals (base variant) per run, all sites, plus class weights / training px."""
import json
from pathlib import Path
import numpy as np
res = Path("results")
MODELS = {"drone": "runs8", "drone_ae_bottleneck": "runs8", "drone_ae_bottleneck_drop0.3": "runs8_r7"}
np.set_printoptions(linewidth=200, suppress=True)
for key, old in MODELS.items():
    for split, sub in (("within8", old), ("within8_r8", "runs8_r8")):
        for p in sorted((res/sub).glob(f"resnet18_8class_{key}_{split}_s?.json")):
            r = json.loads(p.read_text())
            tot = sum(np.array(c[0]) for c in r["confusion"].values())
            print(f"{key:30s} {split:11s} {p.stem[-2:]} pred_px(k) {(tot.sum(0)/1e3).astype(int)}  diag-recall {np.round(np.diag(tot)/np.maximum(tot.sum(1),1),2)}")
        print(f"   weights {np.round(r['class_weights'],2)}  train_px share {np.round(np.array(r['train_class_px'])/sum(r['train_class_px']),4)}")
        print(f"   true_px(k) {(tot.sum(1)/1e3).astype(int)}  commit {r['commit']} date {r['date']} epoch_s {np.round(r['epoch_s'])}")
r = json.loads((res/"runs8_r8"/"resnet18_8class_drone_ae_bottleneck_within8_r8_s1.json").read_text())
print(r["train_chunks"]); print(r["variants"])
