"""Building IoU per run (Jamaica test, embedding present / missing) for the original runs and the diagnostic
extra seeds, and the share of runs whose building class is dead (zero building predictions at every site)."""
import json
from pathlib import Path
import numpy as np, pandas as pd
src = [("results/runs8", "orig"), ("results/runs8_r7", "orig"), ("results/runs8_r8", "orig"), ("diag_building/results/runs", "diag")]
rows = []
for d, tag in src:
    for p in sorted(Path(d).glob("resnet18_8class_drone*_within8*_s*.json")):
        r = json.loads(p.read_text())
        model = r["name"].split("8class_")[1].split("_within8")[0]
        if model not in ("drone", "drone_ae_bottleneck", "drone_ae_bottleneck_drop0.3"): continue
        n = len(r["train_chunks"])
        row = dict(source=tag, model=model, split=r["split"], train_chunks=n, seed=r["seed"])
        tot = 0
        for site, cms in r["confusion"].items():
            for var in ("base", "mean"):
                if var not in r["variants"]: continue
                c = np.array(cms[r["variants"].index(var)], float); tp = c[5, 5]
                row[f"{site[:3]}_{var}_bld_iou"] = round(tp / max(c[5].sum() + c[:, 5].sum() - tp, 1), 3)
                if var == "base": tot += c[:, 5].sum()
        row["bld_pred_px_all_sites"] = int(tot); row["dead_building"] = tot < 1000
        rows.append(row)
df = pd.DataFrame(rows).sort_values(["model", "train_chunks", "seed", "source"])
df.to_csv("diag_building/seed_table.csv", index=False)
pd.set_option("display.width", 250); print(df.to_string(index=False))
g = df.groupby(["model", "train_chunks"]).agg(runs=("seed", "size"), dead=("dead_building", "sum"),
        jam_iou_mean=("jam_base_bld_iou", "mean"), jam_iou_sd=("jam_base_bld_iou", "std"))
alive = df[~df.dead_building].groupby(["model", "train_chunks"]).jam_base_bld_iou.agg(["mean", "std", "size"]).round(3)
print(g.round(3)); print("excluding dead runs:"); print(alive)
