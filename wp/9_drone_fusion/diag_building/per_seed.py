"""Per-seed building IoU / recall / precision from the existing run JSONs (no new evaluation)."""
import json, sys
from pathlib import Path
import numpy as np
res = Path("results")
MODELS = {"drone": "runs8", "drone_ae_bottleneck": "runs8", "drone_ae_bottleneck_drop0.3": "runs8_r7"}
CL = ["mangrove","other tree","low veg","water","bare","building","road","car"]
rows = []
for key, old in MODELS.items():
    for split, sub in (("within8", old), ("within8_r8", "runs8_r8")):
        for p in sorted((res/sub).glob(f"resnet18_8class_{key}_{split}_s?.json")):
            r = json.loads(p.read_text())
            for site, cmsl in r["confusion"].items():
                for vi, var in enumerate(r["variants"]):
                    if var not in ("base", "mean"): continue
                    c = np.array(cmsl[vi], dtype=float)
                    tp = c[5,5]; gt = c[5].sum(); pr = c[:,5].sum()
                    iou = tp/(gt+pr-tp) if gt+pr-tp>0 else np.nan
                    rec = tp/gt if gt else np.nan; prec = tp/pr if pr else np.nan
                    # where building GT goes (rows) and where predicted building comes from (cols)
                    fn = {CL[j]: round(c[5,j]/gt,3) for j in range(8) if j!=5 and gt and c[5,j]/gt>0.02}
                    fp = {CL[i]: int(c[i,5]) for i in range(8) if i!=5 and c[i,5]>5000}
                    rows.append((key, split, p.stem[-2:], site, var, round(iou,3), round(rec,3), round(prec,3), int(gt), int(pr), fn, fp))
import pandas as pd
df = pd.DataFrame(rows, columns="model split seed site var iou recall precision gt_px pred_px fn_share fp_px".split())
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 120); pd.set_option("display.max_rows", 500)
print(df[df.site=="jamaica"].to_string())
print(df[df.site!="jamaica"][["model","split","seed","site","var","iou","gt_px","pred_px"]].head(10).to_string())
df.to_csv("diag_building/per_seed_building.csv", index=False)
print(json.loads(next((res/"runs8_r8").glob("*.json")).read_text()).keys())
