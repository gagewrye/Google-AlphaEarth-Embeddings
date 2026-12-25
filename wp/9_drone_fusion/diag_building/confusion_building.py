"""Building row (where true building goes, % of true building px) and building column (what predicted building
really is, px) on the Jamaica test chunks, per model / split / seed, from diag_building/eval_ckpt.json."""
import json
import numpy as np, pandas as pd
CL = ["mangrove", "other_tree", "low_veg", "water", "bare", "building", "road", "car"]
cms = json.loads(open("diag_building/eval_ckpt.json").read())
rows = []
for k, cm in cms.items():
    if k.endswith("head_bias"): continue
    name, group, var = k.split("|")
    if group != "test_jamaica": continue
    c = np.array(cm, float)
    model = name.split("8class_")[1].rsplit("_within8", 1)[0]; split = "within8_r8" if "_r8_" in name else "within8"
    r = dict(model=model, split=split, seed=name[-1], variant=var)
    r.update({f"row_{n}%": round(100 * c[5, j] / c[5].sum(), 1) for j, n in enumerate(CL)})
    r.update({f"col_{n}_kpx": round(c[i, 5] / 1e3) for i, n in enumerate(CL)})
    rows.append(r)
df = pd.DataFrame(rows).sort_values(["model", "variant", "split", "seed"])
df.to_csv("diag_building/confusion_building_jamaica.csv", index=False)
pd.set_option("display.width", 300); print(df.to_string(index=False))
