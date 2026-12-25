"""Per-chunk hand-label class shares (from data/tiles8/<chunk>/meta.json) for old-9, new-11 and test chunks."""
import json
from pathlib import Path
import numpy as np, pandas as pd, yaml
cfg = yaml.safe_load(open("config.yaml"))
old = json.loads(Path("results/runs8/resnet18_8class_drone_within8_s0.json").read_text())["train_chunks"]
new = json.loads(Path("results/runs8_r8/resnet18_8class_drone_within8_r8_s0.json").read_text())["train_chunks"]
test = cfg["splits8"]["within8"]["test"]
CL = ["mangrove","other_tree","low_veg","water","bare","building","road","car"]
rows = []
for c in sorted(set(old) | set(new) | set(test)):
    m = json.loads((Path("data/tiles8")/c/"meta.json").read_text())
    px = np.array(m["tile_class_px"], float)
    grp = "test" if c in test else ("old9" if c in old else "new11")
    rows.append(dict(chunk=c, group=grp, site=m["site"], n_tiles=m["n_tiles"], labelled_px=int(px.sum()),
                     **{f"{k}_%": round(100*v/px.sum(), 2) for k, v in zip(CL, px)}, building_px=int(px[5]), road_px=int(px[6])))
df = pd.DataFrame(rows).sort_values(["group","site","chunk"])
pd.set_option("display.width", 250)
print(df.to_string(index=False))
g = df.groupby("group")[["labelled_px","building_px","road_px"]].sum()
g["building_%"] = (100*g.building_px/g.labelled_px).round(3); g["road_%"] = (100*g.road_px/g.labelled_px).round(3)
print(g)
print("meta keys:", list(m.keys()))
df.to_csv("diag_building/chunk_class_shares.csv", index=False)
