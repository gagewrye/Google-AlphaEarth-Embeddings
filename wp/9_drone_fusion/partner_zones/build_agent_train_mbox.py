"""Agent training cache with mangrove from the partner boxes (Gage, 2026-12-24: "turn all other tree inside the mangrove
bounding boxes to mangrove").
usage: build_agent_train_mbox.py  -> <wp9>/data/agentz_mbox/{y8.npy, meta.json; image / fine / ae.npy hard links to data/agentz}
                                     and agent_label/<dir>/tif/<zone>_agent_labels_mbox.tif (class + 1, 0 = no label)
Refuses to run if the folder or a tif exists. Private partner data.

Boxes: eda/out/boxes.csv (chip pixel rectangles, 0.3 m) placed with eda/out/chips.csv, as in box_check.py.
Rule, per pixel of the agent label tif (1 = mangrove pre-label under an agent tree patch, 2 = other tree):
  inside a box:   1 or 2 -> mangrove
  outside a box:  2 stays other tree; 1 -> no label in the cache (as in data/agentz), unchanged in the tif
Everything else is unchanged. meta.json adds per-tile box share and the pixel counts."""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd, rasterio
from rasterio.windows import Window
sys.path.insert(0, str(Path(__file__).parent))
from ae_common import PKG, ROOT
SRC, OUT = PKG / "data" / "agentz", PKG / "data" / "agentz_mbox"
assert not OUT.exists(), f"{OUT} exists"
meta = json.loads((SRC / "meta.json").read_text())
b = pd.read_csv(ROOT / "eda/out/boxes.csv", dtype={"chip": str}).merge(
    pd.read_csv(ROOT / "eda/out/chips.csv", dtype={"chip": str})[["zone", "chip", "x0", "y1"]], on=["zone", "chip"])
S = meta["size"]
y8 = np.full((len(meta["tiles"]), S, S), 255, np.uint8)
stats = {}
for d, zone in sorted({(t["dir"], t["zone"]) for t in meta["tiles"]}):
    src = ROOT / "agent_label" / d / "tif" / f"{zone}_agent_labels.tif"
    dst = src.with_name(f"{zone}_agent_labels_mbox.tif")
    assert not dst.exists(), dst
    with rasterio.open(src) as s:
        lab, prof, tags, L, T = s.read(1), s.profile, s.tags(), s.bounds.left, s.bounds.top
        cmap = s.colormap(1) if s.colorinterp[0].name == "palette" else None
    box = np.zeros(lab.shape, bool)
    for r in b[b.zone == zone].itertuples():
        c0, c1 = int(round((r.x0 + 0.3 * r.xmin - L) / 0.3)), int(round((r.x0 + 0.3 * r.xmax - L) / 0.3))
        r0, r1 = int(round((T - (r.y1 - 0.3 * r.ymin)) / 0.3)), int(round((T - (r.y1 - 0.3 * r.ymax)) / 0.3))
        box[max(r0, 0):max(r1, 0), max(c0, 0):max(c1, 0)] = True
    new = lab.copy()
    new[box & (lab == 2)] = 1
    st = dict(tree_px=int((lab == 2).sum()), tree_to_mangrove_px=int((box & (lab == 2)).sum()),
              prelabel_mangrove_in_box_px=int((box & (lab == 1)).sum()), prelabel_mangrove_outside_px=int((~box & (lab == 1)).sum()),
              labelled_px=int((lab > 0).sum()), box_px_labelled=int((box & (lab > 0)).sum()), tiles=0, tiles_with_mangrove=0)
    with rasterio.open(dst, "w", **prof) as o:
        o.write(new, 1)
        if cmap: o.write_colormap(1, cmap)
        o.update_tags(**tags, mbox="other tree inside the partner mangrove boxes set to mangrove (build_agent_train_mbox.py)")
    for i, t in enumerate(meta["tiles"]):
        if t["dir"] != d: continue
        sl = (slice(t["y"], t["y"] + S), slice(t["x"], t["x"] + S))
        v, bx = new[sl], box[sl]
        c = np.where(v == 0, 255, v.astype(np.int16) - 1).astype(np.uint8)
        c[(c == 0) & ~bx] = 255
        y8[i] = c
        t["box_share"] = float(bx.mean()); st["tiles"] += 1; st["tiles_with_mangrove"] += int((c == 0).any())
    stats[zone] = st
    print(zone, st, flush=True)
OUT.mkdir(parents=True)
np.save(OUT / "y8.npy", y8)
for f in ("image.npy", "fine.npy", "ae.npy"):
    os.link(SRC / f, OUT / f)
tr = np.array([t["split"] == "train" for t in meta["tiles"]])
meta.update(mangrove_rule="other tree (and the mangrove pre-label) inside the partner mangrove boxes -> mangrove; pre-label outside boxes -> no label",
            box_stats=stats, y8_px_train=[int((y8[tr] == k).sum()) for k in range(8)], y8_px_test=[int((y8[~tr] == k).sum()) for k in range(8)])
(OUT / "meta.json").write_text(json.dumps(meta, indent=1))
print("train", meta["y8_px_train"]); print("test", meta["y8_px_test"])
