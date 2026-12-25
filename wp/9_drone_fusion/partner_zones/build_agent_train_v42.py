"""Agent cache from the guideline 4.2 production relabel of Zones 190-193 (agent_label/z19X_v42), same tiles and order as data/agentz.
usage: build_agent_train_v42.py -> <wp9>/data/agentz_v42/{y8.npy, fine.npy, meta.json; image / ae.npy hard links to data/agentz}
                                   <wp9>/data/agentz_both/{y8.npy, meta.json; image / fine / ae.npy hard links}
Refuses to run if either folder exists. Private partner data: both stay under the gitignored data folder.

agentz_v42. 8-class label from <dir>/tif/<zone>_agent_labels_mbox.tif (class + 1, 0 = no label; other tree inside the partner
mangrove boxes already set to mangrove). As in data/agentz_mbox, mangrove outside a box (the model pre-label under an agent
tree patch) is no label. Fine codes from <zone>_agent_fine.tif (tag CODES), PLANT and DEAD folded into TREE; the 13 codes
and parents of data/agentz_v2. Train = Zones 191-193, test = Zone 190 (all labelled pixels, one labeller, model prior shown).
agentz_both. Train tiles as agentz_v42. Test tiles: a pixel is kept only where data/agentz_v2 (guideline 3.3 first label that a
blind second labeller confirmed) and agentz_v42 give the same class, so a score on it does not depend on which guideline
drew the line between tree, low vegetation, bare and road."""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd, rasterio
sys.path.insert(0, str(Path(__file__).parent))
from ae_common import PKG, ROOT
SRC, OLD, OUT, BOTH = PKG / "data" / "agentz", PKG / "data" / "agentz_v2", PKG / "data" / "agentz_v42", PKG / "data" / "agentz_both"
assert not OUT.exists() and not BOTH.exists(), "cache exists"
FINE = ["TREE", "GRASS", "CROP", "MARSH", "FLOAT", "WATER", "POND", "BARE", "TRACK", "BUILD", "ROAD", "PAVE", "CAR"]
PARENT = [1, 2, 2, 2, 3, 3, 3, 4, 4, 5, 6, 6, 7]; FOLD = {"PLANT": "TREE", "DEAD": "TREE"}
meta = json.loads((SRC / "meta.json").read_text()); S = meta["size"]; N = len(meta["tiles"])
b = pd.read_csv(ROOT / "eda/out/boxes.csv", dtype={"chip": str}).merge(
    pd.read_csv(ROOT / "eda/out/chips.csv", dtype={"chip": str})[["zone", "chip", "x0", "y1"]], on=["zone", "chip"])
y8 = np.full((N, S, S), 255, np.uint8); fine = np.full((N, S, S), 255, np.uint8)
for zone in sorted({t["zone"] for t in meta["tiles"]}):
    d = f"z{zone[-3:]}_v42"; T = ROOT / "agent_label" / d / "tif"
    with rasterio.open(T / f"{zone}_agent_labels_mbox.tif") as s: lab, L, Tp = s.read(1), s.bounds.left, s.bounds.top
    with rasterio.open(T / f"{zone}_agent_fine.tif") as s: fl, codes = s.read(1), json.loads(s.tags()["CODES"])
    lut = np.full(256, 255, np.uint8)
    for v, c in codes.items():
        c = FOLD.get(c, c)
        if c in FINE: lut[int(v)] = FINE.index(c)
    box = np.zeros(lab.shape, bool)
    for r in b[b.zone == zone].itertuples():
        c0, c1 = int(round((r.x0 + 0.3 * r.xmin - L) / 0.3)), int(round((r.x0 + 0.3 * r.xmax - L) / 0.3))
        r0, r1 = int(round((Tp - (r.y1 - 0.3 * r.ymin)) / 0.3)), int(round((Tp - (r.y1 - 0.3 * r.ymax)) / 0.3))
        box[max(r0, 0):max(r1, 0), max(c0, 0):max(c1, 0)] = True
    for i, t in enumerate(meta["tiles"]):
        if t["zone"] != zone: continue
        assert (ROOT / "agent_label" / d / f"{t['tile']}.json").exists()
        sl = (slice(t["y"], t["y"] + S), slice(t["x"], t["x"] + S)); v = lab[sl]
        c = np.where(v == 0, 255, v.astype(np.int16) - 1).astype(np.uint8); c[(c == 0) & ~box[sl]] = 255
        y8[i] = c; fine[i] = lut[fl[sl]]; t["dir"] = d
tr = np.array([t["split"] == "train" for t in meta["tiles"]]); cnt = lambda a, m, n: [int((a[m] == k).sum()) for k in range(n)]
for k in ("box_stats", "fold", "test_rule", "test_px_kept", "test_px_before"): meta.pop(k, None)
meta.update(fine=FINE, parent=PARENT, fold=FOLD, guideline="4.2", source="agent_label/z19X_v42 production relabel, <zone>_agent_labels_mbox.tif",
            mangrove_rule="mangrove only inside the partner mangrove boxes; the pre-label outside boxes -> no label",
            y8_px_train=cnt(y8, tr, 8), y8_px_test=cnt(y8, ~tr, 8), fine_px_train=cnt(fine, tr, len(FINE)), fine_px_test=cnt(fine, ~tr, len(FINE)),
            fine_tiles_train=[int((fine[tr] == k).any((1, 2)).sum()) for k in range(len(FINE))], fine_tiles_test=[int((fine[~tr] == k).any((1, 2)).sum()) for k in range(len(FINE))])
OUT.mkdir(parents=True); np.save(OUT / "y8.npy", y8); np.save(OUT / "fine.npy", fine)
for f in ("image.npy", "ae.npy"): os.link(SRC / f, OUT / f)
(OUT / "meta.json").write_text(json.dumps(meta, indent=1))
print("v42 train", meta["y8_px_train"]); print("v42 test ", meta["y8_px_test"])
old = np.load(OLD / "y8.npy"); om = json.loads((OLD / "meta.json").read_text())
assert [t["tile"] for t in om["tiles"]] == [t["tile"] for t in meta["tiles"]]
yb = y8.copy(); te = ~tr; n_old = int((old[te] != 255).sum()); n_new = int((y8[te] != 255).sum())
sub = yb[te]; sub[old[te] != sub] = 255; yb[te] = sub
meta.update(test_rule="Zone 190 test tiles: pixels where data/agentz_v2 (3.3 label confirmed by a blind labeller) and agentz_v42 (4.2 label) give the same class",
            test_px_kept=int((yb[te] != 255).sum()), test_px_old_consensus=n_old, test_px_v42=n_new, y8_px_test=cnt(yb, te, 8))
BOTH.mkdir(parents=True); np.save(BOTH / "y8.npy", yb)
for f in ("image.npy", "ae.npy"): os.link(SRC / f, BOTH / f)
os.link(OUT / "fine.npy", BOTH / "fine.npy"); (BOTH / "meta.json").write_text(json.dumps(meta, indent=1))
print("both test", meta["y8_px_test"], "kept", meta["test_px_kept"], "of old consensus", n_old, "of 4.2", n_new)
