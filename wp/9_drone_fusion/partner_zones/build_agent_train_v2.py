"""Agent cache for guideline version 4 codes (Gage, 2026-12-24: bundle the fine codes two labellers cannot reproduce).
usage: build_agent_train_v2.py -> <wp9>/data/agentz_v2/{y8.npy, fine.npy, meta.json; image / ae.npy hard links}. Refuses if it exists.
y8: data/agentz_mbox (tree inside the partner mangrove boxes = mangrove). Fine codes merged from data/agentz_mbox fine.npy:
SHRUB, SAVANNA, PAST -> GRASS; MUD, CLEAR (with ROCK), YARD -> BARE; BUILD already holds TANK; TREE already holds PLANT, DEAD.
Zone 190 test tiles: 8-class label kept only where the blind second labeller (agent_label/blind_b) gave the same parent
class, fine code only where both gave the same version 4 code."""
import json, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from ae_common import PKG, ROOT
V4 = {"SHRUB": "GRASS", "SAVANNA": "GRASS", "PAST": "GRASS", "MUD": "BARE", "CLEAR": "BARE", "YARD": "BARE", "ROCK": "BARE", "TANK": "BUILD", "PLANT": "TREE", "DEAD": "TREE"}
FINE = ["TREE", "GRASS", "CROP", "MARSH", "FLOAT", "WATER", "POND", "BARE", "TRACK", "BUILD", "ROAD", "PAVE", "CAR"]
PARENT = [1, 2, 2, 2, 3, 3, 3, 4, 4, 5, 6, 6, 7]
SRC, OUT = PKG / "data" / "agentz_mbox", PKG / "data" / "agentz_v2"
assert not OUT.exists(), f"{OUT} exists"
meta = json.loads((SRC / "meta.json").read_text())
lut = np.full(256, 255, np.uint8)
for i, c in enumerate(meta["fine"]): lut[i] = FINE.index(V4.get(c, c))
y8 = np.load(SRC / "y8.npy").copy(); fine = lut[np.load(SRC / "fine.npy")]
A = ROOT / "agent_label"; n0 = n1 = f0 = f1 = 0
for i, t in enumerate(meta["tiles"]):
    if t["split"] != "test": continue
    pm = np.load(A / t["dir"] / f"{t['tile']}_patches.npy")
    a = json.loads((A / t["dir"] / f"{t['tile']}_labels.json").read_text())["labels"]
    b = json.loads((A / "blind_b" / f"{t['tile']}_labels_B.json").read_text())["labels"]
    code = lambda L, k: V4.get(L.get(k, ""), L.get(k, ""))
    par = lambda c: PARENT[FINE.index(c)] if c in FINE else None
    bad = [int(k) for k in a if par(code(a, k)) is None or par(code(a, k)) != par(code(b, k))]
    badf = [int(k) for k in a if code(a, k) not in FINE or code(a, k) != code(b, k)]
    n0 += int((y8[i] != 255).sum()); f0 += int((fine[i] != 255).sum())
    y8[i][np.isin(pm, bad)] = 255; fine[i][np.isin(pm, badf)] = 255
    n1 += int((y8[i] != 255).sum()); f1 += int((fine[i] != 255).sum())
OUT.mkdir(parents=True); np.save(OUT / "y8.npy", y8); np.save(OUT / "fine.npy", fine)
for f in ("image.npy", "ae.npy"): os.link(SRC / f, OUT / f)
tr = np.array([t["split"] == "train" for t in meta["tiles"]]); cnt = lambda a, m, n: [int((a[m] == k).sum()) for k in range(n)]
meta.update(fine=FINE, parent=PARENT, fold=V4, guideline="4.0",
            test_rule="Zone 190 test tiles: patches where the blind second label has the same parent class; fine code where both version 4 codes agree",
            test_px_kept=n1, test_px_before=n0, test_fine_px_kept=f1, test_fine_px_before=f0,
            y8_px_train=cnt(y8, tr, 8), y8_px_test=cnt(y8, ~tr, 8), fine_px_train=cnt(fine, tr, len(FINE)), fine_px_test=cnt(fine, ~tr, len(FINE)),
            fine_tiles_train=[int((fine[tr] == k).any((1, 2)).sum()) for k in range(len(FINE))], fine_tiles_test=[int((fine[~tr] == k).any((1, 2)).sum()) for k in range(len(FINE))])
(OUT / "meta.json").write_text(json.dumps(meta, indent=1))
print("test 8-class kept %.3f, fine kept %.3f" % (n1 / n0, f1 / f0)); print(dict(zip(FINE, meta["fine_tiles_train"]))); print(dict(zip(FINE, meta["fine_tiles_test"])))
