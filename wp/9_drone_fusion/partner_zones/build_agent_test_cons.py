"""Consensus test set for Zone 190: data/agentz_mbox with the test tiles kept only where the blind second labeller
(agent_label/blind_b/<tile>_labels_B.json, no model prior shown) gave the same parent class as the first label.
usage: build_agent_test_cons.py -> <wp9>/data/agentz_cons/{y8.npy, meta.json; image / fine / ae.npy hard links}
Refuses to run if the folder exists. Train tiles are copied unchanged. Disputed or unsure patches -> 255 (not scored).
Fine codes of the test tiles are kept only where both labellers gave the same code (after the folds of build_agent_train)."""
import json, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from ae_common import PKG, ROOT
PARENT = {"TREE": 1, "PLANT": 1, "DEAD": 1, "SHRUB": 2, "SAVANNA": 2, "PAST": 2, "CROP": 2, "MARSH": 2, "FLOAT": 3, "WATER": 3,
          "POND": 3, "MUD": 4, "CLEAR": 4, "TRACK": 4, "YARD": 4, "ROCK": 4, "BUILD": 5, "TANK": 5, "ROAD": 6, "PAVE": 6, "CAR": 7}
SRC, OUT = PKG / "data" / "agentz_mbox", PKG / "data" / "agentz_cons"
assert not OUT.exists(), f"{OUT} exists"
meta = json.loads((SRC / "meta.json").read_text()); FOLD = meta["fold"]
y8 = np.load(SRC / "y8.npy").copy(); fine = np.load(SRC / "fine.npy").copy()
A = ROOT / "agent_label"; kept = tot = fkept = ftot = 0
for i, t in enumerate(meta["tiles"]):
    if t["split"] != "test": continue
    pm = np.load(A / t["dir"] / f"{t['tile']}_patches.npy")
    a = json.loads((A / t["dir"] / f"{t['tile']}_labels.json").read_text())["labels"]
    b = json.loads((A / "blind_b" / f"{t['tile']}_labels_B.json").read_text())["labels"]
    bad = [int(k) for k in a if PARENT.get(a[k]) != PARENT.get(b.get(k)) or a[k] not in PARENT]
    badf = [int(k) for k in a if FOLD.get(a[k], a[k]) != FOLD.get(b.get(k, ""), b.get(k))]
    lab = y8[i] != 255; tot += int(lab.sum()); ftot += int((fine[i] != 255).sum())
    y8[i][np.isin(pm, bad)] = 255; fine[i][np.isin(pm, badf)] = 255
    kept += int((y8[i] != 255).sum()); fkept += int((fine[i] != 255).sum())
OUT.mkdir(parents=True); np.save(OUT / "y8.npy", y8); np.save(OUT / "fine.npy", fine)
for f in ("image.npy", "ae.npy"): os.link(SRC / f, OUT / f)
te = np.array([t["split"] == "test" for t in meta["tiles"]])
meta.update(test_rule="Zone 190 test tiles: only patches where the blind second label has the same parent class; fine code only where both codes agree",
            test_px_kept=kept, test_px_before=tot, test_fine_px_kept=fkept, test_fine_px_before=ftot,
            y8_px_test=[int((y8[te] == k).sum()) for k in range(8)], fine_px_test=[int((fine[te] == k).sum()) for k in range(len(meta["fine"]))])
(OUT / "meta.json").write_text(json.dumps(meta, indent=1))
print("kept", kept, "of", tot, f"{kept / tot:.3f}", "fine", fkept, "of", ftot, f"{fkept / ftot:.3f}"); print(meta["y8_px_test"]); print(dict(zip(meta["fine"], meta["fine_px_test"])))
