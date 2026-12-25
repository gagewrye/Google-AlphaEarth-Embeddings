"""Training / test cache from the agent-labelled tiles of Zones 190-193 for the WP9 trainer (fusion.external AgentTiles).
usage: build_agent_train.py   -> <wp9>/data/agentz/{image.npy, y8.npy, fine.npy, ae.npy, meta.json}
Refuses to run if the folder exists. Private partner data: the cache stays under the gitignored data folder.

One entry per 512 px tile (0.3 m). Sources: agent_label/<dir>/tif/<zone>_agent_labels.tif (class + 1, 0 = no label),
<zone>_agent_fine.tif (code index + 1, tag CODES), <zone>_tiles.geojson is not needed: tiles come from <dir>/index.json.
8-class label: class - 1, 255 where no label. Mangrove (class 0) is set to 255: in these files it is the old model
pre-label under an agent TREE patch, not something an agent checked.
Fine label: index into FINE below, 255 elsewhere. PLANT and DEAD fold into TREE, TANK into BUILD, ROCK into CLEAR (too few
tiles); ignore codes, MIX and UNSURE are 255.
Split: Zone 190 (z190_a, version 4 pipeline with reviewers) is the test set; Zones 191-193 train.
AlphaEarth 2024 raw values at the centres of the 32 px cells of each tile (tiles sit on the 512 px grid)."""
import json, sys
from pathlib import Path
import numpy as np, rasterio
from rasterio.windows import Window
sys.path.insert(0, str(Path(__file__).parent))
from ae_common import AERaster, PKG, ROOT
OUT = PKG / "data" / "agentz"
assert not OUT.exists(), f"{OUT} exists"
DIRS = [("z190_a", "Zone_190", "test"), ("z191_b", "Zone_191", "train"), ("z192_b", "Zone_192", "train"), ("z193_b", "Zone_193", "train")]
FINE = ["TREE", "SHRUB", "SAVANNA", "PAST", "CROP", "MARSH", "FLOAT", "WATER", "POND", "MUD", "CLEAR", "TRACK", "YARD", "BUILD", "ROAD", "PAVE", "CAR"]
PARENT = [1, 2, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 4, 5, 6, 6, 7]
FOLD = {"PLANT": "TREE", "DEAD": "TREE", "TANK": "BUILD", "ROCK": "CLEAR"}
S = 512
img, y8, fine, aes, tiles = [], [], [], [], []
for d, zone, split in DIRS:
    A = ROOT / "agent_label" / d
    idx = json.loads((A / "index.json").read_text()); idx = idx["tiles"] if isinstance(idx, dict) else idx
    with rasterio.open(ROOT / f"pairs_v3/{zone}/image.tif") as src, rasterio.open(A / f"tif/{zone}_agent_labels.tif") as l8, \
         rasterio.open(A / f"tif/{zone}_agent_fine.tif") as lf:
        lut = np.full(256, 255, np.uint8)
        for v, c in json.loads(lf.tags()["CODES"]).items():     # {"1": "TREE", ...}: raster value -> code
            c = FOLD.get(c, c)
            if c in FINE: lut[int(v)] = FINE.index(c)
        ae = AERaster(ROOT / f"ae/{zone}_ae2024.tif", np.zeros(64, np.float32), np.ones(64, np.float32))
        for e in idx:
            t = e["tile"] if isinstance(e, dict) else e
            m = json.loads((A / f"{t}.json").read_text()); x, y = m["x"], m["y"]
            assert x % 32 == 0 and y % 32 == 0
            w = Window(x, y, S, S)
            a = src.read([1, 2, 3], window=w)
            if a.shape != (3, S, S): continue
            v = l8.read(1, window=w); c8 = np.where(v == 0, 255, v.astype(np.int16) - 1).astype(np.uint8); c8[c8 == 0] = 255
            img.append(a); y8.append(c8); fine.append(lut[lf.read(1, window=w)]); aes.append(ae.cell_map(src, x, y, S, 1).astype(np.float32))
            tiles.append(dict(tile=t, zone=zone, dir=d, split=split, x=x, y=y))
OUT.mkdir(parents=True)
img, y8, fine, aes = np.stack(img), np.stack(y8), np.stack(fine), np.stack(aes)
np.save(OUT / "image.npy", img); np.save(OUT / "y8.npy", y8); np.save(OUT / "fine.npy", fine); np.save(OUT / "ae.npy", aes)
tr = np.array([t["split"] == "train" for t in tiles])
meta = dict(res=0.3, ae_year=2024, size=S, fine=FINE, parent=PARENT, fold=FOLD, tiles=tiles,
            n_train=int(tr.sum()), n_test=int((~tr).sum()), ae_finite_share=float(np.isfinite(aes).mean()),
            y8_px_train=[int((y8[tr] == k).sum()) for k in range(8)], y8_px_test=[int((y8[~tr] == k).sum()) for k in range(8)],
            fine_px_train=[int((fine[tr] == k).sum()) for k in range(len(FINE))], fine_px_test=[int((fine[~tr] == k).sum()) for k in range(len(FINE))],
            fine_tiles_train=[int((fine[tr] == k).any((1, 2)).sum()) for k in range(len(FINE))],
            fine_tiles_test=[int((fine[~tr] == k).any((1, 2)).sum()) for k in range(len(FINE))])
(OUT / "meta.json").write_text(json.dumps(meta, indent=1))
print({k: v for k, v in meta.items() if k != "tiles"})
