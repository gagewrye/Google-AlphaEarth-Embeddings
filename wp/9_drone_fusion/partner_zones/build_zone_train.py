"""Training / test cache from the hand relabel of Zone 189 for the WP9 trainer (fusion.external ZoneCrops).
usage: build_zone_train.py   -> <wp9>/data/zone189/{image.npy, label_train.npy, label_test.npy, ae.npy, cells_c*.npy, meta.json}
Refuses to run if the folder exists. Private partner data: the cache stays under the gitignored data folder.

Label = qc_189/normalised (class index, 255 ignore) with these set to ignore:
  pylons   qc_189/pylon_mask.npy (qc_pylons.py)
  clouds   two cloud patches and one cloud shadow (boxes below)
  bare     bare-soil pixels inside the box of the rectangular fill that spills over vegetation
  town     the dense town block, where buildings are still model output
Test blocks (never trained on; a 256 px band round them is ignored in the training label):
  north-east river bend with mangrove, and the east-bank village (buildings, road, trees).
AlphaEarth 2024 is sampled (bilinear, raw values) at the centres of the 32 px cells of the zone grid; training crops
start at multiples of 32 px, and predict_ae.py windows do too, so the cells are the ones prediction uses."""
import json, sys
from pathlib import Path
import numpy as np, rasterio
sys.path.insert(0, str(Path(__file__).parent))
from ae_common import AERaster, PKG, ROOT
OUT = PKG / "data" / "zone189"
assert not OUT.exists(), f"{OUT} exists"
BOXES = dict(  # x0, y0, x1, y1 in zone pixels
    cloud_a=(12600, 19050, 16850, 21200), cloud_b=(19500, 20800, 20600, 22600), cloud_shadow=(17940, 22480, 19850, 24330),
    town=(0, 20400, 5700, 28700))
BARE_BOX = (17100, 3000, 19500, 4800)
TEST = dict(ne_bend=(31000, 0, 39040, 9200), east_village=(31500, 15000, 39040, 20800))
BUF = 256
with rasterio.open(ROOT / "qc_189/normalised/Zone_189/labels.tif") as s: lab = s.read(1)
H, W = lab.shape
lab[np.load(ROOT / "qc_189/pylon_mask.npy")] = 255
for x0, y0, x1, y1 in BOXES.values(): lab[y0:y1, x0:x1] = 255
x0, y0, x1, y1 = BARE_BOX
v = lab[y0:y1, x0:x1]; v[v == 4] = 255
test = np.full_like(lab, 255); train = lab.copy()
for x0, y0, x1, y1 in TEST.values():
    test[y0:y1, x0:x1] = lab[y0:y1, x0:x1]
    train[max(y0 - BUF, 0):y1 + BUF, max(x0 - BUF, 0):x1 + BUF] = 255
OUT.mkdir(parents=True)
np.save(OUT / "label_train.npy", train); np.save(OUT / "label_test.npy", test)
with rasterio.open(ROOT / "pairs_v3/Zone_189/image.tif") as src:
    np.save(OUT / "image.npy", src.read([1, 2, 3]))
    ae = AERaster(ROOT / "ae/Zone_189_ae2024.tif", np.zeros(64, np.float32), np.ones(64, np.float32))
    assert ae.valid_share > 0.999, ae.valid_share
    n_r, n_c = H // 32, W // 32
    cols, rows = np.meshgrid((np.arange(n_c) + 0.5) * 32, (np.arange(n_r) + 0.5) * 32)
    t = src.transform
    np.save(OUT / "ae.npy", ae.sample(src.crs, t.c + cols * t.a, t.f + rows * t.e).astype(np.float32))
px = {}
for k in range(8):   # 32 px cells of the training label holding at least 64 px of class k: crop centres are drawn from them
    m = (train[:n_r * 32, :n_c * 32] == k).reshape(n_r, 32, n_c, 32).sum((1, 3)) >= 64
    np.save(OUT / f"cells_c{k}.npy", np.argwhere(m).astype(np.int32))
    px[k] = [int((train == k).sum()), int((test == k).sum()), int(m.sum())]
meta = dict(shape=[H, W], res=0.3, ae_year=2024, boxes_ignored=BOXES, bare_box=BARE_BOX, test_blocks=TEST, buffer_px=BUF,
            class_px_train_test_cells=px, ignored_share_of_labelled=float(((lab == 255).sum() - 17714242) / 1231565758))
(OUT / "meta.json").write_text(json.dumps(meta, indent=1)); print(json.dumps(meta, indent=1))
