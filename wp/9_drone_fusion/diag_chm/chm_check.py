"""Does Meta / WRI canopy height (1 m) separate trees from low vegetation on the hand-labelled drone chunks?

    python -I diag_chm/chm_check.py fetch     -> data/chm/<chunk>.tif  (uint8 metres, 255 no data; chunk UTM grid at 1 m)
    python -I diag_chm/chm_check.py score     -> diag_chm/chm_by_class.csv, chm_separability.csv

fetch: only the grid (CRS, affine, size) goes to Earth Engine, as in fusion.fetch_ee.
score: every labelled pixel of the stored tiles (data/tiles8, hand 8-class labels) gets the canopy height of
the 1 m cell it falls in. Per site and chunk: height histogram per class; AUC of height for trees (mangrove +
other tree) against low vegetation, and for mangrove against other tree; best single threshold and its accuracy
(classes weighted equally). AUC is computed from the histograms (ties count half).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG))
sys.path.insert(0, str(PKG.parents[1] / "src"))
DATA = PKG / "data"
OUT = Path(__file__).parent
CLASSES = ["mangrove", "other tree", "low vegetation", "water", "bare soil / mud", "building", "road / impervious", "car"]
BLK, NB = 1024, 64


def fetch():
    from fusion.fetch_ee import chunk_grid, ee_grid
    from mangrove_embed.extract import _with_retry
    import ee
    ee.Initialize(project="intricate-web-334523")
    img = (ee.ImageCollection("projects/sat-io/open-datasets/facebook/meta-canopy-height").mosaic().unmask(255)
           .rename("chm").toUint8())
    (DATA / "chm").mkdir(exist_ok=True)
    for c in json.loads((DATA / "chunks8.json").read_text()):
        dst = DATA / "chm" / f"{c['name']}.tif"
        if dst.exists():
            continue
        x0, y1, W, H = chunk_grid(c["bounds"], 1, 2)
        arr = np.zeros((H, W), np.uint8)
        for r in range(0, H, BLK):
            for cc in range(0, W, BLK):
                w, h = min(BLK, W - cc), min(BLK, H - r)
                a = _with_retry(lambda: ee.data.computePixels({"expression": img, "fileFormat": "NUMPY_NDARRAY",
                                                               "grid": ee_grid(c["crs"], x0 + cc, y1 - r, w, h, 1)}))
                arr[r:r + h, cc:cc + w] = a["chm"]
        with rasterio.open(dst, "w", driver="GTiff", width=W, height=H, count=1, dtype="uint8", crs=c["crs"],
                           transform=from_origin(x0, y1, 1, 1), compress="deflate") as d:
            d.write(arr, 1)
        print(c["name"], (W, H), f"valid {100 * (arr < 255).mean():.1f}%", flush=True)


def auc(pos, neg):
    """P(height of a random `pos` pixel > that of a random `neg` pixel), ties half; from histograms."""
    pos, neg = pos.astype(float), neg.astype(float)
    below = np.concatenate([[0], np.cumsum(neg)[:-1]])
    return float(((below + 0.5 * neg) * pos).sum() / max(pos.sum() * neg.sum(), 1))


def best_thr(pos, neg):
    """Threshold t (pos if height >= t) with the best balanced accuracy."""
    tpr = pos[::-1].cumsum()[::-1] / max(pos.sum(), 1)
    tnr = np.concatenate([[0], neg.cumsum()[:-1]]) / max(neg.sum(), 1)
    ba = (tpr + tnr) / 2
    t = int(ba.argmax())
    return t, float(ba[t])


def score():
    import csv
    hist = {}
    for c in json.loads((DATA / "chunks8.json").read_text()):
        root = DATA / "tiles8" / c["name"]
        meta = json.loads((root / "meta.json").read_text())
        lab = np.load(root / "labels.npy", mmap_mode="r")
        pos = np.load(root / "pos.npy")
        with rasterio.open(DATA / "chm" / f"{c['name']}.tif") as s:
            chm, T = s.read(1), s.transform
        h = np.zeros((8, NB + 1), np.int64)                       # last bin = no canopy-height data
        T_ = lab.shape[1]
        off = (np.arange(T_) + 0.5) * meta["res"]
        for i, (r0, c0) in enumerate(pos):
            ys = meta["top"] - (r0 * meta["res"] + off)
            xs = meta["left"] + (c0 * meta["res"] + off)
            rr = np.clip(((T.f - ys) / 1).astype(int), 0, chm.shape[0] - 1)
            cc = np.clip(((xs - T.c) / 1).astype(int), 0, chm.shape[1] - 1)
            hh = chm[rr][:, cc]
            hh = np.where(hh == 255, NB, np.minimum(hh, NB - 1))
            y = np.asarray(lab[i])
            ok = y < 8
            np.add.at(h, (y[ok], hh[ok]), 1)
        hist[(meta["site"], c["name"])] = h
    sites = sorted({s for s, _ in hist})
    groups = {("all", "all"): sum(hist.values()), **{(s, "all"): sum(v for (ss, _), v in hist.items() if ss == s) for s in sites}, **hist}
    with open(OUT / "chm_by_class.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["site", "chunk", "class", "labelled_px", "no_height_data_pct", "mean_m", "median_m", "p10_m", "p90_m", "share_ge_2m", "share_ge_5m"])
        for (s, n), h in groups.items():
            for k, name in enumerate(CLASSES):
                v = h[k, :NB]
                if h[k].sum() == 0:
                    continue
                cdf = v.cumsum() / max(v.sum(), 1)
                q = lambda p: int(np.searchsorted(cdf, p))
                w.writerow([s, n, name, int(h[k].sum()), f"{100 * h[k, NB] / h[k].sum():.1f}", f"{(v * np.arange(NB)).sum() / max(v.sum(), 1):.2f}",
                            q(0.5), q(0.1), q(0.9), f"{v[2:].sum() / max(v.sum(), 1):.3f}", f"{v[5:].sum() / max(v.sum(), 1):.3f}"])
    with open(OUT / "chm_separability.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["site", "chunk", "pair", "pos_px", "neg_px", "auc", "best_threshold_m", "balanced_accuracy"])
        for (s, n), h in groups.items():
            v = h[:, :NB]
            for pair, p_, n_ in (("tree (mangrove + other tree) vs low vegetation", v[0] + v[1], v[2]),
                                 ("other tree vs low vegetation", v[1], v[2]), ("mangrove vs low vegetation", v[0], v[2]),
                                 ("other tree vs mangrove", v[1], v[0]), ("building vs bare soil + road", v[5], v[4] + v[6])):
                if p_.sum() < 10000 or n_.sum() < 10000:
                    continue
                t, ba = best_thr(p_, n_)
                w.writerow([s, n, pair, int(p_.sum()), int(n_.sum()), f"{auc(p_, n_):.3f}", t, f"{ba:.3f}"])
    print(open(OUT / "chm_separability.csv").read())
    print("".join(l for l in open(OUT / "chm_by_class.csv") if ",all," in l or l.startswith("site")))


if __name__ == "__main__":
    {"fetch": fetch, "score": score}[sys.argv[1]]()
