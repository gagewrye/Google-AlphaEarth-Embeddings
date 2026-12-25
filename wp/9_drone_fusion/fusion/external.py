"""External labelled aerial data in the 8-class scheme: the FloodNet subset (Texas, UAV) and OpenEarthMap.

    python -m fusion.external oem-stats          per-file pixel size and OEM class pixels -> data/ext/oem_files.csv
    python -m fusion.external preview [--n 16]   image | label previews -> data/ext/previews (local only, never uploaded)
    python -m fusion.external convert            converted label copies under external_dir (config) and training caches
                                                 under data/ext (never overwrites an existing folder)

Training targets are 0..7 (mangrove, other tree, low vegetation, water, bare soil / mud, building, road /
impervious, car), 255 = ignore. Label files written to external_dir use target + 1 (0 = unlabelled),
the convention of the FloodNet subset.

Resolution:
  FloodNet subset  512 px tiles at 0.05 m -> 256 px at 0.1 m (the drone training resolution). Image: 2 x 2 area
                   mean. Label: the value held by at least 3 of the 4 pixels, otherwise ignore.
  OpenEarthMap     kept at its native pixel size (0.25-0.5 m; nothing is upsampled). The partner mosaics are 0.3 m
                   and the model is fed their native pixels.

Training crops are 448 px like the drone crops. A FloodNet sample is a 2 x 2 mosaic of four random 256 px tiles
(512 px) cut to 448; an OpenEarthMap sample is a random 448 px window of one image (smaller images padded with
ignore). Both get the drone flips and 90 degree turns; colour jitter is applied to every crop in data.finish().
They have no AlphaEarth embedding: a fused model gets the missing input (zeros after standardising).
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .common import IGNORE, HERE, load_config

EXT = Path(load_config()["external_dir"])           # config.yaml / config.local.yaml
FN_SRC = EXT / "floodnet" / "subset_0_05m"
FN_OUT = EXT / "floodnet" / "subset_0_1m"                 # converted copy (PNG, values 1..8, 0 unlabelled)
OEM_SRC = EXT / "openearthmap_zenodo_7223446" / "OpenEarthMap_wo_xBD"
OEM_OUT = EXT / "openearthmap_zenodo_7223446" / "schema8_native_v1"   # converted labels (GeoTIFF, values 1..8, 0 unlabelled)
CACHE = HERE / "data" / "ext"                             # training / evaluation caches (npy)

OEM_NAMES = ["background", "bareland", "rangeland", "developed space", "road", "tree", "water", "agriculture land", "building"]
# OpenEarthMap value -> training target (0..7) or IGNORE. Checked by eye on previews (see README_EXTERNAL in the report).
OEM_MAP = {0: IGNORE, 1: 4, 2: 2, 3: IGNORE, 4: 6, 5: 1, 6: 3, 7: 2, 8: 5}
OEM_MAPS = {"v1": OEM_MAP, "noagri": {**OEM_MAP, 7: IGNORE}}   # noagri: agriculture land ignored (variant arm)


def oem_lut(mapping="v1"):
    lut = np.full(256, IGNORE, np.uint8)
    for k, v in OEM_MAPS[mapping].items():
        lut[k] = v
    return lut


OEM_LUT = oem_lut("v1")
FN_LUT = np.full(256, IGNORE, np.uint8)                   # FloodNet subset label value 1..8 -> 0..7
FN_LUT[1:9] = np.arange(8)
OEM_MAX = 1024                                            # cache side; larger images are cut into pieces of at most this

# Preview colours (target index)
COLORS = {0: (0, 128, 96), 1: (34, 100, 34), 2: (170, 210, 90), 3: (40, 110, 220), 4: (200, 170, 120),
          5: (220, 40, 40), 6: (150, 150, 150), 7: (250, 220, 0), IGNORE: (0, 0, 0)}
OEM_COLORS = {0: (0, 0, 0), 1: (128, 0, 0), 2: (0, 255, 36), 3: (148, 148, 148), 4: (255, 255, 255),
              5: (34, 97, 38), 6: (0, 69, 255), 7: (75, 181, 73), 8: (222, 31, 7)}   # the dataset's own palette


def oem_split_names(split):
    names = (OEM_SRC / f"{split}.txt").read_text().split()
    return [n for n in names if (OEM_SRC / region_of(n) / "images" / n).exists() and (OEM_SRC / region_of(n) / "labels" / n).exists()]


def region_of(name):
    return name[:-4].rsplit("_", 1)[0]


def pixel_m(src):
    """Ground pixel size in metres (geographic CRSs converted at the image centre)."""
    a = abs(src.transform.a)
    if src.crs is not None and src.crs.is_geographic:
        lat = src.transform.f + src.transform.e * src.height / 2
        return a * 111320 * np.cos(np.radians(lat))
    return a


def oem_stats(argv):
    import rasterio
    out = CACHE / "oem_files.csv"
    if out.exists():
        print(f"{out} exists"); return
    rows = []
    for split in ("train", "val"):
        for n in oem_split_names(split):
            r = region_of(n)
            with rasterio.open(OEM_SRC / r / "images" / n) as im, rasterio.open(OEM_SRC / r / "labels" / n) as lb:
                lab = lb.read(1)
                assert im.shape == lb.shape, n
                rows.append(dict(split=split, region=r, name=n, h=im.shape[0], w=im.shape[1], bands=im.count,
                                 pixel_m=round(float(pixel_m(im)), 4),
                                 **{f"c{k}": int(v) for k, v in enumerate(np.bincount(lab.ravel(), minlength=9)[:9])}))
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} files -> {out}")


def colorize(lab, colors):
    out = np.zeros(lab.shape + (3,), np.uint8)
    for k, c in colors.items():
        out[lab == k] = c
    return out


def preview(argv):
    """Image | OEM label (own palette) | mapped 8-class label, for files rich in the doubtful classes."""
    import pandas as pd
    import rasterio
    from PIL import Image, ImageDraw
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4, help="files per class of interest")
    ap.add_argument("--classes", default="1,2,3,7", help="OEM values to pick files for")
    ap.add_argument("--out", default=str(CACHE / "previews"))
    a = ap.parse_args(argv)
    df = pd.read_csv(CACHE / "oem_files.csv")
    tot = df[[f"c{k}" for k in range(9)]].sum(1)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for k in map(int, a.classes.split(",")):
        share = df[f"c{k}"] / tot
        cand = df[share > 0.3]
        pick = cand.iloc[rng.choice(len(cand), min(a.n, len(cand)), replace=False)]
        for _, r in pick.iterrows():
            with rasterio.open(OEM_SRC / r.region / "images" / r["name"]) as im, rasterio.open(OEM_SRC / r.region / "labels" / r["name"]) as lb:
                img, lab = np.moveaxis(im.read([1, 2, 3]), 0, -1), lb.read(1)
            panels = [img, colorize(lab, OEM_COLORS), colorize(OEM_LUT[lab], COLORS)]
            s = 600 / img.shape[1]
            panels = [np.array(Image.fromarray(p).resize((600, int(img.shape[0] * s)), Image.NEAREST)) for p in panels]
            canvas = Image.fromarray(np.concatenate(panels, 1))
            d = ImageDraw.Draw(canvas)
            d.text((5, 5), f"{r['name']} {r.pixel_m} m; picked for OEM {k} {OEM_NAMES[k]} ({share[r.name]:.0%})", fill=(255, 255, 0))
            canvas.save(out / f"oem_c{k}_{r['name'][:-4]}.png")
    legend = Image.new("RGB", (900, 30 * 9), (255, 255, 255))
    d = ImageDraw.Draw(legend)
    tnames = ["mangrove", "other tree", "low vegetation", "water", "bare soil / mud", "building", "road / impervious", "car"]
    for k in range(9):
        d.rectangle([5, 30 * k + 5, 25, 30 * k + 25], fill=OEM_COLORS[k]); d.text((30, 30 * k + 10), f"OEM {k} {OEM_NAMES[k]}", fill=(0, 0, 0))
        t = OEM_MAP[k]
        d.rectangle([405, 30 * k + 5, 425, 30 * k + 25], fill=COLORS[t]); d.text((430, 30 * k + 10), f"-> {tnames[t] if t != IGNORE else 'ignore'}", fill=(0, 0, 0))
    legend.save(out / "legend.png")
    print(f"previews -> {out}")


def majority_down(lab, f, need):
    """[H, W] uint8 labels -> [H/f, W/f]: the value held by at least `need` of the f x f pixels, else IGNORE.
    H and W must be multiples of f. IGNORE counts as a value (an unlabelled majority stays unlabelled)."""
    h, w = lab.shape
    b = lab.reshape(h // f, f, w // f, f).transpose(0, 2, 1, 3).reshape(h // f, w // f, f * f)
    out = np.full((h // f, w // f), IGNORE, np.uint8)
    for v in np.unique(lab):
        if v == IGNORE:
            continue
        out[(b == v).sum(-1) >= need] = v
    return out


def area_down(img, f, valid=None):
    """[C, H, W] uint8 -> [C, H/f, W/f] mean of the valid pixels of each block (0 where none is valid)."""
    c, h, w = img.shape
    v = np.ones((h, w), np.float32) if valid is None else valid.astype(np.float32)
    s = (img.astype(np.float32) * v).reshape(c, h // f, f, w // f, f).sum((2, 4))
    n = v.reshape(h // f, f, w // f, f).sum((1, 3))
    return np.where(n > 0, np.round(s / np.maximum(n, 1)), 0).astype(np.uint8), n


def convert_floodnet():
    from PIL import Image
    cache = CACHE / "floodnet_0_1m"
    if FN_OUT.exists() or cache.exists():
        print(f"{FN_OUT} or {cache} exists: FloodNet not converted again"); return
    for split in ("train", "val", "test"):
        files = sorted((FN_SRC / split / "images").glob("*.png"))
        (FN_OUT / split / "images").mkdir(parents=True)
        (FN_OUT / split / "labels").mkdir(parents=True)
        X = np.zeros((len(files), 3, 256, 256), np.uint8)
        Y = np.zeros((len(files), 256, 256), np.uint8)
        for i, f in enumerate(files):
            img = np.moveaxis(np.array(Image.open(f).convert("RGB")), -1, 0)
            lab = np.array(Image.open(FN_SRC / split / "labels" / f.name))
            assert img.shape[1:] == lab.shape == (512, 512), f
            x, _ = area_down(img, 2)
            y = majority_down(lab, 2, 3)            # values 0..8 here; 255 where no 3-of-4 majority
            Image.fromarray(np.moveaxis(x, 0, -1)).save(FN_OUT / split / "images" / f.name)
            Image.fromarray(np.where(y == IGNORE, 0, y).astype(np.uint8)).save(FN_OUT / split / "labels" / f.name)
            X[i], Y[i] = x, FN_LUT[np.where(y == IGNORE, 0, y)]
        (cache / split).mkdir(parents=True)
        np.save(cache / split / "images.npy", X)
        np.save(cache / split / "labels.npy", Y)
        (cache / split / "names.txt").write_text("\n".join(f.name for f in files))
        px = np.bincount(Y[Y != IGNORE], minlength=8)[:8]
        (cache / split / "meta.json").write_text(json.dumps(dict(n=len(files), res=0.1, class_px=px.tolist(),
                                                                ignore_share=float((Y == IGNORE).mean()))))
        print(f"floodnet {split}: {len(files)} tiles, class px {px.tolist()}, ignore {(Y == IGNORE).mean():.3f}")
    (FN_OUT / "README.txt").write_text(
        "FloodNet subset (subset_0_05m) resampled to 0.1 m by fusion/external.py (WP9): image 2x2 area mean, label = value of\n"
        "at least 3 of 4 pixels, else 0 (unlabelled). Values: 0 unlabelled, 1..8 the 8-class scheme (same as subset_0_05m).\n")


def convert_oem():
    import rasterio
    cache = CACHE / "oem_v1"
    if OEM_OUT.exists() or cache.exists():
        print(f"{OEM_OUT} or {cache} exists: OpenEarthMap not converted again"); return
    S = OEM_MAX
    for split in ("train", "val"):
        names = oem_split_names(split)
        pieces = []
        for n in names:
            with rasterio.open(OEM_SRC / region_of(n) / "images" / n) as im:
                h, w = im.shape
            pieces += [(n, y, x) for y in range(0, h, S) for x in range(0, w, S)]
        (cache / split).mkdir(parents=True)
        X = np.lib.format.open_memmap(cache / split / "images.npy", "w+", np.uint8, (len(pieces), 3, S, S))
        Y = np.full((len(pieces), S, S), IGNORE, np.uint8)
        shape, gsd = np.zeros((len(pieces), 2), np.int32), np.zeros(len(pieces), np.float32)
        (OEM_OUT / split).mkdir(parents=True, exist_ok=True)
        for i, (n, y0, x0) in enumerate(pieces):
            r = region_of(n)
            with rasterio.open(OEM_SRC / r / "images" / n) as im, rasterio.open(OEM_SRC / r / "labels" / n) as lb:
                img, raw = im.read([1, 2, 3]), lb.read(1)
                g = pixel_m(im)
                if y0 == 0 and x0 == 0:
                    prof = lb.profile.copy()
                    prof.update(dtype="uint8", count=1, nodata=None, compress="deflate")
                    t = OEM_LUT[raw]
                    with rasterio.open(OEM_OUT / split / n, "w", **prof) as dst:
                        dst.write(np.where(t == IGNORE, 0, t + 1).astype(np.uint8), 1)
            img, lab = img[:, y0:y0 + S, x0:x0 + S], OEM_LUT[raw[y0:y0 + S, x0:x0 + S]]
            hh, ww = lab.shape
            X[i, :, :hh, :ww] = img
            X[i, :, hh:], X[i, :, :, ww:] = 0, 0
            Y[i, :hh, :ww] = lab
            shape[i], gsd[i] = (hh, ww), g
        X.flush()
        del X
        np.save(cache / split / "labels.npy", Y)
        np.save(cache / split / "shape.npy", shape)
        np.save(cache / split / "gsd.npy", gsd)
        (cache / split / "names.txt").write_text("\n".join(f"{n}\t{y}\t{x}" for n, y, x in pieces))
        px = np.bincount(Y[Y != IGNORE], minlength=8)[:8]
        (cache / split / "meta.json").write_text(json.dumps(dict(n=len(pieces), files=len(names), class_px=px.tolist(),
                                                                ignore_share_inside=float((Y == IGNORE).sum() - (S * S * len(pieces) - shape.prod(1).sum())) / float(shape.prod(1).sum()),
                                                                gsd_median=float(np.median(gsd)), oem_map={OEM_NAMES[k]: int(v) for k, v in OEM_MAP.items()})))
        print(f"oem {split}: {len(names)} files, {len(pieces)} pieces, class px {px.tolist()}")
    (OEM_OUT / "README.txt").write_text(
        "OpenEarthMap labels mapped to the 8-class scheme by fusion/external.py (WP9), on the original grid (native 0.25-0.5 m).\n"
        "Values: 0 unlabelled, 1..8 the 8-class scheme. Images are not copied: they are the originals in OpenEarthMap_wo_xBD.\n"
        f"Mapping (OEM value -> 8-class value): {', '.join(f'{k} {OEM_NAMES[k]} -> ' + (str(v + 1) if v != IGNORE else '0 (ignored)') for k, v in OEM_MAP.items())}\n")


def convert(argv):
    convert_floodnet()
    convert_oem()


def oem_raw(argv):
    """labels_raw.npy next to the OEM cache: the original OEM values (255 = padding), so mapping variants need no new cache."""
    import rasterio
    for split in ("train", "val"):
        d = CACHE / "oem_v1" / split
        if (d / "labels_raw.npy").exists():
            continue
        pieces = [l.split("\t") for l in (d / "names.txt").read_text().splitlines()]
        Y = np.full((len(pieces), OEM_MAX, OEM_MAX), IGNORE, np.uint8)
        for i, (n, y0, x0) in enumerate(pieces):
            y0, x0 = int(y0), int(x0)
            with rasterio.open(OEM_SRC / region_of(n) / "labels" / n) as lb:
                raw = lb.read(1)[y0:y0 + OEM_MAX, x0:x0 + OEM_MAX]
            Y[i, :raw.shape[0], :raw.shape[1]] = raw
        np.save(d / "labels_raw.npy", Y)
        assert (OEM_LUT[Y] == np.load(d / "labels.npy")).all(), "raw labels do not reproduce the v1 cache"
        print(f"oem {split}: labels_raw.npy written and checked against labels.npy")


# ---------------------------------------------------------------------------------------------- datasets

def _augment(x, y):
    if np.random.rand() < 0.5:
        x, y = x[:, :, ::-1], y[:, ::-1]
    if np.random.rand() < 0.5:
        x, y = x[:, ::-1], y[::-1]
    r = np.random.randint(4)
    return np.rot90(x, r, (1, 2)), np.rot90(y, r)


class ExtCrops(Dataset):
    """Training crops from an external cache: (image uint8 [3, crop, crop], label uint8, aux zeros [aux_ch, crop/32, crop/32]).

    kind "floodnet": a 2 x 2 mosaic of tile i and three random tiles, cut to crop. kind "oem": a random window of piece i."""

    def __init__(self, kind, split="train", crop=448, aux_ch=0, root=CACHE, mapping="v1"):
        self.kind, self.crop, self.aux_ch, self.mapping = kind, crop, aux_ch, mapping
        d = Path(root) / {"floodnet": "floodnet_0_1m", "oem": "oem_v1"}[kind] / split
        self.dir = d
        self.meta = json.loads((d / "meta.json").read_text())
        self.n = self.meta["n"]
        self.shape = np.load(d / "shape.npy") if kind == "oem" else None
        self.lut = oem_lut(mapping) if kind == "oem" and mapping != "v1" else None
        self._mm = None

    def __len__(self):
        return self.n

    def _arrays(self):
        if self._mm is None:
            lab = "labels_raw.npy" if self.lut is not None else "labels.npy"
            self._mm = (np.load(self.dir / "images.npy", mmap_mode="r"), np.load(self.dir / lab, mmap_mode="r"))
        return self._mm

    def __getitem__(self, i):
        X, Y = self._arrays()
        c = self.crop
        if self.kind == "floodnet":
            ids = [i] + list(np.random.randint(self.n, size=3))
            np.random.shuffle(ids)
            T = X.shape[-1]
            x = np.zeros((3, 2 * T, 2 * T), np.uint8)
            y = np.zeros((2 * T, 2 * T), np.uint8)
            for k, j in enumerate(ids):
                r, q = divmod(k, 2)
                x[:, r * T:(r + 1) * T, q * T:(q + 1) * T] = X[j]
                y[r * T:(r + 1) * T, q * T:(q + 1) * T] = Y[j]
            y0, x0 = np.random.randint(0, 2 * T - c + 1, 2)
            x, y = x[:, y0:y0 + c, x0:x0 + c], y[y0:y0 + c, x0:x0 + c]
        else:
            h, w = self.shape[i]
            y0 = np.random.randint(0, max(h - c, 0) + 1)
            x0 = np.random.randint(0, max(w - c, 0) + 1)
            x = np.array(X[i, :, y0:y0 + c, x0:x0 + c])
            y = np.array(Y[i, y0:y0 + c, x0:x0 + c])
            if self.lut is not None:
                y = self.lut[y]
            if x.shape[1:] != (c, c):                  # an image smaller than the crop: pad with ignore
                xx, yy = np.zeros((3, c, c), np.uint8), np.full((c, c), IGNORE, np.uint8)
                xx[:, :x.shape[1], :x.shape[2]], yy[:y.shape[0], :y.shape[1]] = x, y
                x, y = xx, yy
        x, y = _augment(x, y)
        n = c // 32
        return (torch.from_numpy(np.array(x)), torch.from_numpy(np.array(y)), torch.zeros(self.aux_ch, n, n))


class Drone03Crops(Dataset):
    """Random crops of the 0.3 m copies of the training chunks (data/proxy03, built by fusion.proxy03): scale augmentation.

    Item i stands for chunk index[i]; there are as many items per chunk as it has 0.1 m training tiles, so with
    item_weights() the chunks are drawn like the drone tiles (site-balanced, then by area). A crop is redrawn up to 10
    times until at least 10% of it is labelled. The satellite map is sampled at the crop's 9.6 m cells."""

    def __init__(self, data_dir, chunks, n_tiles, sites, crop=448, store=None, norm=None, inputs=()):
        from .proxy03 import load
        self.data, self.crop, self.store, self.norm, self.inputs = data_dir, crop, store, norm, list(inputs)
        self.chunks = list(chunks)
        self.meta = {c: load(data_dir, c)[2] for c in self.chunks}
        self.index = [c for c in self.chunks for _ in range(n_tiles[c])]
        self.sites = [sites[c] for c in self.index]
        self.aux_ch = sum(len(norm[i][0]) for i in self.inputs) if self.inputs else 0
        self._mm = {}

    def __len__(self):
        return len(self.index)

    def item_weights(self):
        s = np.array(self.sites)
        w = np.zeros(len(s))
        for k in np.unique(s):
            w[s == k] = 1 / (s == k).sum()
        return w

    def __getitem__(self, i):
        from .proxy03 import aux_window, load
        c = self.index[i]
        if c not in self._mm:
            self._mm[c] = load(self.data, c)[:2]
        img, lab = self._mm[c]
        H, W = lab.shape
        k = self.crop
        for _ in range(10):
            y0, x0 = np.random.randint(0, max(H - k, 0) + 1), np.random.randint(0, max(W - k, 0) + 1)
            y = np.array(lab[y0:y0 + k, x0:x0 + k])
            if (y != IGNORE).mean() >= 0.1:
                break
        x = np.array(img[:, y0:y0 + k, x0:x0 + k])
        if y.shape != (k, k):
            xx, yy = np.zeros((3, k, k), np.uint8), np.full((k, k), IGNORE, np.uint8)
            xx[:, :x.shape[1], :x.shape[2]], yy[:y.shape[0], :y.shape[1]] = x, y
            x, y = xx, yy
        n = k // 32
        a = aux_window(self.store, self.norm, self.inputs, c, self.meta[c], y0, x0, n) if self.inputs else np.zeros((0, n, n), np.float32)
        if np.random.rand() < 0.5:
            x, y, a = x[:, :, ::-1], y[:, ::-1], a[:, :, ::-1]
        if np.random.rand() < 0.5:
            x, y, a = x[:, ::-1], y[::-1], a[:, ::-1]
        r = np.random.randint(4)
        x, y, a = np.rot90(x, r, (1, 2)), np.rot90(y, r), np.rot90(a, r, (1, 2))
        return torch.from_numpy(np.array(x)), torch.from_numpy(np.array(y)), torch.from_numpy(np.array(a, np.float32))


class ZoneCrops(Dataset):
    """Random 0.3 m crops of a hand-relabelled partner zone (cache built outside the repo: data/<name>).

    Each item draws a class at random (among the classes the training label holds), then a 32 px cell holding that class,
    and cuts a crop round it whose origin is a multiple of 32 px, so the zone is not sampled as 75% pasture. The
    AlphaEarth map is the cache's 32 px cell lattice (the cells predict_ae.py uses), standardised like the drone input."""

    def __init__(self, data_dir, name="zone189", crop=448, norm=None, inputs=(), n=4000):
        self.dir, self.crop, self.n = Path(data_dir) / name, crop, n
        self.meta = json.loads((self.dir / "meta.json").read_text())
        self.cells = [c for c in (np.load(self.dir / f"cells_c{k}.npy") for k in range(8)) if len(c)]
        self.inputs = list(inputs)
        assert self.inputs in ([], ["ae"]), self.inputs
        self.norm = norm["ae"] if self.inputs else None
        self._mm = None

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        if self._mm is None:
            self._mm = (np.load(self.dir / "image.npy", mmap_mode="r"), np.load(self.dir / "label_train.npy", mmap_mode="r"),
                        np.load(self.dir / "ae.npy", mmap_mode="r"))
        img, lab, ae = self._mm
        k = self.crop // 32
        nr, nc = ae.shape[1:]
        cells = self.cells[np.random.randint(len(self.cells))]
        r, c = cells[np.random.randint(len(cells))]
        r0 = int(np.clip(r - np.random.randint(k), 0, nr - k))
        c0 = int(np.clip(c - np.random.randint(k), 0, nc - k))
        x = np.array(img[:, r0 * 32:r0 * 32 + self.crop, c0 * 32:c0 * 32 + self.crop])
        y = np.array(lab[r0 * 32:r0 * 32 + self.crop, c0 * 32:c0 * 32 + self.crop])
        if self.inputs:
            m, s = self.norm
            a = (np.array(ae[:, r0:r0 + k, c0:c0 + k]) - m[:, None, None]) / s[:, None, None]
        else:
            a = np.zeros((0, k, k), np.float32)
        if np.random.rand() < 0.5:
            x, y, a = x[:, :, ::-1], y[:, ::-1], a[:, :, ::-1]
        if np.random.rand() < 0.5:
            x, y, a = x[:, ::-1], y[::-1], a[:, ::-1]
        t = np.random.randint(4)
        x, y, a = np.rot90(x, t, (1, 2)), np.rot90(y, t), np.rot90(a, t, (1, 2))
        return torch.from_numpy(np.array(x)), torch.from_numpy(np.array(y)), torch.from_numpy(np.array(a, np.float32))


class AgentTiles(Dataset):
    """Random 0.3 m crops of the agent-labelled 512 px tiles of partner Zones 191-193 (cache built outside the repo:
    data/agentz, build_agent_train.py; Zone 190 tiles are its test split and are never drawn here).

    A crop starts at a multiple of 32 px inside its tile, so the AlphaEarth cells are the tile's own 32 px lattice.
    With fine=True the label is int16: 8-class value + 256 * (fine code index + 1), 0 in the high byte = no fine code."""

    def __init__(self, data_dir, crop=448, norm=None, inputs=(), n=4000, fine=False, tree_any=False, sub="agentz"):
        self.dir, self.crop, self.n, self.fine, self.tree_any = Path(data_dir) / sub, crop, n, fine, tree_any
        self.meta = json.loads((self.dir / "meta.json").read_text())
        self.idx = [i for i, t in enumerate(self.meta["tiles"]) if t["split"] == "train"]
        self.inputs = list(inputs)
        assert self.inputs in ([], ["ae"]), self.inputs
        self.norm = norm["ae"] if self.inputs else None
        self._mm = None

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        if self._mm is None:
            self._mm = [np.load(self.dir / f, mmap_mode="r") for f in ("image.npy", "y8.npy", "fine.npy", "ae.npy")]
        img, y8, fn, ae = self._mm
        t = self.idx[np.random.randint(len(self.idx))]
        k, room = self.crop // 32, (self.meta["size"] - self.crop) // 32 + 1
        r0, c0 = np.random.randint(room), np.random.randint(room)
        sl = (slice(r0 * 32, r0 * 32 + self.crop), slice(c0 * 32, c0 * 32 + self.crop))
        x = np.array(img[t][(slice(None),) + sl])
        y = np.array(y8[t][sl])
        if self.tree_any:        # every agent TREE pixel (fine index 0) gets label 8 = "mangrove or other tree", see train8
            y = np.where((np.array(fn[t][sl]) == 0) & (y != 0), 8, y).astype(np.uint8)   # y == 0: mangrove from the partner boxes (agentz_mbox)
        if self.fine:
            f = np.array(fn[t][sl]).astype(np.int16)
            y = y.astype(np.int16) + 256 * np.where(f == 255, 0, f + 1).astype(np.int16)
        if self.inputs:
            m, s = self.norm
            a = (np.array(ae[t][:, r0:r0 + k, c0:c0 + k]) - m[:, None, None]) / s[:, None, None]
        else:
            a = np.zeros((0, k, k), np.float32)
        if np.random.rand() < 0.5:
            x, y, a = x[:, :, ::-1], y[:, ::-1], a[:, :, ::-1]
        if np.random.rand() < 0.5:
            x, y, a = x[:, ::-1], y[::-1], a[:, ::-1]
        q = np.random.randint(4)
        x, y, a = np.rot90(x, q, (1, 2)), np.rot90(y, q), np.rot90(a, q, (1, 2))
        return torch.from_numpy(np.array(x)), torch.from_numpy(np.array(y)), torch.from_numpy(np.array(a, np.float32))


class Mixed(Dataset):
    """Concatenation of the drone training tiles and external crop sets; items are (x, y, aux, source index).
    y16=True casts every label to int16 (needed when one part carries fine codes in the high byte)."""

    def __init__(self, parts, y16=False):
        self.y16 = y16
        self.parts = parts
        self.off = np.cumsum([0] + [len(p) for p in parts])

    def __len__(self):
        return int(self.off[-1])

    def __getitem__(self, i):
        k = int(np.searchsorted(self.off, i, side="right") - 1)
        x, y, a = self.parts[k][i - self.off[k]][:3]
        return x, (y.to(torch.int16) if self.y16 else y), a, k


SOURCES = {"floodnet": "fn", "oem": "oem", "oem_noagri": "oemna", "drone03": "d03", "zone189": "z189", "agent": "ag", "agent_t": "agt", "agent_m": "agm", "agent_mt": "agmt", "agent_m2": "agm2", "agent_m42": "ag42m"}
SOURCE_TEXT = {"floodnet": "FloodNet subset (Texas UAV, 0.1 m)", "oem": "OpenEarthMap (native 0.25-0.5 m)",
               "oem_noagri": "OpenEarthMap with agriculture ignored (native 0.25-0.5 m)",
               "drone03": "the training chunks downsampled to 0.3 m (scale augmentation)",
               "zone189": "the hand relabel of partner Zone 189 (0.3 m, with its AlphaEarth 2024 embedding; test blocks held out)",
               "agent": "the agent-labelled tiles of partner Zones 191-193 (0.3 m, with AlphaEarth 2024; mangrove left unlabelled)",
               "agent_t": "the agent-labelled tiles of partner Zones 191-193 (0.3 m, with AlphaEarth 2024; agent tree pixels "
                          "trained as 'mangrove or other tree': the two probabilities are summed in the loss)",
               "agent_m": "the agent-labelled tiles of partner Zones 191-193 (0.3 m, AlphaEarth 2024) with tree inside the partner "
                          "mangrove boxes set to mangrove (data/agentz_mbox); tree outside the boxes is other tree",
               "agent_mt": "the agent-labelled tiles of partner Zones 191-193 (0.3 m, AlphaEarth 2024) with tree inside the partner "
                           "mangrove boxes set to mangrove (data/agentz_mbox); tree outside the boxes trained as 'mangrove or other tree'",
               "agent_m2": "the agent-labelled tiles of partner Zones 191-193 as agent_m (box mangrove, tree outside boxes is other "
                           "tree), with the fine codes merged to the guideline version 4 set (data/agentz_v2)",
               "agent_m42": "the tiles of partner Zones 191-193 relabelled by agents with guideline 4.2 (data/agentz_v42; 0.3 m, AlphaEarth "
                            "2024; box mangrove, tree outside the boxes is other tree; bushes and scrub count as tree)"}


def parse_ext(spec):
    """'floodnet=0.125,oem=0.125' -> {'floodnet': 0.125, 'oem': 0.125} (shares of all training crops)."""
    out = {}
    for part in filter(None, (spec or "").split(",")):
        k, _, v = part.partition("=")
        assert k in SOURCES, k
        out[k] = float(v)
    assert sum(out.values()) < 1, out
    return out


def ext_tag(ext):
    return "ext" + "-".join(f"{SOURCES[k]}{v:g}" for k, v in ext.items())


def ext_text(ext):
    return ", ".join(f"{v:.0%} of crops from {SOURCE_TEXT[k]}" for k, v in ext.items())


def make_ext(k, crop, aux_ch, data_dir=None, train_names=(), train=None, store=None, norm=None, inputs=(), fine=False):
    if k == "floodnet":
        return ExtCrops("floodnet", crop=crop, aux_ch=aux_ch)
    if k in ("oem", "oem_noagri"):
        return ExtCrops("oem", crop=crop, aux_ch=aux_ch, mapping="v1" if k == "oem" else "noagri")
    if k == "drone03":
        n_tiles = {c: train.meta[c]["n_tiles"] for c in train.roots}
        sites = {c: train.meta[c]["site"] for c in train.roots}
        return Drone03Crops(data_dir, [c for c in train_names if c in train.roots], n_tiles, sites, crop, store, norm, inputs)
    if k == "zone189":
        return ZoneCrops(data_dir, "zone189", crop, norm, inputs)
    if k in ("agent", "agent_t", "agent_m", "agent_mt", "agent_m2", "agent_m42"):
        return AgentTiles(data_dir, crop, norm, inputs, fine=fine, tree_any=k in ("agent_t", "agent_mt"),
                          sub="agentz_v42" if k == "agent_m42" else "agentz_v2" if k == "agent_m2" else "agentz_mbox" if k in ("agent_m", "agent_mt") else "agentz")
    raise ValueError(k)


def mixed_weights(drone_w, parts, ext):
    """Sampling weights: drone tiles keep their relative (site-balanced) weights and get 1 - sum(shares);
    each external set gets its share, spread evenly over its items (or by its item_weights())."""
    w = [np.asarray(drone_w, float) / np.sum(drone_w) * (1 - sum(ext.values()))]
    for (k, p) in zip(ext, parts):
        iw = p.item_weights() if hasattr(p, "item_weights") else np.ones(len(p))
        w.append(iw / iw.sum() * ext[k])
    return np.concatenate(w)


class EvalExt(Dataset):
    """Whole external hold-out images for scoring, padded to a multiple of 32 (image 0, label ignore)."""

    def __init__(self, kind, split="val", root=CACHE):
        d = Path(root) / {"floodnet": "floodnet_0_1m", "oem": "oem_v1"}[kind] / split
        self.X, self.Y = np.load(d / "images.npy", mmap_mode="r"), np.load(d / "labels.npy", mmap_mode="r")
        self.shape = np.load(d / "shape.npy") if kind == "oem" else np.tile(self.Y.shape[1:], (len(self.Y), 1))

    def __len__(self):
        return len(self.Y)

    def __getitem__(self, i):
        h, w = self.shape[i]
        H, W = -(-h // 32) * 32, -(-w // 32) * 32
        x, y = np.zeros((3, H, W), np.uint8), np.full((H, W), IGNORE, np.uint8)
        x[:, :h, :w], y[:h, :w] = self.X[i, :, :h, :w], self.Y[i, :h, :w]
        return torch.from_numpy(x), torch.from_numpy(y)


def main():
    import sys
    cmd, argv = sys.argv[1], sys.argv[2:]
    {"oem-stats": oem_stats, "preview": preview, "convert": convert, "oem-raw": oem_raw}[cmd](argv)


if __name__ == "__main__":
    main()
