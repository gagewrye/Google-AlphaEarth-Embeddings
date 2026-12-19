# Copied unchanged (except this header and the import of IGNORE) from WP9, wp/9_drone_fusion/fusion/data.py,
# worktree state of 2026-12-18 on top of commit db8317b (branch wp/9_drone_fusion). Do not edit here; re-copy.
"""Tile datasets with the satellite inputs sampled at the drone encoder's stride-32 cells.

A tile of T px at 0.1 m has T/32 cells of 3.2 m. For each cell centre the 10 m rasters are read
with bilinear interpolation, so a 512 px tile gets a [C, 16, 16] map that covers about 5 x 5
satellite pixels. Control variants change only that map:

  shift (dx, dy)   the raster is read dx, dy satellite pixels to the east / north of the truth
  tag              another year's raster (or the off-season Sentinel-2 composite). "flight", an int
                   offset from the flight year, "off", or "yYYYY", an explicit calendar year. An
                   explicit year that is missing raises KeyError: it is never replaced by another year.
  shuffle          the map of a different tile (a fixed permutation at evaluation; random in training)
  mean             tag "mean": the input replaced by its training mean (what a missing input looks like)
"""
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .common import IGNORE

MEAN = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
STD = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]
STRIDE = 32


def s2_features(x):
    """[10, H, W] reflectance (B2..B12 as in config) -> 13 channels: bands, NDVI, NDWI, MNDWI."""
    x = x.astype(np.float32)
    b3, b4, b8, b11 = x[1], x[2], x[6], x[8]
    nd = lambda a, b: (a - b) / np.maximum(a + b, 1e-3)
    return np.concatenate([x, nd(b8, b4)[None], nd(b3, b8)[None], nd(b3, b11)[None]])


def bilinear(r, fy, fx):
    """Sample raster r [C, H, W] at fractional pixel indices fy, fx (same shape); edges clamp."""
    h, w = r.shape[1:]
    fy, fx = np.clip(fy, 0, h - 1), np.clip(fx, 0, w - 1)
    y0, x0 = np.minimum(fy.astype(int), h - 2), np.minimum(fx.astype(int), w - 2)
    wy, wx = (fy - y0).astype(np.float32), (fx - x0).astype(np.float32)
    return (r[:, y0, x0] * (1 - wy) * (1 - wx) + r[:, y0, x0 + 1] * (1 - wy) * wx
            + r[:, y0 + 1, x0] * wy * (1 - wx) + r[:, y0 + 1, x0 + 1] * wy * wx)


def cell_index(meta, grid, row, col, n, shift=(0, 0)):
    """Fractional raster indices (fy, fx) of the n x n stride-32 cell centres of the tile at row, col.

    meta: the chunk's left, top, res. grid: the raster's x0, y1, cell. shift = (dx, dy) reads the
    raster dx pixels east and dy pixels north of the true position."""
    off = (np.arange(n) + 0.5) * STRIDE
    x = meta["left"] + (col + off) * meta["res"]
    y = meta["top"] - (row + off) * meta["res"]
    fx = (x - grid["x0"]) / grid["cell"] - 0.5 + shift[0]
    fy = (grid["y1"] - y) / grid["cell"] - 0.5 - shift[1]
    return np.meshgrid(fy, fx, indexing="ij")


COLLECTION_YEARS = list(range(2017, 2026))    # AlphaEarth annual layers available at all three sites


def tag_year(tag, flight):
    """Calendar year of a tag ("flight", int offset, "yYYYY"); None for "off"."""
    if tag == "flight":
        return flight
    if tag == "off":
        return None
    if isinstance(tag, str) and tag.startswith("y"):
        return int(tag[1:])
    return flight + int(tag)


class AuxStore:
    """The 10 m rasters of a set of chunks, in memory. rasters[(chunk, input, tag)] = float32 [C, H, W].

    Inputs: "s2", "ae", and two multi-year AlphaEarth inputs built from the annual files:
      "aem"   the mean of every available year 2017-2025 (64 channels; the same at every tag)
      "ae3"   the years Y-1, Y, Y+1 stacked (192 channels), Y the tag's year; missing if any is missing"""

    def __init__(self, data_dir, chunks, sites, inputs=("s2", "ae"), tags=("flight",)):
        """tags: "flight" (the site's flight year), an int offset in years from it, "off"
        (Sentinel-2 off-season window of the flight year), or "yYYYY" (an explicit year)."""
        self.rasters, self.grid, self.sites = {}, {}, sites
        ee = Path(data_dir) / "ee"
        for c in chunks:
            year = sites[c["site"]]["year"]

            def load(kind, t):
                f = ee / (f"{c['name']}_ae{t}.npz" if kind == "ae" else f"{c['name']}_s2_{t}.npz")
                if not f.exists():
                    return None
                z = np.load(f)
                self.grid[c["name"]] = dict(x0=float(z["x0"]), y1=float(z["y1"]), cell=float(z["cell"]))
                if int(np.asarray(z["n"]).max()) == 0:          # Earth Engine had nothing for that window
                    return None
                return z["x"].astype(np.float32)

            for inp in inputs:
                for tag in tags:
                    if inp != "s2" and tag == "off":
                        continue
                    y = tag_year(tag, year)
                    if inp == "aem":
                        xs = [load("ae", t) for t in COLLECTION_YEARS]
                        x = np.mean([v for v in xs if v is not None], 0) if all(v is not None for v in xs) else None
                    elif inp == "ae3":
                        xs = [load("ae", y + d) for d in (-1, 0, 1)]
                        x = np.concatenate(xs) if all(v is not None for v in xs) else None
                    else:
                        x = load(inp, "off" if tag == "off" else y)
                        if x is not None and inp == "s2":
                            x = s2_features(x)
                    if x is not None:
                        self.rasters[(c["name"], inp, tag)] = x

    def has(self, chunk, inp, tag):
        return (chunk, inp, tag) in self.rasters

    def stats(self, chunks, inp, tags=("flight",)):
        """Per-channel mean and sd over the rasters of the given chunks and tags (default the flight year)."""
        rs = [self.rasters[(c, inp, t)] for c in chunks for t in tags if (c, inp, t) in self.rasters]
        v = np.concatenate([r.reshape(r.shape[0], -1) for r in rs], 1)
        return v.mean(1), v.std(1) + 1e-6


class Tiles(Dataset):
    """Tiles of the given chunks.

    Images come back as uint8; finish() scales, jitters (training) and normalises them on the GPU.
    train: random crop (offsets in multiples of 32 px), flips and 90 degree turns; the satellite
    map gets the same crop, flips and turns. Otherwise the whole tile and, for each
    entry of `variants`, one satellite map: returns aux [V, C, n, n].

    variants: list of dicts {input: (tag, (dx, dy), shuffle)} giving, per satellite input, what to
    feed; inputs not named use (train_tags[0], (0, 0), False).
    train_tags: the tag(s) the training crops read; with several, each crop draws one at random
    (year augmentation). Default ("flight",).
    """

    def __init__(self, data_dir, chunks, inputs, store, norm, train, crop=448, variants=None,
                 max_per_chunk=None, shuffle_aux=False, seed=0, sub="tiles", train_tags=("flight",)):
        self.inputs, self.store, self.norm, self.train, self.crop = list(inputs), store, norm, train, crop
        self.train_tags = list(train_tags)
        self.variants = variants or [{}]
        self.shuffle_aux = shuffle_aux
        self.roots, self.meta, self.index = {}, {}, []
        rng = np.random.default_rng(seed)
        for c in chunks:
            root = Path(data_dir) / sub / c
            if not (root / "meta.json").exists():
                continue
            self.roots[c] = root
            self.meta[c] = json.loads((root / "meta.json").read_text())
            n = self.meta[c]["n_tiles"]
            ids = np.arange(n)
            cap = max_per_chunk.get(self.meta[c]["site"]) if isinstance(max_per_chunk, dict) else max_per_chunk
            if cap and n > cap:
                ids = np.sort(rng.choice(n, cap, replace=False))
            self.index += [(c, int(i)) for i in ids]
        self.pos = {c: np.load(r / "pos.npy") for c, r in self.roots.items()}
        self.perm = np.random.default_rng(seed + 1).permutation(len(self.index))   # for the shuffle control
        self._mm = {}

    def __len__(self):
        return len(self.index)

    def site_of(self, i):
        return self.meta[self.index[i][0]]["site"]

    def _arrays(self, c):
        if c not in self._mm:
            r = self.roots[c]
            self._mm[c] = tuple(np.load(r / f, mmap_mode="r") for f in ("images.npy", "labels.npy", "cls.npy"))
        return self._mm[c]

    def aux(self, i, n, spec=None):
        """[C, n, n] standardised satellite map of tile i (whole tile) under one variant spec."""
        if not self.inputs:
            return np.zeros((0, n, n), np.float32)
        out = []
        default = self.train_tags[np.random.randint(len(self.train_tags))] if self.train else self.train_tags[0]
        for inp in self.inputs:
            tag, shift, shuffle = (spec or {}).get(inp, (default, (0, 0), False))
            if tag == "mean":                    # input missing: the training mean, which is zero after standardising
                out.append(np.zeros((len(self.norm[inp][0]), n, n), np.float32))
                continue
            c, t = self.index[self.perm[i]] if shuffle else self.index[i]
            if not self.store.has(c, inp, tag):
                if isinstance(tag, str) and tag.startswith("y") or self.train:
                    raise KeyError(f"no {inp} raster for {tag}")   # explicit years and training inputs: never substituted
                tag = "flight"                       # legacy offset tags: fall back, flagged by the caller
            fy, fx = cell_index(self.meta[c], self.store.grid[c], *self.pos[c][t], n, shift)
            m, s = self.norm[inp]
            out.append((bilinear(self.store.rasters[(c, inp, tag)], fy, fx) - m[:, None, None]) / s[:, None, None])
        return np.concatenate(out).astype(np.float32)

    def __getitem__(self, i):
        c, t = self.index[i]
        images, labels, cls = self._arrays(c)
        T = labels.shape[-1]
        n = T // STRIDE
        if not self.train:
            x = np.array(images[t])
            a = np.stack([self.aux(i, n, v) for v in self.variants])
            return (torch.from_numpy(x), torch.from_numpy(np.array(labels[t])), torch.from_numpy(a),
                    torch.from_numpy(np.array(cls[t])), i)
        k = self.crop // STRIDE
        cy, cx = np.random.randint(0, n - k + 1, 2)
        ys, xs = slice(cy * STRIDE, cy * STRIDE + self.crop), slice(cx * STRIDE, cx * STRIDE + self.crop)
        x = np.asarray(images[t, :, ys, xs])
        y = np.asarray(labels[t, ys, xs])
        j = np.random.randint(len(self.index)) if self.shuffle_aux else i
        a = self.aux(j, n)[:, cy:cy + k, cx:cx + k]
        if np.random.rand() < 0.5:
            x, y, a = x[:, :, ::-1], y[:, ::-1], a[:, :, ::-1]
        if np.random.rand() < 0.5:
            x, y, a = x[:, ::-1], y[::-1], a[:, ::-1]
        r = np.random.randint(4)
        x, y, a = np.rot90(x, r, (1, 2)), np.rot90(y, r), np.rot90(a, r, (1, 2))
        return (torch.from_numpy(np.array(x)), torch.from_numpy(np.array(y)),
                torch.from_numpy(np.array(a, np.float32)))


def finish(x, train):
    """uint8 [B, 3, H, W] on the device -> normalised float. train adds colour jitter as in the
    drone project's augment(): brightness, contrast and saturation, each x U(0.7, 1.3) per image."""
    x = x.float() / 255
    if train:
        b, c, s = (torch.empty(x.shape[0], 1, 1, 1, device=x.device).uniform_(0.7, 1.3) for _ in range(3))
        x = x * b
        m = x.mean((1, 2, 3), keepdim=True)
        x = (x - m) * c + m
        g = x.mean(1, keepdim=True)
        x = ((x - g) * s + g).clamp(0, 1)
    return (x - torch.as_tensor(MEAN, device=x.device)) / torch.as_tensor(STD, device=x.device)


def edge_mask(y, px):
    """Labelled pixels within px of the mangrove / not-mangrove boundary. y: [B, H, W] long on any device."""
    import torch.nn.functional as F
    k = 2 * px + 1
    man = F.max_pool2d((y == 1).float()[:, None], k, 1, px)[:, 0] > 0
    non = F.max_pool2d((y == 0).float()[:, None], k, 1, px)[:, 0] > 0
    return man & non & (y != IGNORE)
