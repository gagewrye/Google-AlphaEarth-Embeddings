"""Shared bits for running the WP9 8-class fusion models on the partner zone mosaics.

The AlphaEarth input is prepared exactly as in wp9 fusion.data at training time:
  * normalisation: per-channel mean / sd over the flight-year rasters of the split's training chunks
    (AuxStore.stats), recomputed here from the same data/ee files with the package's own code;
  * the 10 m raster is read with fusion.data.bilinear at the centres of the encoder's stride-32 cells
    of the image actually fed to the network (so 3.2 m cells at 0.1 m input, 9.6 m at 0.3 m input);
  * channel order A00..A63; a pixel Earth Engine had no embedding for is set to the training mean
    (0 after standardising), which is what the models saw for a missing input.
"""
import json
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import transform as warp_transform

PKG = Path(__file__).resolve().parents[1]            # wp/9_drone_fusion
sys.path.insert(0, str(PKG))
from fusion.common import load_config  # noqa: E402
from fusion.data import STRIDE, AuxStore, bilinear  # noqa: E402

ROOT = Path(load_config()["zones_dir"])                # the private partner zones folder (config.local.yaml)
CLASSES = ["mangrove", "other tree", "low vegetation", "water", "bare soil / mud", "building", "road / impervious", "car"]
COLORS = {0: (0, 128, 96), 1: (34, 100, 34), 2: (170, 210, 90), 3: (40, 110, 220), 4: (200, 170, 120),
          5: (220, 40, 40), 6: (120, 120, 120), 7: (250, 220, 0), 255: (0, 0, 0)}
LUT = np.zeros((256, 3), np.uint8)
for k, v in COLORS.items():
    LUT[k] = v


def train_chunks(split="within8"):
    cfg = load_config()
    data = Path(cfg["data_dir"])
    chunks = json.loads((data / "chunks8.json").read_text())
    by_name = {c["name"]: c for c in chunks}
    test = list(cfg["splits8"][split]["test"])
    names = [n for n in cfg["splits8"][split].get("train") or by_name if n not in test]
    return cfg, data, [by_name[n] for n in names], names


def norm_stats(split="within8", tags=("flight",)):
    """(mean, sd) [64] exactly as train8: store.stats(train_names, 'ae', train_tags)."""
    cache = ROOT / "ae" / f"norm_{split}_{'-'.join(map(str, tags))}.npz"
    if cache.exists():
        z = np.load(cache)
        return z["m"], z["s"]
    cfg, data, chunks, names = train_chunks(split)
    store = AuxStore(data, chunks, cfg["sites"], ["ae"], list(tags))
    m, s = store.stats(names, "ae", list(tags))
    np.savez(cache, m=m, s=s)
    return m, s


class AERaster:
    """A zone's AlphaEarth GeoTIFF (64 bands + valid), standardised, missing pixels at the mean (0)."""

    def __init__(self, path, m, s):
        with rasterio.open(path) as r:
            a = r.read().astype(np.float32)
            self.crs, self.t = r.crs, r.transform
        valid = a[64] > 0
        x = (a[:64] - m[:, None, None]) / s[:, None, None]
        x[:, ~valid] = 0
        self.x = x.astype(np.float32)
        self.valid_share = float(valid.mean())
        self.x0, self.y1, self.cell = self.t.c, self.t.f, self.t.a

    def sample(self, src_crs, xs, ys):
        """Bilinear read at mosaic-CRS coordinates xs, ys (same 2-D shape) -> [64, *shape]."""
        ux, uy = warp_transform(src_crs, self.crs, xs.ravel().tolist(), ys.ravel().tolist())
        ux, uy = np.asarray(ux).reshape(xs.shape), np.asarray(uy).reshape(xs.shape)
        fx = (ux - self.x0) / self.cell - 0.5
        fy = (self.y1 - uy) / self.cell - 0.5
        return bilinear(self.x, fy, fx)

    def cell_map(self, src, col0, row0, size_px, up):
        """[64, n, n] map for a window of size_px native pixels at (col0, row0) fed at `up` x upsampling:
        n = size_px * up / 32 cells, centres at (k + 0.5) * 32 / up native pixels."""
        n = size_px * up // STRIDE
        off = (np.arange(n) + 0.5) * STRIDE / up
        cols, rows = np.meshgrid(col0 + off, row0 + off)
        t = src.transform
        xs, ys = t.c + cols * t.a, t.f + rows * t.e
        return self.sample(src.crs, xs, ys)
