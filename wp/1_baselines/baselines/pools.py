"""
Fixed pixel pools, so every feature set is scored on the same pixels.

Chip pools (split `loro_chips`), per region and seed, built only from the shared chips' labels:
  test   n_test valid pixels drawn uniformly over all of the region's chips with
         default_rng(seed + 2) -- the same call, in the same order, as
         mangrove_embed.pixel.sample_pixels, so these are the pixels `mangrove compare-pixel`
         scores when that region is held out.
  val    pixels from 15% of the region's 0.1 deg blocks (threshold tuning, MLP early stopping)
  train  n_train pixels from the remaining chips
A LORO fold for held-out region h trains on the other regions' train pools, validates on their val
pools and tests on h's test pool. Unlike compare-pixel, the validation blocks of a region do not
depend on which region is held out, so features are extracted once per (region, seed).

Point pools (split `loro_points`): the shared `<region>_labeled.parquet` rows (up to 300 points
per class). test = all rows; val = rows in 15% of the 0.05 deg blocks; train = the rest.

A pool file holds, per split, `ci` (chip number in the shared index, or -1 for points), `pi`
(flat pixel index in the 128 x 128 chip, or the parquet row), `y` (class 1..11), `lon`, `lat`.
"""
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

IGNORE = 255
SPLITS = ("train", "val", "test")


def region_rng(seed, region, salt=0):
    return np.random.default_rng([seed, zlib.crc32(region.encode()), salt])


def sample_index(labels, n_total, rng):
    """~n_total valid pixels over a list of [H, W] label arrays, proportional to each chip's
    valid-pixel count. Mirrors mangrove_embed.pixel.sample_pixels draw for draw.
    Returns (chip position in the list, flat pixel index)."""
    valid = np.array([(y != IGNORE).sum() for y in labels], float)
    if valid.sum() == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    take = np.minimum(np.round(n_total * valid / valid.sum()).astype(int), valid.astype(int))
    ci, pi = [], []
    for c, (y, k) in enumerate(zip(labels, take)):
        if k == 0:
            continue
        ok = np.flatnonzero(y.reshape(-1) != IGNORE)
        i = rng.choice(ok, k, replace=False)
        ci.append(np.full(k, c, np.int64))
        pi.append(i.astype(np.int64))
    return np.concatenate(ci), np.concatenate(pi)


def val_blocks(lon, lat, block_deg, frac, rng):
    """Boolean mask over items: True for those in the randomly chosen validation blocks."""
    bx = np.floor(np.asarray(lon) / block_deg).astype(int)
    by = np.floor(np.asarray(lat) / block_deg).astype(int)
    block = np.array([f"{a}_{b}" for a, b in zip(bx, by)], dtype=object)
    uniq = np.array(sorted(set(block)), dtype=object)
    rng.shuffle(uniq)
    n = max(1, int(round(frac * len(uniq)))) if len(uniq) > 1 else 0
    return np.isin(block, uniq[:n])


def pixel_lonlat(index_row, flat, px=128, res=10.0):
    """Longitude/latitude of pixel centres in one chip (index_row has x0, y1, crs)."""
    from pyproj import Transformer
    r, c = np.divmod(np.asarray(flat), px)
    x = index_row.x0 + (c + 0.5) * res
    y = index_row.y1 - (r + 0.5) * res
    return Transformer.from_crs(index_row.crs, "EPSG:4326", always_xy=True).transform(x, y)


def read_chip_index(chips_dir, region):
    d = Path(chips_dir) / region
    df = pd.read_csv(d / "index.csv")
    df["path"] = [str(d / f"{c}.npz") for c in df.chip]
    return df[[Path(p).exists() for p in df.path]].reset_index(drop=True)


def build_chip_pool(chips_dir, region, seed, n_train=30_000, n_val=3_000, n_test=100_000,
                    block_deg=0.1, val_frac=0.15):
    index = read_chip_index(chips_dir, region)
    labels = [np.load(p)["y"] for p in index.path]
    px = labels[0].shape[-1]
    is_val = val_blocks(index.lon, index.lat, block_deg, val_frac, region_rng(seed, region))
    sel = {"train": np.flatnonzero(~is_val), "val": np.flatnonzero(is_val),
           "test": np.arange(len(index))}
    rngs = {"train": region_rng(seed, region, 1), "val": region_rng(seed, region, 2),
            "test": np.random.default_rng(seed + 2)}
    out = {}
    for s, n in (("train", n_train), ("val", n_val), ("test", n_test)):
        ci, pi = sample_index([labels[i] for i in sel[s]], n, rngs[s])
        ci = sel[s][ci] if len(ci) else ci
        y = np.array([labels[c].reshape(-1)[p] for c, p in zip(ci, pi)], np.uint8)
        lon, lat = np.zeros(len(ci)), np.zeros(len(ci))
        for c in np.unique(ci):
            m = ci == c
            lon[m], lat[m] = pixel_lonlat(index.iloc[c], pi[m], px)
        out[s] = dict(ci=ci, pi=pi, y=y, lon=lon, lat=lat)
    return out, index


def build_point_pool(processed_dir, region, seed, block_deg=0.05, val_frac=0.15):
    df = pd.read_parquet(Path(processed_dir) / f"{region}_labeled.parquet",
                         columns=["longitude", "latitude", "class"])
    is_val = val_blocks(df.longitude, df.latitude, block_deg, val_frac, region_rng(seed, region))
    rows = {"train": np.flatnonzero(~is_val), "val": np.flatnonzero(is_val),
            "test": np.arange(len(df))}
    return {s: dict(ci=np.full(len(i), -1, np.int64), pi=i.astype(np.int64),
                    y=df["class"].values[i].astype(np.uint8),
                    lon=df.longitude.values[i], lat=df.latitude.values[i])
            for s, i in rows.items()}


def save_pool(path, pool):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{f"{s}_{k}": v for s, d in pool.items() for k, v in d.items()})


def load_pool(path):
    z = np.load(path)
    return {s: {k: z[f"{s}_{k}"] for k in ("ci", "pi", "y", "lon", "lat")} for s in SPLITS}
