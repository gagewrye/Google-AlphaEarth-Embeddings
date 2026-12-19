"""
Feature sets, each a function from a pixel pool to a float matrix [n, d].

  aef      64   AlphaEarth annual embedding (the shared extraction itself)
  xy        4   sin/cos of latitude and longitude                    (Google control)
  xyz       5   xy + Copernicus GLO-30 elevation                     (Google control)
  s2       12   Sentinel-2 2020 median: 10 bands + NDVI + MNDWI
  s2s1     14   s2 + Sentinel-1 2020 mean VV, VH                     (closest to Google's Composites)
  ccdc     54   CCDC harmonic coefficients + RMSE, 6 Landsat bands
  satclip 256   SatCLIP ViT16-L40 location encoder on (lon, lat)
  mosaiks 1024  random convolutional features of the s2 raster       (chips only)
  prithvi 2304  Prithvi-EO-1.0 tokens, 3 HLS frames, bilinear to 10 m (chips only)
  clay    1024  Clay v1.5 tokens of the s2 raster, bilinear to 10 m  (chips only)

Missing inputs (no clear observation, no CCDC fit) are NaN here; probes replace them with the
training mean, as Google does for missing embeddings.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from . import DATA, SHARED_DATA
from .ee_features import CCDC_BANDS, NODATA, S2_BANDS, S2_MARGIN, S2_STACK

CHIP_FEATURES = ["aef", "xy", "xyz", "s2", "s2s1", "ccdc", "satclip", "mosaiks", "prithvi", "clay"]
POINT_FEATURES = ["aef", "xy", "xyz", "s2", "s2s1", "ccdc", "satclip"]
DIMS = dict(aef=64, xy=4, xyz=5, s2=12, s2s1=14, ccdc=54, satclip=256, mosaiks=1024,
            prithvi=2304, clay=1024)
# AlphaEarth is used as released (unit-length vectors, as everywhere else in this repo);
# every other feature set is z-scored with training-region statistics.
SCALE = {f: f != "aef" for f in DIMS}


# ------------------------------------------------------------------ pure transforms (testable)
def xy_encode(lon, lat):
    lo, la = np.radians(np.asarray(lon, float)), np.radians(np.asarray(lat, float))
    return np.stack([np.sin(la), np.cos(la), np.sin(lo), np.cos(lo)], 1).astype(np.float32)


def nan_nodata(x):
    x = np.asarray(x, np.float32)
    return np.where(x <= NODATA + 1, np.nan, x)


def s2_features(bands10):
    """[n, 10] reflectance (S2_BANDS order) -> [n, 12] with NDVI and MNDWI appended."""
    b = {k: bands10[:, i] for i, k in enumerate(S2_BANDS)}
    with np.errstate(divide="ignore", invalid="ignore"):
        ndvi = (b["B8"] - b["B4"]) / (b["B8"] + b["B4"])
        mndwi = (b["B3"] - b["B11"]) / (b["B3"] + b["B11"])
    idx = np.stack([ndvi, mndwi], 1)
    idx = np.where(np.isfinite(idx), np.clip(idx, -1, 1), np.nan)
    return np.concatenate([bands10, idx], 1).astype(np.float32)


def interp_tokens(tok, u_row, u_col):
    """Bilinear interpolation of a token grid [h, w, D] at fractional token coordinates
    (0 = centre of the first token), clamped to the grid."""
    h, w, _ = tok.shape
    ur, uc = np.clip(u_row, 0, h - 1), np.clip(u_col, 0, w - 1)
    r0, c0 = np.minimum(ur.astype(int), h - 2), np.minimum(uc.astype(int), w - 2)
    fr, fc = (ur - r0)[:, None].astype(np.float32), (uc - c0)[:, None].astype(np.float32)
    t = tok.astype(np.float32)
    return ((1 - fr) * (1 - fc) * t[r0, c0] + (1 - fr) * fc * t[r0, c0 + 1]
            + fr * (1 - fc) * t[r0 + 1, c0] + fr * fc * t[r0 + 1, c0 + 1])


# token-centre geometry, in chip pixels (pixel centres at col + 0.5):
#   clay     18 x 18 crop of the 32 x 32 grid over the 256 px raster; token = 8 px; the crop
#            starts at token 7, whose centre is at chip pixel 7 * 8 + 4 - 64 = -4
#   prithvi  4 x 4 crop (tokens 5..8) of the 14 x 14 grid over a 6.72 km patch; token = 480 m =
#            48 px; token 5's centre is 2640 m from the patch corner, the chip corner 2720 m
TOKEN_GEOM = {"clay": dict(first=-4.0, step=8.0), "prithvi": dict(first=-8.0, step=48.0)}


def token_coords(flat, name, px=128):
    g = TOKEN_GEOM[name]
    r, c = np.divmod(np.asarray(flat), px)
    return (r + 0.5 - g["first"]) / g["step"], (c + 0.5 - g["first"]) / g["step"]


# ------------------------------------------------------------------ chip sources
def _gather(pool_split, index, loader, d):
    """X[n, d] from per-chip dense arrays loader(chip_row) -> [d, H, W]."""
    ci, pi = pool_split["ci"], pool_split["pi"]
    X = np.zeros((len(ci), d), np.float32)
    for c in np.unique(ci):
        m = ci == c
        a = loader(index.iloc[c])
        X[m] = a.reshape(a.shape[0], -1)[:, pi[m]].T
    return X


def _s2_chip(row, own):
    x = np.load(Path(own) / "s2" / row.region / f"{row.chip}.npz")["x"].astype(np.float32)
    m = S2_MARGIN
    return nan_nodata(x[:, m:-m, m:-m])


def chip_features(name, region, pool, index, own=DATA, shared=SHARED_DATA, device="cpu"):
    """{split: float32 [n, d]} for one region's pool."""
    out = {}
    for s, p in pool.items():
        if name == "aef":
            X = _gather(p, index, lambda r: np.load(r.path)["x"].astype(np.float32), 64)
        elif name == "xy":
            X = xy_encode(p["lon"], p["lat"])
        elif name in ("xyz", "s2", "s2s1"):
            S = _gather(p, index, lambda r: _s2_chip(r, own), len(S2_STACK))
            if name == "xyz":
                X = np.concatenate([xy_encode(p["lon"], p["lat"]), S[:, [12]]], 1)
            else:
                X = s2_features(S[:, :10])
                if name == "s2s1":
                    X = np.concatenate([X, S[:, 10:12]], 1)
        elif name == "ccdc":
            X = _gather(p, index, lambda r: nan_nodata(np.load(
                Path(own) / "ccdc" / r.region / f"{r.chip}.npz")["x"]), len(CCDC_BANDS))
        elif name == "satclip":
            from .embed import satclip_embed
            X = satclip_embed(p["lon"], p["lat"], device)
        elif name == "mosaiks":
            from .embed import mosaiks_dense
            X = _gather(p, index, lambda r: mosaiks_dense(
                np.load(Path(own) / "s2" / r.region / f"{r.chip}.npz")["x"], own, device), 1024)
        elif name in ("prithvi", "clay"):
            ci, pi = p["ci"], p["pi"]
            X = np.zeros((len(ci), DIMS[name]), np.float32)
            for c in np.unique(ci):
                m = ci == c
                r = index.iloc[c]
                tok = np.load(Path(own) / "emb" / name / r.region / f"{r.chip}.npy")
                X[m] = interp_tokens(tok, *token_coords(pi[m], name))
        else:
            raise ValueError(name)
        out[s] = X
    return out


# ------------------------------------------------------------------ point sources
def point_features(name, region, pool, own=DATA, shared=SHARED_DATA, device="cpu"):
    out = {}
    if name == "aef":
        cols = [f"s0_A{i:02d}" for i in range(64)]
        tab = pd.read_parquet(Path(shared) / "processed" / f"{region}_labeled.parquet",
                              columns=cols).values.astype(np.float32)
    elif name in ("xyz", "s2", "s2s1", "ccdc"):
        df = pd.read_parquet(Path(own) / "points" / f"{region}_labeled.parquet")
        if name == "ccdc":
            tab = nan_nodata(df[CCDC_BANDS].values)
        else:
            S = nan_nodata(df[S2_STACK].values)
            tab = S[:, [12]] if name == "xyz" else s2_features(S[:, :10])
            if name == "s2s1":
                tab = np.concatenate([tab, S[:, 10:12]], 1)
    for s, p in pool.items():
        if name == "xy":
            X = xy_encode(p["lon"], p["lat"])
        elif name == "xyz":
            X = np.concatenate([xy_encode(p["lon"], p["lat"]), tab[p["pi"]]], 1)
        elif name == "satclip":
            from .embed import satclip_embed
            X = satclip_embed(p["lon"], p["lat"], device)
        elif name in ("aef", "s2", "s2s1", "ccdc"):
            X = tab[p["pi"]]
        else:
            raise ValueError(f"{name} is not available for points")
        out[s] = X.astype(np.float32)
    return out
