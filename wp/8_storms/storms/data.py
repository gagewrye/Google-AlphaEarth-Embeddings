"""Reading the cached inputs under inputs/ (no Earth Engine).

Per area:  points.parquet           one row per sampled pixel: lon, lat (+ gmw, wc, jrc_occ)
           s2_<year>.npz            v int16 [N, 12, 4] = NDVI, NDMI, MNDWI x 10000 (NODATA where
                                    no clear look) and the number of clear looks, per month
           ls_<year>.npz            the same layout from Landsat 8 and 9 (30 m)
           emb_<year>.npz           x float16 [N, 64], AlphaEarth annual embedding
           storms.csv, storms_2013.csv   IBTrACS tracks near the box (since 2017, since 2013)

The files were written by the WP8 Earth Engine pulls (wp/8_risk_factors/risk/pull.py and
lead_pull.py at commit edfce2a). `load_area` is copied unchanged from risk/ee_pull.py.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parents[1]
INDICES = ("ndvi", "ndmi", "mndwi")
NODATA = -32768
MANGROVE = 1                      # class code of mangrove in the repo's 11-class labels


def polite(threads=3):
    """Shared machine: cap math threads and drop this process to below-normal priority."""
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(k, str(threads))
    if sys.platform == "win32":
        try:
            import ctypes
            k32 = ctypes.windll.kernel32
            k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00004000)
        except Exception:
            pass


def load_config(path=None):
    return yaml.safe_load(open(path or HERE / "config.yaml", encoding="utf-8"))


def load_area(path, start="2017-01", end="2026-11", series="s2"):
    """Read an area's cache -> dict(pts, months, ndvi/ndmi/mndwi [N, T] float32 with NaN,
    n [N, T], emb [N, Y, 64], emb_years)."""
    from .core import month_list
    path = Path(path)
    pts = pd.read_parquet(path / "points.parquet")
    months = month_list(start, end)
    years = sorted({int(m[:4]) for m in months})
    stack = []
    for y in years:
        f = path / f"{series}_{y}.npz"
        stack.append(np.load(f)["v"] if f.exists() else np.full((len(pts), 12, 4), NODATA, np.int16))
    v = np.concatenate(stack, 1)
    all_m = [f"{y}-{m:02d}" for y in years for m in range(1, 13)]
    keep = [all_m.index(m) for m in months]
    v = v[:, keep]
    out = dict(pts=pts, months=months, n=v[..., 3].clip(0))
    for k, name in enumerate(INDICES):
        a = v[..., k].astype(np.float32) / 10000
        a[(v[..., k] == NODATA) | (v[..., 3] <= 0)] = np.nan
        out[name] = a
    ey = sorted(int(f.stem[4:]) for f in path.glob("emb_*.npz") if ".tmp" not in f.name)
    out["emb_years"] = ey
    if ey:
        out["emb"] = np.stack([np.load(path / f"emb_{y}.npz")["x"].astype(np.float32) for y in ey], 1)
    return out


def load_classifier(path=None):
    """The embedding-based mangrove map: coefficients of the WP8 pooled logistic regression
    (11 classes, 64 embedding bands), stored as a CSV so no pickle is needed."""
    t = pd.read_csv(path or HERE / "inputs" / "embedding_logreg.csv")
    return dict(classes=t["class"].values, intercept=t["intercept"].values,
                coef=t[[f"A{i:02d}" for i in range(64)]].values)


def mangrove_prob(model, emb):
    """P(mangrove) for embeddings [..., 64]; NaN where the embedding is missing. Same as
    sklearn's multinomial LogisticRegression.predict_proba (softmax of the linear scores)."""
    flat = emb.reshape(-1, emb.shape[-1])
    ok = np.isfinite(flat).all(1)
    out = np.full(len(flat), np.nan, np.float32)
    if ok.any():
        z = flat[ok] @ model["coef"].T + model["intercept"]
        z = z - z.max(1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(1, keepdims=True)
        out[ok] = p[:, list(model["classes"]).index(MANGROVE)]
    return out.reshape(emb.shape[:-1])
