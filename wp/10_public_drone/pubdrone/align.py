"""Registration check of the prepared aerial tiles against the 10 m satellite grids (after WP9 fusion/align.py).

For one ROI per domain (the first in chunks8.json): aerial NDVI from the 1.6 m block means of
R and NIR (data_dir/agg, written by flair_tiles) is moved by (dx, dy) on a 2 m grid within +-20 m,
transformed to the native UTM grid and averaged into its 10 m pixels (pixels at least 80% covered).
At each offset it is compared with
  s2   Sentinel-2 NDVI (B8, B4; flight-month +- 1 median, Cloud Score+ >= cs_min): R2 of a line;
  ae   the AlphaEarth embedding of the flight year: R2 of a least-squares fit on the 64 bands
       (in-sample; only its peak location is used).
Both satellite rasters are fetched on the native UTM grid (two small Earth Engine requests per ROI),
so nothing on the satellite side is resampled. The best offset is where R2 peaks; + = the aerial
image fits best when moved east / north.

Writes results/flair_registration.csv (one row per ROI and input).

    python -m pubdrone.align [--limit N]
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .common import load_config, new_csv, utm_epsg
from .fetch_ee import AE_BANDS, _lonlat, ae_image, compute, ee_grid, s2_image

OFFSETS = np.arange(-20, 21, 2)


def native_grid(bounds_utm, cell=10, pad=4):
    l, b, r, t = bounds_utm
    x0 = math.floor(l / cell) * cell - pad * cell
    y1 = math.ceil(t / cell) * cell + pad * cell
    w = int((math.ceil(r / cell) * cell + pad * cell - x0) / cell)
    h = int((y1 - (math.floor(b / cell) * cell - pad * cell)) / cell)
    return x0, y1, w, h


def bin_means(ux, uy, v, grid, cell=10, min_cover=0.8, cell_in=1.6):
    """Mean of v per native pixel and a mask of pixels covered at least min_cover."""
    x0, y1, w, h = grid
    col = np.floor((ux - x0) / cell).astype(int)
    row = np.floor((y1 - uy) / cell).astype(int)
    ok = (col >= 0) & (col < w) & (row >= 0) & (row < h)
    idx = row[ok] * w + col[ok]
    s = np.bincount(idx, v[ok], w * h)
    n = np.bincount(idx, None, w * h)
    full = (cell / cell_in) ** 2
    m = n >= min_cover * full
    return np.where(m, s / np.maximum(n, 1), np.nan).reshape(h, w), m.reshape(h, w)


def r2_line(a, b):
    if len(a) < 10:
        return np.nan
    c = np.corrcoef(a, b)[0, 1]
    return float(c * c)


def r2_lstsq(X, y):
    if len(y) < X.shape[1] + 20:
        return np.nan
    X1 = np.c_[X, np.ones(len(y))]
    coef, *_ = np.linalg.lstsq(X1, y, rcond=None)
    res = y - X1 @ coef
    return float(1 - res.var() / max(y.var(), 1e-12))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    cfg = load_config(a.config)
    import ee
    from pyproj import Transformer
    ee.Initialize(project=cfg["project"])
    data = Path(cfg["data_dir"])
    chunks = json.loads((data / "chunks8.json").read_text())
    seen, pick = set(), []
    for c in chunks:
        if c["site"] not in seen:
            seen.add(c["site"])
            pick.append(c)
    pick = pick[:a.limit]
    rows = []
    for c in pick:
        s = cfg["sites"][c["site"]]
        z = np.load(data / "agg" / f"{c['name']}.npz")
        rgbn = z["rgbn"].astype(np.float32)
        cell_in = float(z["cell"])
        ndvi = (rgbn[3] - rgbn[0]) / np.maximum(rgbn[3] + rgbn[0], 1e-3)
        yy, xx = np.nonzero(np.isfinite(ndvi))
        v = ndvi[yy, xx]
        lx = float(z["left"]) + (xx + 0.5) * cell_in
        ly = float(z["top"]) - (yy + 0.5) * cell_in
        lon, lat = _lonlat(c["bounds"])
        epsg = utm_epsg(lon, lat)
        ux, uy = Transformer.from_crs("EPSG:2154", f"EPSG:{epsg}", always_xy=True).transform(lx, ly)
        g = native_grid((ux.min(), uy.min(), ux.max(), uy.max()))
        t0 = time.time()
        s2 = compute(ee, s2_image(ee, cfg, *s["s2_flight"]), ee_grid(*g, crs=f"EPSG:{epsg}"))
        ae = compute(ee, ae_image(ee, s["year"]), ee_grid(*g, crs=f"EPSG:{epsg}"))
        ee_s = time.time() - t0
        s2ndvi = ((s2["B8"] - s2["B4"]) / np.maximum(s2["B8"] + s2["B4"], 1e-3)).astype(np.float64)
        s2ok = s2["valid"] > 0
        emb = np.stack([ae[b] for b in AE_BANDS], -1).astype(np.float64)
        aeok = ae["valid"] > 0
        res = {"s2": {}, "ae": {}}
        for dx in OFFSETS:
            for dy in OFFSETS:
                m, cov = bin_means(ux + dx, uy + dy, v, g, cell_in=cell_in)
                k1 = cov & s2ok
                res["s2"][(dx, dy)] = (r2_line(m[k1], s2ndvi[k1]), int(k1.sum()))
                k2 = cov & aeok
                res["ae"][(dx, dy)] = (r2_lstsq(emb[k2], m[k2]), int(k2.sum()))
        for inp, d in res.items():
            vals = {k: r for k, (r, n) in d.items() if np.isfinite(r)}
            if not vals:
                continue
            best = max(vals, key=vals.get)
            rows.append(dict(chunk=c["name"], site=c["site"], dept=c["dept"], native_epsg=epsg, input=inp,
                             n_pixels=d[(0, 0)][1], r2_at_zero=round(vals.get((0, 0), np.nan), 4),
                             best_dx=int(best[0]), best_dy=int(best[1]), r2_best=round(vals[best], 4),
                             r2_best_minus_10m=round(vals[best] - np.nanmean([vals.get((best[0] + ex, best[1] + ey), np.nan)
                                                                              for ex, ey in ((10, 0), (-10, 0), (0, 10), (0, -10))]), 4),
                             offset_m=round(float(np.hypot(*best)), 1), ee_seconds=round(ee_s, 1)))
        print(c["name"], [(r["input"], r["best_dx"], r["best_dy"], r["r2_best"], r["r2_at_zero"]) for r in rows[-2:]], flush=True)
    out = Path(cfg["results_dir"]) / "flair_registration.csv"
    df = pd.DataFrame(rows)
    if out.exists():
        print(f"{out} exists, not rewritten")
    else:
        df.to_csv(new_csv(out), index=False)
    for inp, q in df.groupby("input"):
        print(inp, "median |offset| m", q["offset_m"].median(), "share within 10 m", round((q["offset_m"] <= 10).mean(), 2),
              "median dx, dy", q["best_dx"].median(), q["best_dy"].median(), "median R2 best", q["r2_best"].median())


if __name__ == "__main__":
    main()
