"""Step 3: measure the drone-to-satellite registration, and how smooth each satellite input is.

Registration. The drone image (1 m block means from tiles.py) is averaged onto the satellite
10 m grid after moving it by (ox, oy) metres, for every offset on a grid. For each offset a ridge
regression from the satellite input to a drone image quantity is scored (R^2):
  targets   brightness (mean of R, G, B) and greenness ((2G - R - B) / (R + G + B)); no labels used
  inputs    Sentinel-2 (13 features) and the AlphaEarth embedding (64), each on its own
The offset with the highest R^2 is the estimated shift: ox > 0 means the drone image fits best
when moved east, i.e. the orthomosaic sits ox metres west of the satellite grid. Only 10 m cells
fully inside the image at every offset are used, the same cells for all offsets.

Autocorrelation. For each input, the correlation between a pixel and the pixel 1, 2 and 3 pixels
(10, 20, 30 m) away, averaged over channels: a smoother input loses less when it is misplaced.

Writes results/registration.csv, registration_chunks.csv, registration_spread.csv and autocorrelation.csv
(aggregate numbers only).

    python -m fusion.align
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import load_config
from .data import s2_features


def integral(a):
    return np.pad(a.astype(np.float64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))


def box_sums(ii, r0, c0, n_r, n_c, f):
    """Sums of the n_r x n_c grid of f x f boxes whose first box starts at row r0, col c0 of the
    array behind integral image ii. Parts outside the array count as zero."""
    h, w = ii.shape[0] - 1, ii.shape[1] - 1
    r = np.clip(r0 + f * np.arange(n_r + 1), 0, h)
    c = np.clip(c0 + f * np.arange(n_c + 1), 0, w)
    s = ii[np.ix_(r, c)]
    return s[1:, 1:] - s[:-1, 1:] - s[1:, :-1] + s[:-1, :-1]


class Chunk10:
    """A chunk's 1 m aggregates, summed onto its 10 m satellite grid at any metre offset."""

    def __init__(self, agg, grid, shape10):
        self.grid, self.shape10 = grid, shape10
        self.left, self.top = float(agg["left"]), float(agg["top"])
        valid = agg["valid"].astype(np.float64)
        self.ii = {"valid": integral(valid), "man": integral(agg["man"]), "non": integral(agg["non"])}
        for k, b in enumerate("rgb"):
            self.ii[b] = integral(agg["rgb"][k].astype(np.float64) * valid)

    def at(self, key, ox=0, oy=0):
        """10 m sums of `key` with the drone image moved ox m east and oy m north."""
        f = int(round(self.grid["cell"]))
        c0 = int(round(self.grid["x0"] - (self.left + ox)))          # 1 m column of the grid's left edge
        r0 = int(round((self.top + oy) - self.grid["y1"]))
        return box_sums(self.ii[key], r0, c0, *self.shape10, f)

    def image(self, ox=0, oy=0):
        """(brightness, greenness, valid share) on the 10 m grid."""
        v = self.at("valid", ox, oy)
        r, g, b = (self.at(k, ox, oy) / np.maximum(v, 1e-6) for k in "rgb")
        return (r + g + b) / 3, (2 * g - r - b) / np.maximum(r + g + b, 1e-6), v / self.grid["cell"] ** 2


def load_chunk(data, c, cfg, tag=None):
    """(Chunk10, {input: raster}) for one chunk; rasters of the flight year unless tag is given."""
    year = cfg["sites"][c["site"]]["year"] if tag is None else tag
    agg = np.load(Path(data) / "agg" / f"{c['name']}.npz")
    out, grid = {}, None
    for inp, f in (("s2", f"{c['name']}_s2_{year}.npz"), ("ae", f"{c['name']}_ae{year}.npz")):
        p = Path(data) / "ee" / f
        if p.exists():
            z = np.load(p)
            x = z["x"].astype(np.float32)
            out[inp] = s2_features(x) if inp == "s2" else x
            grid = dict(x0=float(z["x0"]), y1=float(z["y1"]), cell=float(z["cell"]))
    return Chunk10(agg, grid, next(iter(out.values())).shape[1:]), out


def ridge_r2(X, Y, lam=1.0):
    """In-sample R^2 of ridge regressions of each column of Y on standardised X (with intercept)."""
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    Yc = Y - Y.mean(0)
    B = np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ Yc)
    res = Yc - X @ B
    return 1 - (res ** 2).sum(0) / np.maximum((Yc ** 2).sum(0), 1e-12)


def surface(chunks10, rasters, offsets, target, max_cells=40000, seed=0):
    """R^2 per offset, pooled over chunks. chunks10: list of Chunk10; rasters: list of [C, H, W]."""
    X, Y = [], []
    for ch, r in zip(chunks10, rasters):
        ok = np.ones(ch.shape10, bool)
        cols = []
        for ox, oy in offsets:
            b, g, v = ch.image(ox, oy)
            ok &= v > 0.99
            cols.append(b if target == "brightness" else g)
        if ok.sum() < 20:
            continue
        X.append(r[:, ok].T.astype(np.float64))
        Y.append(np.stack([c[ok] for c in cols], 1))
    if not X:
        return None, 0
    X, Y = np.concatenate(X), np.concatenate(Y)
    if len(X) > max_cells:
        keep = np.random.default_rng(seed).choice(len(X), max_cells, replace=False)
        X, Y = X[keep], Y[keep]
    return ridge_r2(X, Y), len(X)


def peak(r2, offsets):
    k = int(np.argmax(r2))
    zero = offsets.index((0, 0))
    out = dict(dx_m=offsets[k][0], dy_m=offsets[k][1], r2_peak=float(r2[k]), r2_zero=float(r2[zero]))
    for d in (10, 20):
        ring = [i for i, (ox, oy) in enumerate(offsets) if (abs(ox - offsets[k][0]), abs(oy - offsets[k][1])) in ((d, 0), (0, d))]
        out[f"r2_{d}m_from_peak"] = float(np.mean(r2[ring])) if len(ring) == 4 else np.nan
    return out


def lag_correlation(rasters, lags=(1, 2, 3), within=False):
    """Mean over channels of the correlation between a raster and itself moved by each lag (E and N pooled).

    within=False: deviations from the site mean, so differences between chunks count as signal.
    within=True: deviations from each chunk's own mean (pooled covariance over pooled variance),
    which is the variation a model sees inside one flight."""
    C = rasters[0].shape[0]
    flat = np.concatenate([r.reshape(C, -1) for r in rasters], 1)
    m = flat.mean(1)[:, None, None]
    out = {}
    for lag in lags:
        num, den = np.zeros(C), np.zeros(C)
        for r in rasters:
            z = r - (r.mean((1, 2), keepdims=True) if within else m)
            for a, b in ((z[:, :, lag:], z[:, :, :-lag]), (z[:, lag:], z[:, :-lag])):
                num += (a * b).sum((1, 2))
                den += ((a ** 2).sum((1, 2)) + (b ** 2).sum((1, 2))) / 2
        out[lag] = float((num / np.maximum(den, 1e-12)).mean())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config")
    ap.add_argument("--max-m", type=int, default=36)
    ap.add_argument("--step-m", type=int, default=2)
    a = ap.parse_args()
    cfg = load_config(a.config)
    data = Path(cfg["data_dir"])
    chunks = json.loads((data / "chunks.json").read_text())
    steps = list(range(-a.max_m, a.max_m + 1, a.step_m))
    offsets = [(ox, oy) for oy in steps for ox in steps]
    reg, per_chunk, auto = [], [], []
    for site in cfg["sites"]:
        loaded = [load_chunk(data, c, cfg) for c in chunks if c["site"] == site]
        names = [c["name"] for c in chunks if c["site"] == site]
        for inp in ("s2", "ae"):
            for target in ("brightness", "greenness"):
                r2, n = surface([l[0] for l in loaded], [l[1][inp] for l in loaded], offsets, target)
                reg.append(dict(site=site, input=inp, target=target, n_cells=n, n_chunks=len(loaded), **peak(r2, offsets)))
                print(reg[-1], flush=True)
                for name, l in zip(names, loaded):
                    r2c, nc = surface([l[0]], [l[1][inp]], offsets, target)
                    if r2c is not None and nc >= 300:
                        per_chunk.append(dict(site=site, chunk=name, input=inp, target=target, n_cells=nc, **peak(r2c, offsets)))
            for w in (False, True):
                auto.append(dict(site=site, input=inp, deviations="chunk mean" if w else "site mean",
                                 **{f"r_{10 * k}m": v for k, v in lag_correlation([l[1][inp] for l in loaded], within=w).items()}))
        # the drone image itself at 10 m, for scale
        for key, idx in (("drone_brightness", 0), ("drone_greenness", 1)):
            auto.append(dict(site=site, input=key, deviations="chunk mean", **{f"r_{10 * k}m": v for k, v in
                             lag_correlation([l[0].image()[idx][None] for l in loaded], within=True).items()}))
        frac = []
        for l in loaded:
            man, non = l[0].at("man"), l[0].at("non")
            frac.append(np.where(man + non > 0, man / np.maximum(man + non, 1), 0)[None])
        auto.append(dict(site=site, input="drone_mangrove_fraction", deviations="chunk mean",
                         **{f"r_{10 * k}m": v for k, v in lag_correlation(frac, within=True).items()}))
    res = Path(cfg["results_dir"])
    res.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(reg).round(4).to_csv(res / "registration.csv", index=False)
    pc = pd.DataFrame(per_chunk).round(4)
    pc.to_csv(res / "registration_chunks.csv", index=False)
    pd.DataFrame(auto).round(4).to_csv(res / "autocorrelation.csv", index=False)
    with pd.option_context("display.width", 220):
        print(pd.DataFrame(reg).round(3).to_string(index=False))
        g = pc.groupby(["site", "input", "target"])
        spread = pd.concat([g.dx_m.median().rename("dx_median"), g.dx_m.quantile(.25).rename("dx_q25"), g.dx_m.quantile(.75).rename("dx_q75"),
                            g.dy_m.median().rename("dy_median"), g.dy_m.quantile(.25).rename("dy_q25"), g.dy_m.quantile(.75).rename("dy_q75"),
                            g.size().rename("chunks")], axis=1).reset_index()
        spread.round(2).to_csv(res / "registration_spread.csv", index=False)
        print(spread.to_string(index=False))
        print(pd.DataFrame(auto).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
