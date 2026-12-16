"""
WP7: spatial autocorrelation range of the embeddings, the labels and model residuals, per region.

  python wp/7_leakage/wp7_variogram.py [--px-per-chip 64] [--boot 200]

Estimator. For each region, `px_per_chip` labelled pixels are drawn from every chip and the
empirical semivariogram is computed over all pixel pairs in log-spaced lag bins:

  embedding   gamma(h) = mean of 1 - cos(e_i, e_j) = half the mean squared distance between the
              unit-length 64-d embeddings of pixels h apart
  label       gamma(h) = P(class_i != class_j) over the 11 classes (sum of the indicator
              semivariograms); `mangrove` is the single indicator mangrove vs rest
  residual    gamma(h) = half the mean squared difference of r = 1[mangrove] - p(mangrove), with p
              from logistic regression fit without the pixel's own 0.2 degree block (5 folds of
              blocks, all regions pooled), so r is a held-out residual

The sill is the semivariance over all pairs at any separation, i.e. the variance of the variable
over the region's sampled pixels. The range is the smallest separation at which gamma reaches 95%
of the sill (the "practical range"); the separation for 50% is reported too. Intervals are a
bootstrap over chips. Lag bins are read only when they hold pairs from at least 30 distinct chip
pairs (within-chip bins: at least 30 chips).

Writes results/variogram.csv (every lag bin) and results/autocorr_range.csv (one row per region
and variable).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

import wp7_leakage as L  # noqa: E402
from wp7_sweep import load_config  # noqa: E402

VARS = ["embedding", "label", "mangrove", "residual"]
AT_KM = [1.28, 5, 10, 20]


def sample_points(df, cache, px_per_chip, seed=0):
    """Labelled pixels per chip -> DataFrame(region, chip_i, x, y, cls) and embeddings [n, 64]."""
    rng = np.random.default_rng(seed)
    rows, embs = [], []
    c, h, w = cache.x.shape[1:]
    for (region, path, x0, y1), i in zip(df[["region", "path", "x0", "y1"]].itertuples(index=False),
                                         cache.rows(df.path)):
        y = np.asarray(cache.y[i]).reshape(-1)
        ok = np.flatnonzero(y != L.IGNORE)
        if not len(ok):
            continue
        j = rng.choice(ok, min(px_per_chip, len(ok)), replace=False)
        e = np.asarray(cache.x[i]).reshape(c, -1)[:, j].T.astype(np.float32)
        r_, c_ = np.divmod(j, w)
        rows.append(pd.DataFrame(dict(region=region, path=path, x=x0 + L.PX_M * (c_ + 0.5),
                                      y=y1 - L.PX_M * (r_ + 0.5), cls=y[j].astype(int))))
        embs.append(e)
    pts = pd.concat(rows, ignore_index=True)
    return pts, np.concatenate(embs)


def held_out_residuals(pts, emb, df, block_deg=0.2, folds=5, seed=0):
    """r = 1[mangrove] - p(mangrove) from logistic regression that never saw the pixel's block."""
    from mangrove_embed.pixel import make
    block = pd.Series(L.block_ids(df, block_deg), index=df.path.values)
    rng = np.random.default_rng(seed)
    fold_of = {}
    for r, g in df.groupby("region"):
        names = np.unique(block[g.path.values])
        for k, b in enumerate(rng.permutation(names)):
            fold_of[b] = k % folds
    fold = block[pts.path.values].map(fold_of).values
    is_m = (pts.cls.values == L.MANGROVE).astype(float)
    p = np.zeros(len(pts))
    for k in range(folds):
        te = fold == k
        m = make("logreg").fit(emb[~te], pts.cls.values[~te])
        p[te] = m.predict_proba(emb[te])[:, list(m.classes_).index(L.MANGROVE)]
    return is_m - p


def region_variograms(pts, emb, resid, edges, boot, seed=0):
    """-> (lag rows, range rows) for one region."""
    chip_i = pd.factorize(pts.path)[0]
    unit = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-9)
    values = dict(embedding=unit.astype(np.float64), label=pts.cls.values.astype(np.int64),
                  mangrove=(pts.cls.values == L.MANGROVE).astype(np.float64), residual=resid)
    stats = L.pair_stats(pts[["x", "y"]].values, chip_i, values, edges)
    n_chips = stats["count"].shape[0]
    rng = np.random.default_rng(seed)
    weights = [rng.multinomial(n_chips, np.full(n_chips, 1 / n_chips)) for _ in range(boot)]
    lags, ranges = [], []
    for v in VARS:
        g = L.variogram(stats, v)
        # within-chip lag bins: one "chip pair" per chip, so ask for 30 chips there as well
        for b in range(len(edges) - 1):
            lags.append(dict(variable=v, lag_lo_m=edges[b], lag_hi_m=edges[b + 1], lag_m=g["lag_m"][b],
                             gamma=g["gamma"][b], gamma_over_sill=g["gamma"][b] / g["sill"] if g["sill"] > 0 else np.nan,
                             pairs=g["pairs"][b], chip_pairs=int(g["chip_pairs"][b]),
                             supported=bool(g["supported"][b]), sill=g["sill"]))
        est = _read(g)
        bs = pd.DataFrame([_read(L.variogram(stats, v, w)) for w in weights])
        row = dict(variable=v, sill=g["sill"], n_px=len(pts), n_chips=n_chips,
                   min_lag_m=float(np.nanmin(g["lag_m"][g["supported"]])),
                   max_supported_lag_km=float(np.nanmax(g["lag_m"][g["supported"]]) / 1000))
        for k, x in est.items():
            row[k] = x
            b = bs[k].replace([np.inf], np.nan)
            row[f"{k}_lo"], row[f"{k}_hi"] = (np.nanquantile(b, 0.025), np.nanquantile(b, 0.975)) if b.notna().any() else (np.nan, np.nan)
            if k.startswith("range"):
                row[f"{k}_boot_unreached"] = float(np.isinf(bs[k]).mean())
        ranges.append(row)
    return lags, ranges


def _read(g):
    out = dict(range95_km=L.read_range(g["lag_m"], g["gamma"], g["sill"], g["supported"], 0.95) / 1000,
               range50_km=L.read_range(g["lag_m"], g["gamma"], g["sill"], g["supported"], 0.50) / 1000)
    first = np.flatnonzero(g["supported"] & np.isfinite(g["gamma"]))
    out["nugget_ratio"] = float(g["gamma"][first[0]] / g["sill"]) if len(first) and g["sill"] > 0 else np.nan
    for km in AT_KM:   # correlation left at this separation: 1 - gamma / sill
        gv = L.value_at(g["lag_m"], g["gamma"], g["supported"], km * 1000)
        out[f"corr_{km:g}km"] = 1 - gv / g["sill"] if g["sill"] > 0 else np.nan
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(HERE / "config.yaml"))
    ap.add_argument("--px-per-chip", type=int, default=64)
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--out", default=str(HERE / "results"))
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    L.limit_resources()
    df = L.load_index(cfg["chips_dir"])
    cache = L.ChipCache(cfg["cache_dir"])
    pts, emb = sample_points(df, cache, a.px_per_chip)
    resid = held_out_residuals(pts, emb, df)
    print(f"{len(pts)} pixels; held-out residual sd {resid.std():.3f}")
    edges = L.lag_edges()
    lags, ranges = [], []
    for r in sorted(pts.region.unique()):
        sel = (pts.region == r).values
        lg, rg = region_variograms(pts[sel].reset_index(drop=True), emb[sel], resid[sel], edges, a.boot)
        lags += [dict(region=r, **x) for x in lg]
        ranges += [dict(region=r, **x) for x in rg]
        print(r, {x["variable"]: (round(x["range50_km"], 2), round(x["range95_km"], 2)) for x in rg}, flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(lags).to_csv(out / "variogram.csv", index=False, float_format="%.6g")
    pd.DataFrame(ranges).to_csv(out / "autocorr_range.csv", index=False, float_format="%.5g")
    print(f"-> {out / 'variogram.csv'}, {out / 'autocorr_range.csv'}")


if __name__ == "__main__":
    main()
