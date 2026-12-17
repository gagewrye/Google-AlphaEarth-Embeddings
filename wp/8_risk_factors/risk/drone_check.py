"""Step 3: check the Sentinel-2 and embedding indicators against the E4E drone canopy labels.

Reads WP3's private 10 m aggregates of the hand-relabelled drone labels (class fractions per
cell) and this package's dense pulls on the same grid. Writes aggregate tables only:

  results/drone_canopy_agreement.csv   which map best matches drone canopy (>= 50% of the cell)
  results/drone_canopy_fraction.csv    error of canopy-fraction estimates
  results/drone_groups.csv             indicators split by drone canopy cover (dose-response)
  results/drone_series.csv             monthly median NDVI of canopy and no-canopy extent cells
  results/drone_threshold.json         NDVI canopy thresholds (per site, Baja, all)

    python -m risk.drone_check
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import analysis as A
from . import core as C
from . import polite
from .ee_pull import load_area
from .pull import HERE, load_config

MANGROVE, OTHER_TREE, LOW_VEG, WATER, BARE = 1, 2, 3, 4, 5
AREA_OF = {"la_paz": "la_paz", "puerto_san_carlos": "magdalena_psc", "jamaica": "jamaica_portland"}
BINS = [(-1, 0.05, "extent, canopy < 5%"), (0.05, 0.5, "canopy 5-50%"), (0.5, 0.9, "canopy 50-90%"),
        (0.9, 1.01, "canopy > 90%")]


def load_site(cfg, site, data):
    """All fully drone-covered cells of a site: dict like load_area plus `frac` [N, 9]."""
    parts = []
    for f in sorted((Path(cfg["drone"]["agg_dir"]) / site).glob("*.npz")):
        agg = np.load(f)
        d = load_area(Path(data) / "drone" / site / f.stem, cfg["start"], cfg["end"])
        n = agg["n_px"].ravel()
        counts = agg["counts"].reshape(9, -1).T
        full = (n == int(agg["full_px"])) & (counts[:, 0] == 0)
        d["frac"] = counts / np.maximum(n, 1)[:, None]
        d["full"] = full
        d["chunk"] = np.full(len(n), len(parts))
        parts.append(d)
    out = dict(months=parts[0]["months"], emb_years=parts[0]["emb_years"])
    pts = pd.concat([p["pts"] for p in parts], ignore_index=True)
    key = pd.Series(list(zip(pts.x.round().astype(int), pts.y.round().astype(int))))
    full = np.concatenate([p["full"] for p in parts])
    keep = full & ~key.where(pd.Series(full)).duplicated().values     # overlap counted once
    for k in ("ndvi", "ndmi", "mndwi", "n", "emb", "frac", "chunk"):
        out[k] = np.concatenate([p[k] for p in parts])[keep]
    out["pts"] = pts[keep].reset_index(drop=True)
    return out


def flight_window(d, year, month):
    """Bool [T]: the flight month and the month either side."""
    k = d["months"].index(f"{year}-{month:02d}")
    sel = np.zeros(len(d["months"]), bool)
    sel[max(0, k - 1):k + 2] = True
    return sel


def site_table(cfg, site, d, model):
    from .classifier import mangrove_prob
    s = cfg["drone"]["sites"][site]
    w = flight_window(d, s["year"], s["month"])
    f = d["frac"]
    t = pd.DataFrame(dict(
        site=site, chunk=d["chunk"], x=d["pts"].x.values, y=d["pts"].y.values,
        canopy=f[:, MANGROVE], veg=f[:, [MANGROVE, OTHER_TREE, LOW_VEG]].sum(1), water=f[:, WATER],
        bare=f[:, BARE], gmw=d["pts"].gmw.values > 0,
        ndvi_flight=C._nanmean(d["ndvi"][:, w]), ndmi=C._nanmean(d["ndmi"][:, w]),
        mndwi=C._nanmean(d["mndwi"][:, w])))
    yr = C.year_of(d["months"]) == s["year"]
    t["ndvi"] = C._nanmean(d["ndvi"][:, yr], 1, 6)            # primary: flight-year mean NDVI
    with np.errstate(all="ignore"):
        t["ndvi_p90"] = np.nanpercentile(d["ndvi"][:, yr], 90, axis=1)
    t["ndmi_annual"] = C._nanmean(d["ndmi"][:, yr], 1, 6)
    iy = d["emb_years"].index(s["year"])
    t["ae_prob"] = mangrove_prob(model, d["emb"][:, iy])
    # 200 m blocks for cross-validation inside a site
    t["block"] = pd.factorize(pd.Series(list(zip(t.chunk, (t.x // 200).astype(int), (t.y // 200).astype(int)))))[0]
    return t, d["emb"][:, iy]


def agreement(tabs, thr):
    """IoU / precision / recall of candidate canopy maps against drone canopy >= 0.5."""
    rows = []
    for site, t in tabs.items():
        ok = t.ndvi.notna() & t.ae_prob.notna()
        truth = (t.canopy >= 0.5).values[ok]
        ndvi, gmw, ae = t.ndvi.values[ok], t.gmw.values[ok], t.ae_prob.values[ok] >= 0.5
        own, transfer = thr[site]["own"], thr[site]["transfer"]
        cands = {
            "GMW 2020 extent": gmw,
            "embedding map (pooled logreg)": ae,
            "NDVI >= threshold from the other sites": ndvi >= transfer,
            "GMW extent and NDVI >= threshold from the other sites": gmw & (ndvi >= transfer),
            "embedding map and NDVI >= threshold from the other sites": ae & (ndvi >= transfer),
            "embedding map and NDVI >= this site's best threshold (optimistic)": ae & (ndvi >= own),
        }
        for name, pred in cands.items():
            rows.append(dict(site=site, map=name, n=int(ok.sum()), canopy_share=float(truth.mean()),
                             mapped_share=float(pred.mean()), **C.binary_scores(pred, truth)))
    return pd.DataFrame(rows)


def fraction_errors(tabs, embs, seed=0):
    """Mean absolute error and R2 of canopy-fraction estimates. Ridge models are scored out of
    fold: inside a site by 200 m blocks, and across sites (fitted on the other sites)."""
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    rows = []

    def score(site, name, pred, y, how):
        rows.append(dict(site=site, estimate=name, fit=how, n=len(y), mae=float(np.abs(pred - y).mean()),
                         bias=float((pred - y).mean()),
                         r2=float(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())))

    feats = {}
    for site, t in tabs.items():
        ok = (t.ndvi.notna() & t.ndvi_flight.notna() & t.ndmi.notna() & t.ae_prob.notna()
              & np.isfinite(embs[site]).all(1)).values
        s2 = t[["ndvi", "ndvi_flight", "ndmi", "mndwi"]].values
        feats[site] = dict(ok=ok, y=t.canopy.values, block=t.block.values, s2=s2, emb=embs[site],
                           both=np.hstack([s2, embs[site]]))
    for site, t in tabs.items():
        F = feats[site]
        ok, y = F["ok"], F["y"][F["ok"]]
        score(site, "GMW 2020 extent as 0/1", t.gmw.values[ok].astype(float), y, "none")
        score(site, "embedding map probability", t.ae_prob.values[ok], y, "none")
        others = [s for s in tabs if s != site]
        for key, label in (("s2", "Sentinel-2 NDVI+NDMI+MNDWI, ridge"), ("emb", "embedding (64-d), ridge"),
                           ("both", "embedding + Sentinel-2, ridge")):
            X = F[key][ok]
            pred = np.zeros(len(y))
            g = F["block"][ok]
            for tr, te in GroupKFold(min(5, len(np.unique(g)))).split(X, y, g):
                pred[te] = make_pipeline(StandardScaler(), Ridge(1.0)).fit(X[tr], y[tr]).predict(X[te])
            score(site, label, np.clip(pred, 0, 1), y, "same site, 200 m blocks held out")
            Xo = np.vstack([feats[o][key][feats[o]["ok"]] for o in others])
            yo = np.concatenate([feats[o]["y"][feats[o]["ok"]] for o in others])
            m = make_pipeline(StandardScaler(), Ridge(1.0)).fit(Xo, yo)
            score(site, label, np.clip(m.predict(X), 0, 1), y, "other sites only")
    return pd.DataFrame(rows)


def group_rows(cfg, site, d, t, model, data):
    """Indicators by drone canopy cover inside the mapped extent: does a storm drop or a trend
    scale with how much canopy the cell actually had?"""
    from .classifier import mangrove_prob
    area = AREA_OF[site]
    sf = Path(data) / area / "storms.csv"
    storms = pd.read_csv(sf) if sf.exists() else None
    events = A.select_events(storms, cfg["areas"][area].get("events"), d["months"], cfg["storm_km"],
                             cfg["storm_min_kt"])
    cf = Path(data) / area / "climate.csv"
    clim = pd.read_csv(cf) if cf.exists() else None
    flight = f"{cfg['drone']['sites'][site]['year']}-{cfg['drone']['sites'][site]['month']:02d}"
    prob = mangrove_prob(model, d["emb"])
    years, ann = C.annual_mean(C.anomaly(d["ndvi"], d["months"]), d["months"])
    slope = C.theil_sen(ann, years) * 10
    in_extent = t.gmw.values | (t.ae_prob.values >= 0.5)
    rows = []
    for lo, hi, label in BINS:
        g = in_extent & (t.canopy.values > lo) & (t.canopy.values <= hi) if lo >= 0 else \
            in_extent & (t.canopy.values <= hi)
        if g.sum() < 30:
            continue
        base = dict(site=site, group=label, n=int(g.sum()))
        rows.append(dict(base, indicator="NDVI, flight-year mean (median)", value=float(np.nanmedian(t.ndvi.values[g]))))
        rows.append(dict(base, indicator="NDVI trend per decade (median)", value=float(np.nanmedian(slope[g]))))
        rows.append(dict(base, indicator="embedding map calls it mangrove at flight year (%)",
                         value=float(100 * (t.ae_prob.values[g] >= .5).mean())))
        yrs = d["emb_years"]
        for i in range(len(yrs) - 2):                 # every two-year step, as a baseline for events
            was = g & (prob[:, i] >= .5)
            if was.sum() >= 30:
                rows.append(dict(base, n=int(was.sum()),
                                 indicator=f"embedding map: mangrove in {yrs[i]}, not in {yrs[i + 2]} (%)",
                                 value=float(100 * (prob[was, i + 2] < .5).mean())))
        if clim is not None:
            ser = dict(ndvi_anom=C._nanmedian(C.anomaly(d["ndvi"][g], d["months"]).T))
            for r in A.climate_rows(site, d, clim, ser, n_perm=1000)[:3]:
                rows.append(dict(base, n=r["n"], indicator=r["indicator"] + " (Spearman r)", value=r["value"],
                                 note=r["note"]))
        for e in events:
            if e["month"] <= flight:
                continue                       # canopy cover is only known at the flight date
            eff = C.event_effect(d["ndvi"], d["months"], e["month"])
            for w, when in (("post", "1-4 months after"), ("later", "10-13 months after")):
                v = eff[w][g]
                if np.isfinite(v).sum() < 30:
                    continue
                rows.append(dict(base, indicator=f"{e['name']}: NDVI change {when} (median)",
                                 value=float(np.nanmedian(v))))
                rows.append(dict(base, indicator=f"{e['name']}: cells with NDVI drop > {cfg['damage_drop']} {when} (%)",
                                 value=float(100 * (v[np.isfinite(v)] < -cfg["damage_drop"]).mean())))
            y = int(e["date"][:4])
            yrs = d["emb_years"]
            after = y + 1 if y + 1 in yrs else y
            if y - 1 in yrs and after in yrs:
                was = g & (prob[:, yrs.index(y - 1)] >= .5)
                if was.sum() >= 30:
                    rows.append(dict(base, n=int(was.sum()),
                                     indicator=f"{e['name']}: embedding map mangrove in {y - 1}, not in {after} (%)",
                                     value=float(100 * (prob[was, yrs.index(after)] < .5).mean())))
    return rows


def series_rows(site, d, t):
    rows = []
    in_extent = t.gmw.values | (t.ae_prob.values >= 0.5)
    for label, g in (("canopy >= 50%", in_extent & (t.canopy.values >= .5)),
                     ("extent, canopy < 5%", in_extent & (t.canopy.values < .05))):
        if g.sum() < 30:
            continue
        med = C._nanmedian(d["ndvi"][g].T)
        rows += [dict(site=site, group=label, n=int(g.sum()), month=m, ndvi=float(v))
                 for m, v in zip(d["months"], med)]
    return rows


def sensitivity(tabs):
    """Canopy test with other Sentinel-2 summaries: IoU of (embedding map and feature >= threshold)
    against drone canopy, threshold from this site (optimistic) or from the other sites. The
    `_norm` variants rescale the feature by its 5th-95th percentile range inside the site's
    mapped extent, which needs no labels."""
    feats = {}
    for site, t in tabs.items():
        ext = (t.ae_prob >= .5).values
        f = dict(ndvi_flight_year_mean=t.ndvi.values, ndvi_flight_month=t.ndvi_flight.values,
                 ndvi_flight_year_p90=t.ndvi_p90.values, ndmi_flight_year_mean=t.ndmi_annual.values)
        for k in list(f):
            lo, hi = np.nanpercentile(f[k][ext], [5, 95])
            f[k + "_norm"] = (f[k] - lo) / (hi - lo)
        feats[site] = (f, ext, (t.canopy >= .5).values)
    rows = []
    for k in next(iter(feats.values()))[0]:
        for site, (f, ext, truth) in feats.items():
            own = C.best_threshold(f[k], truth)[0]
            oth = [o for o in feats if o != site]
            tr = C.best_threshold(np.concatenate([feats[o][0][k] for o in oth]),
                                  np.concatenate([feats[o][2] for o in oth]))[0]
            rows.append(dict(feature=k, site=site, own_threshold=own, transfer_threshold=tr,
                             iou_own_threshold=C.binary_scores(ext & (f[k] >= own), truth)["iou"],
                             iou_transfer_threshold=C.binary_scores(ext & (f[k] >= tr), truth)["iou"]))
    return pd.DataFrame(rows)


def water_check(tabs):
    """Is 'MNDWI > 0.2 and NDVI < 0.1' open water? Scored against drone water >= 50%."""
    rows = []
    for site, t in tabs.items():
        ok = t.ndvi_flight.notna().values
        pred = ((t.mndwi > 0.2) & (t.ndvi_flight < 0.1)).values[ok]
        truth = (t.water >= 0.5).values[ok]
        rows.append(dict(site=site, map="Sentinel-2 open water rule (MNDWI > 0.2, NDVI < 0.1), flight month +-1",
                         n=int(ok.sum()), canopy_share=float(truth.mean()), mapped_share=float(pred.mean()),
                         **C.binary_scores(pred, truth)))
    return pd.DataFrame(rows)


def main():
    polite()
    cfg = load_config()
    data, res = HERE / cfg["data_dir"], HERE / cfg["results_dir"]
    res.mkdir(exist_ok=True)
    from .classifier import load_model
    model = load_model(cfg)
    sites = list(cfg["drone"]["sites"])
    D = {s: load_site(cfg, s, data) for s in sites}
    tabs, embs = {}, {}
    for s in sites:
        tabs[s], embs[s] = site_table(cfg, s, D[s], model)
    # NDVI thresholds: best IoU against canopy >= 0.5, per site, from the other sites, and pooled
    def fit(names):
        t = pd.concat([tabs[n] for n in names])
        return C.best_threshold(t.ndvi.values, (t.canopy >= .5).values)[0]
    thr = {s: dict(own=fit([s]), transfer=fit([o for o in sites if o != s])) for s in sites}
    baja = [s for s in sites if s != "jamaica"]
    out = dict(ndvi_baja=fit(baja), ndvi_all=fit(sites), per_site=thr,
               note="NDVI (Sentinel-2 TOA, mean of the flight year) that best separates cells with >= 50% "
                    "drone mangrove canopy; ndvi_baja is fitted on La Paz and Puerto San Carlos")
    json.dump(out, open(res / "drone_threshold.json", "w"), indent=1)
    agr = pd.concat([agreement(tabs, thr), water_check(tabs)], ignore_index=True)
    agr.round(4).to_csv(res / "drone_canopy_agreement.csv", index=False)
    sensitivity(tabs).round(4).to_csv(res / "drone_threshold_sensitivity.csv", index=False)
    fraction_errors(tabs, embs).round(4).to_csv(res / "drone_canopy_fraction.csv", index=False)
    rows, ser, corr = [], [], []
    for s in sites:
        rows += group_rows(cfg, s, D[s], tabs[s], model, data)
        ser += series_rows(s, D[s], tabs[s])
        t = tabs[s]
        from scipy.stats import spearmanr
        for target in ("canopy", "veg"):
            for feat in ("ndvi", "ndvi_flight", "ndmi", "ae_prob"):
                ok = t[feat].notna()
                corr.append(dict(site=s, target=f"drone {target} fraction", feature=feat, n=int(ok.sum()),
                                 spearman=float(spearmanr(t[feat][ok], t[target][ok])[0])))
    pd.DataFrame(rows).round(4).to_csv(res / "drone_groups.csv", index=False)
    pd.DataFrame(ser).round(4).to_csv(res / "drone_series.csv", index=False)
    pd.DataFrame(corr).round(4).to_csv(res / "drone_correlation.csv", index=False)
    print(json.dumps({k: v for k, v in out.items() if k != "note"}))
    print(agr.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
