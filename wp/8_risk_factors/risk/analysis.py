"""Risk indicators for one area from its cached series. Pure numpy/pandas (no Earth Engine).

Every indicator is a row: area, factor, indicator, value, lo, hi (95% interval from resampling
1 km spatial blocks), n (pixels), unit, source (S2 = Sentinel-2, AE = AlphaEarth embeddings,
ERA5/CHIRPS/IBTrACS = context) and note.
"""
import numpy as np
import pandas as pd

from . import core as C


def _row(area, factor, indicator, est, n, unit, source, note=""):
    v, lo, hi = est if isinstance(est, tuple) else (est, np.nan, np.nan)
    return dict(area=area, factor=factor, indicator=indicator, value=v, lo=lo, hi=hi, n=int(n),
                unit=unit, source=source, note=note)


def select_events(storms, extra, months, km=100, min_kt=34):
    """Events for an area: IBTrACS storms that came within km at tropical-storm strength, plus
    the hand-listed ones. Each is a dict(name, date, month, source, note)."""
    ev = []
    if storms is not None and len(storms):
        for r in storms.itertuples():
            if r.min_dist_km <= km and r.wind_kt >= min_kt and r.date[:7] in months:
                ev.append(dict(name=f"{r.name} {r.date[:4]}", date=r.date, month=r.date[:7],
                               source="IBTrACS",
                               note=f"closest approach {r.min_dist_km:.0f} km, {r.wind_kt:.0f} kt there"))
    for e in extra or []:
        ev.append(dict(name=f"{e['name']} {e['date'][:4]}", date=e["date"], month=e["date"][:7],
                       source="config", note=e.get("note", "")))
    seen, out = set(), []
    for e in sorted(ev, key=lambda e: e["date"]):
        if e["month"] not in seen:                   # two storms in one month are one event
            seen.add(e["month"])
            out.append(e)
        else:
            first = next(o for o in out if o["month"] == e["month"])
            first["name"] = first["name"][:-5] + "+" + e["name"]
            first["note"] = first["note"] + "; " + e["name"][:-5] + ": " + e["note"]
    return out


def event_rows(area, d, event, all_months, blocks, drop=0.1, index="ndvi", n_boot=300):
    """Before/after change of the seasonally adjusted index around one event, with the same
    calculation at the same calendar month of event-free years as a placebo."""
    months = d["months"]
    x = d[index]
    rows = []
    eff = C.event_effect(x, months, event["month"])
    plc = C.placebo_months(months, event["month"], all_months)
    p_med, p_dmg = [], []
    for m in plc:
        e = C.event_effect(x, months, m)["post"]
        ok = np.isfinite(e)
        if ok.sum() >= 30:
            p_med.append(float(np.nanmedian(e)))
            p_dmg.append(float(100 * (e[ok] < -drop).mean()))
    tag = event["name"]
    for w in ("post", "later"):
        e = eff[w]
        ok = np.isfinite(e)
        if ok.sum() < 30:
            continue
        when = "1-4 months after" if w == "post" else "10-13 months after"
        rows.append(_row(area, "storm", f"{tag}: {index.upper()} change {when}",
                         C.block_bootstrap(C.med(e), blocks, n_boot), ok.sum(), index, "S2", event["note"]))
        rows.append(_row(area, "storm", f"{tag}: pixels with {index.upper()} drop > {drop} {when}",
                         C.block_bootstrap(C.share(e < -drop, ok), blocks, n_boot), ok.sum(), "%", "S2"))
    if p_med:
        rows.append(_row(area, "storm", f"{tag}: placebo years, {index.upper()} change 1-4 months after",
                         (float(np.median(p_med)), float(np.min(p_med)), float(np.max(p_med))),
                         len(p_med), index, "S2", "value = median, lo/hi = range over event-free years"))
        rows.append(_row(area, "storm", f"{tag}: placebo years, pixels with {index.upper()} drop > {drop}",
                         (float(np.median(p_dmg)), float(np.min(p_dmg)), float(np.max(p_dmg))),
                         len(p_dmg), "%", "S2", "value = median, lo/hi = range over event-free years"))
    return rows, eff


def ae_event_rows(area, d, prob, event, event_years, blocks, eff_post, n_boot=300, seed=0):
    """What the annual embeddings show for the same event: pixels that stop being classed as
    mangrove, how far the embedding moved compared with event-free year pairs, and how much of
    the Sentinel-2 change a linear map of the embedding change explains (cross-validated)."""
    years = d["emb_years"]
    y = int(event["date"][:4])
    before = y - 1
    after = y + 1 if y + 1 in years else y
    if before not in years or after not in years:
        return []
    ib, ia = years.index(before), years.index(after)
    emb = d["emb"]
    ok = np.isfinite(emb[:, ib]).all(1) & np.isfinite(emb[:, ia]).all(1)
    tag, rows = event["name"], []
    span = f"{before} to {after}" + ("" if after == y + 1 else " (event-year map; next year not released)")
    was = ok & (prob[:, ib] >= 0.5)
    rows.append(_row(area, "storm", f"{tag}: mapped mangrove before, not after ({span})",
                     C.block_bootstrap(C.share(prob[:, ia] < 0.5, was), blocks, n_boot), was.sum(), "%", "AE"))
    dist = C.cosine_distance(emb[:, ib], emb[:, ia])
    lag = after - before
    plc = [float(np.nanmedian(C.cosine_distance(emb[:, i], emb[:, i + lag])))
           for i in range(len(years) - lag)
           if not any(years[i] < ey <= years[i + lag] or ey == years[i] for ey in event_years)]
    rows.append(_row(area, "storm", f"{tag}: embedding cosine distance {span}",
                     C.block_bootstrap(C.med(dist), blocks, n_boot), ok.sum(), "cosine distance", "AE"))
    if plc:
        rows.append(_row(area, "storm", f"{tag}: embedding cosine distance, event-free year pairs",
                         (float(np.median(plc)), float(np.min(plc)), float(np.max(plc))), len(plc),
                         "cosine distance", "AE", "value = median, lo/hi = range over year pairs"))
    r2 = cv_r2(emb[:, ia] - emb[:, ib], eff_post, blocks, seed)
    if r2 is not None:
        rows.append(_row(area, "storm", f"{tag}: Sentinel-2 NDVI change explained by embedding change",
                         r2, (ok & np.isfinite(eff_post)).sum(), "R2 (5-fold by 1 km block)", "AE+S2",
                         "ridge regression; 0 = no better than the mean"))
    return rows


def cv_r2(X, y, groups, seed=0, alpha=1.0):
    """Cross-validated R2 of a ridge regression, folds made of whole spatial blocks."""
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    ok = np.isfinite(X).all(1) & np.isfinite(y)
    if ok.sum() < 100 or len(np.unique(groups[ok])) < 5:
        return None
    X, y, g = X[ok], y[ok], groups[ok]
    pred = np.zeros_like(y)
    for tr, te in GroupKFold(5).split(X, y, g):
        pred[te] = make_pipeline(StandardScaler(), Ridge(alpha)).fit(X[tr], y[tr]).predict(X[te])
    return float(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def trend_rows(area, d, blocks, canopy_ndvi, n_boot=300):
    months = d["months"]
    rows, extra = [], {}
    for index in ("ndvi", "ndmi"):
        x = d[index]
        a = C.anomaly(x, months)
        years, ann = C.annual_mean(a, months)
        slope = C.theil_sen(ann, years) * 10                  # per decade
        ok = np.isfinite(slope)
        extra[f"{index}_slope"] = slope
        f = "canopy trend" if index == "ndvi" else "canopy moisture trend"
        span = f"{months[0][:4]}-{months[-1][:4]}"
        rows.append(_row(area, f, f"{index.upper()} trend {span}",
                         C.block_bootstrap(C.med(slope), blocks, n_boot), ok.sum(), f"{index} per decade", "S2",
                         "Theil-Sen slope of seasonally adjusted annual means"))
        rows.append(_row(area, f, f"pixels with {index.upper()} falling faster than 0.1 per decade",
                         C.block_bootstrap(C.share(slope < -0.1, ok), blocks, n_boot), ok.sum(), "%", "S2"))
        rows.append(_row(area, f, f"pixels with {index.upper()} rising faster than 0.1 per decade",
                         C.block_bootstrap(C.share(slope > 0.1, ok), blocks, n_boot), ok.sum(), "%", "S2"))
    ndvi = d["ndvi"]
    recent = C._nanmean(ndvi[:, -36:], 1, 12)
    early = C._nanmean(ndvi[:, :24], 1, 8)
    last = C._nanmean(ndvi[:, -24:], 1, 8)
    extra.update(recent=recent, early=early, last=last)
    ok = np.isfinite(recent)
    rows.append(_row(area, "canopy cover", "NDVI, mean of the last 36 months",
                     C.block_bootstrap(C.med(recent), blocks, n_boot), ok.sum(), "ndvi", "S2"))
    rows.append(_row(area, "canopy cover", f"mapped mangrove extent without closed canopy (NDVI < {canopy_ndvi:.2f})",
                     C.block_bootstrap(C.share(recent < canopy_ndvi, ok), blocks, n_boot), ok.sum(), "%", "S2",
                     "threshold fitted to drone canopy labels; GMW 2020 extent pixels"))
    ok2 = np.isfinite(early) & np.isfinite(last)
    had = ok2 & (early >= canopy_ndvi)
    rows.append(_row(area, "canopy loss", "canopy pixels in 2017-18 that fell below the canopy threshold in the last 24 months",
                     C.block_bootstrap(C.share(last < canopy_ndvi, had), blocks, n_boot), had.sum(), "%", "S2"))
    rows.append(_row(area, "canopy loss", "pixels below the canopy threshold in 2017-18 that rose above it in the last 24 months",
                     C.block_bootstrap(C.share(last >= canopy_ndvi, ok2 & (early < canopy_ndvi)), blocks, n_boot),
                     (ok2 & (early < canopy_ndvi)).sum(), "%", "S2"))
    # current condition: last 12 months against the pixel's own earlier seasonal norm
    ex = np.zeros(len(months), bool)
    ex[-12:] = True
    cur = C._nanmean(C.anomaly(ndvi, months, exclude=ex)[:, -12:], 1, 4)
    okc = np.isfinite(cur)
    extra["current"] = cur
    rows.append(_row(area, "current condition", f"NDVI in the last 12 months against the pixel's earlier norm",
                     C.block_bootstrap(C.med(cur), blocks, n_boot), okc.sum(), "ndvi", "S2"))
    rows.append(_row(area, "current condition", "pixels more than 0.1 NDVI below their earlier norm",
                     C.block_bootstrap(C.share(cur < -0.1, okc), blocks, n_boot), okc.sum(), "%", "S2"))
    # open water (erosion, impoundment, subsidence): MNDWI > 0.2 and NDVI < 0.1 in most clear months
    w = np.where(np.isfinite(ndvi) & np.isfinite(d["mndwi"]),
                 ((d["mndwi"] > 0.2) & (ndvi < 0.1)).astype(np.float32), np.nan)
    wet0, wet1 = C._nanmean(w[:, :36], 1, 12), C._nanmean(w[:, -36:], 1, 12)
    okw = np.isfinite(wet0) & np.isfinite(wet1)
    extra.update(wet0=wet0, wet1=wet1)
    rows.append(_row(area, "open water", "pixels that are open water in most clear months, first 36 months",
                     C.block_bootstrap(C.share(wet0 > 0.5, okw), blocks, n_boot), okw.sum(), "%", "S2",
                     "MNDWI > 0.2 and NDVI < 0.1; tide stage affects single months, not the 36-month share"))
    rows.append(_row(area, "open water", "pixels that are open water in most clear months, last 36 months",
                     C.block_bootstrap(C.share(wet1 > 0.5, okw), blocks, n_boot), okw.sum(), "%", "S2"))
    rows.append(_row(area, "open water", "pixels that turned from not-water to open water (first to last 36 months)",
                     C.block_bootstrap(C.share(wet1 > 0.5, okw & (wet0 <= 0.5)), blocks, n_boot),
                     (okw & (wet0 <= 0.5)).sum(), "%", "S2"))
    return rows, extra


def ae_rows(area, d, prob, blocks, extra, canopy_ndvi, n_boot=300):
    """Extent change according to the annual embeddings, and whether it agrees with Sentinel-2."""
    years = d["emb_years"]
    emb = d["emb"]
    i17, i18, i24, i25 = (years.index(y) for y in (2017, 2018, 2024, 2025))
    ok = np.isfinite(emb).all((1, 2))
    was = ok & (prob[:, i17] >= .5) & (prob[:, i18] >= .5)
    lost = was & (prob[:, i24] < .5) & (prob[:, i25] < .5)
    rows = [_row(area, "extent loss", "GMW 2020 extent pixels the embedding model maps as mangrove (2020)",
                 C.block_bootstrap(C.share(prob[:, years.index(2020)] >= .5, ok), blocks, n_boot), ok.sum(), "%", "AE"),
            _row(area, "extent loss", "mapped mangrove in 2017 and 2018, not mangrove in 2024 and 2025",
                 C.block_bootstrap(C.share(lost, was), blocks, n_boot), was.sum(), "%", "AE",
                 "pixel-level; no minimum patch size, so it includes edge noise")]
    drift = C.cosine_distance(emb[:, [i17, i18]].mean(1), emb[:, [i24, i25]].mean(1))
    rows.append(_row(area, "extent loss", "embedding cosine distance, 2017-18 to 2024-25",
                     C.block_bootstrap(C.med(drift), blocks, n_boot), ok.sum(), "cosine distance", "AE"))
    early, last = extra["early"], extra["last"]
    both = was & np.isfinite(early) & np.isfinite(last)
    s2_lost = both & (early >= canopy_ndvi) & (last < canopy_ndvi)
    ae_lost = both & lost
    n_either = int((s2_lost | ae_lost).sum())
    rows.append(_row(area, "extent loss", "pixels lost according to both sources, share of those lost by either",
                     100 * (s2_lost & ae_lost).sum() / n_either if n_either else np.nan, n_either, "%", "AE+S2",
                     f"S2 canopy loss n={int(s2_lost.sum())}, AE loss n={int(ae_lost.sum())}"))
    # does the embedding carry the Sentinel-2 trend?
    r2 = cv_r2(emb[:, [i24, i25]].mean(1) - emb[:, [i17, i18]].mean(1), last - early, blocks)
    if r2 is not None:
        rows.append(_row(area, "canopy trend", "Sentinel-2 NDVI change (2017-18 to last 24 months) explained by embedding change",
                         r2, both.sum(), "R2 (5-fold by 1 km block)", "AE+S2", "ridge regression"))
    return rows


def climate_rows(area, d, clim, extra_series, n_perm=2000, seed=0):
    """Association (not cause) between the area's monthly NDVI anomaly and rainfall, plus the
    coldest month on record as a freeze screen."""
    months = d["months"]
    clim = clim.set_index("month").reindex(months)
    rows = []
    rain = clim.rain_mm.values.astype(float)
    a = extra_series["ndvi_anom"]
    rng = np.random.default_rng(seed)
    from scipy.stats import spearmanr
    for k in (3, 6, 12):
        tot = pd.Series(rain).rolling(k, min_periods=k).sum().values
        m = C.moy(months)
        an = tot - np.array([np.nanmean(tot[m == j]) for j in range(12)])[m]
        ok = np.isfinite(an) & np.isfinite(a)
        if ok.sum() < 36:
            continue
        r = spearmanr(an[ok], a[ok])[0]
        null = [abs(spearmanr(np.roll(an[ok], s), a[ok])[0])
                for s in rng.integers(12, ok.sum() - 12, n_perm)]
        p = float((np.array(null) >= abs(r)).mean())
        rows.append(_row(area, "drought / freshwater", f"correlation of monthly NDVI anomaly with rain over the previous {k} months",
                         float(r), ok.sum(), "Spearman r", "S2+CHIRPS",
                         f"association only; circular-shift p = {p:.3f}; n = months"))
    ann = clim.assign(y=[m[:4] for m in months]).groupby("y").rain_mm.sum(min_count=11)
    rows.append(_row(area, "drought / freshwater", "annual rainfall, median over complete years",
                     (float(ann.median()), float(ann.min()), float(ann.max())), ann.notna().sum(), "mm",
                     "CHIRPS", "lo/hi = driest and wettest year; 5 km grid"))
    tmin = clim.t_min_c.astype(float)
    if tmin.notna().any():
        rows.append(_row(area, "freeze", "coldest monthly minimum air temperature on record",
                         float(tmin.min()), tmin.notna().sum(), "deg C", "ERA5-Land",
                         f"in {tmin.idxmin()}; 9 km grid, land cells only; mangrove leaf damage starts near -4 to -6 C"))
    return rows


def area_series(d, prob=None):
    """Area-median monthly series for plotting and for the rainfall association."""
    months = d["months"]
    out = pd.DataFrame(dict(month=months))
    for index in ("ndvi", "ndmi", "mndwi"):
        x = d[index]
        out[index] = C._nanmedian(x.T)
        out[f"{index}_anom"] = C._nanmedian(C.anomaly(x, months).T)
    out["valid_share"] = np.isfinite(d["ndvi"]).mean(0)
    out.loc[out.valid_share < 0.2, [c for c in out.columns if c not in ("month", "valid_share")]] = np.nan
    return out
