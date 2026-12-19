"""Storm rows for one area from its cached series. Pure numpy/pandas (no Earth Engine).

Every result is a row: area, factor, indicator, value, lo, hi (95% interval from resampling
1 km spatial blocks), n (pixels), unit, source (S2 = Sentinel-2, AE = AlphaEarth embeddings)
and note. Copied unchanged from the WP8 package (wp/8_risk_factors/risk/analysis.py at
edfce2a), keeping only the storm functions.
"""
import numpy as np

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
