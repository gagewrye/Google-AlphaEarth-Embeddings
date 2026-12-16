"""Step 2: risk indicators per area, from the cache written by risk.pull.

    python -m risk.indicators                    # every area in config.yaml
    python -m risk.indicators --areas my_lagoon --event "Norma:2023-10-21"

Writes results/indicators.csv (one row per area and indicator, with a 95% interval),
results/events.csv (the dated events used) and results/series/<area>.csv (area-median monthly
series). Areas given with --areas that are not in config.yaml are read from data/<name>/.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import analysis as A
from . import core as C
from . import polite
from .ee_pull import load_area
from .pull import HERE, load_config

DEFAULT_CANOPY_NDVI = 0.30


def canopy_threshold(results):
    f = Path(results) / "drone_threshold.json"
    return json.load(open(f))["ndvi_baja"] if f.exists() else DEFAULT_CANOPY_NDVI


def run_area(name, cfg, data, model, canopy_ndvi, extra_events=None, n_boot=300):
    from .classifier import mangrove_prob
    d = load_area(Path(data) / name, cfg["start"], cfg["end"])
    pts = d["pts"]
    blocks = C.block_ids(pts.lon.values, pts.lat.values, cfg["block_deg"])
    sf = Path(data) / name / "storms.csv"
    storms = pd.read_csv(sf) if sf.exists() else None
    spec = cfg["areas"].get(name, {})
    events = A.select_events(storms, (spec.get("events") or []) + (extra_events or []), d["months"],
                             cfg["storm_km"], cfg["storm_min_kt"])
    rows = [A._row(name, "area", "sampled pixels inside the GMW 2020 mangrove extent", len(pts), len(pts),
                   "pixels", "GMW")]
    ha = Path(data) / name / "gmw_ha.txt"
    if ha.exists():
        rows.append(A._row(name, "area", "GMW 2020 mangrove extent in the box", float(ha.read_text()), len(pts),
                           "ha", "GMW", "counted at 30 m"))
    r, extra = A.trend_rows(name, d, blocks, canopy_ndvi, n_boot)
    rows += r
    series = A.area_series(d)
    prob = None
    if "emb" in d:
        prob = mangrove_prob(model, d["emb"])
        if {2017, 2018, 2020, 2024, 2025} <= set(d["emb_years"]):
            rows += A.ae_rows(name, d, prob, blocks, extra, canopy_ndvi, n_boot)
        share = pd.DataFrame(dict(year=d["emb_years"],
                                  ae_mangrove_share=np.nanmean(prob >= 0.5, 0)))
        share.to_csv(Path(data) / name / "ae_share.csv", index=False)
    ev_months = [e["month"] for e in events]
    ev_years = sorted({int(e["date"][:4]) for e in events})
    for e in events:
        r, eff = A.event_rows(name, d, e, ev_months, blocks, cfg["damage_drop"], "ndvi", n_boot)
        rows += r
        rows += A.event_rows(name, d, e, ev_months, blocks, cfg["damage_drop"], "ndmi", n_boot)[0]
        if prob is not None:
            rows += A.ae_event_rows(name, d, prob, e, ev_years, blocks, eff["post"], n_boot)
        rec, seen = C.recovery(d["ndvi"], d["months"], e["month"])
        hit = np.isfinite(eff["post"]) & (eff["post"] < -cfg["damage_drop"])
        if hit.sum() >= 30 and seen >= 6:
            rows.append(A._row(name, "storm", f"{e['name']}: dropped pixels not back to their pre-storm NDVI by the end of the record",
                               C.block_bootstrap(C.share(~np.isfinite(rec), hit), blocks, n_boot), hit.sum(), "%",
                               "S2", f"{seen} months of record after the event; back = within 0.05 for 3 months"))
            rows.append(A._row(name, "storm", f"{e['name']}: months to recover, median over dropped pixels that recovered",
                               float(np.nanmedian(rec[hit])) if np.isfinite(rec[hit]).any() else np.nan,
                               np.isfinite(rec[hit]).sum(), "months", "S2"))
    cf = Path(data) / name / "climate.csv"
    if cf.exists():
        clim = pd.read_csv(cf)
        rows += A.climate_rows(name, d, clim, series)
        series = series.merge(clim, on="month", how="left")
    ev = pd.DataFrame(events)
    if len(ev):
        ev.insert(0, "area", name)
    return rows, series, ev


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config")
    ap.add_argument("--areas", nargs="*")
    ap.add_argument("--event", action="append", default=[], help='extra dated event, "Name:YYYY-MM-DD"')
    ap.add_argument("--data-dir")
    ap.add_argument("--results-dir")
    ap.add_argument("--n-boot", type=int, default=300)
    a = ap.parse_args()
    polite()
    cfg = load_config(a.config)
    data = Path(a.data_dir or HERE / cfg["data_dir"])
    res = Path(a.results_dir or HERE / cfg["results_dir"])
    (res / "series").mkdir(parents=True, exist_ok=True)
    from .classifier import load_model
    model = load_model(cfg, data)
    thr = canopy_threshold(res)
    extra = [dict(name=s.split(":")[0], date=s.split(":")[1]) for s in a.event]
    names = a.areas or list(cfg["areas"])
    rows, events = [], []
    for name in names:
        r, series, ev = run_area(name, cfg, data, model, thr, extra, a.n_boot)
        rows += r
        events.append(ev)
        series.round(4).to_csv(res / "series" / f"{name}.csv", index=False)
        print(name, len(r), "indicators", flush=True)
    out = pd.DataFrame(rows)
    out[["value", "lo", "hi"]] = out[["value", "lo", "hi"]].astype(float).round(4)
    ev = pd.concat(events, ignore_index=True) if events else pd.DataFrame()
    for path, new in ((res / "indicators.csv", out), (res / "events.csv", ev)):
        if path.exists() and a.areas and len(new):          # keep other areas' rows
            old = pd.read_csv(path)
            new = pd.concat([old[~old.area.isin(names)], new], ignore_index=True)
        new.to_csv(path, index=False)


if __name__ == "__main__":
    main()
