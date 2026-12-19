"""Storm placebo test with Sentinel-2 and the embeddings, from the cached inputs (no Earth Engine).

    python -m storms.sentinel2

Writes results/storm_rows.csv (one row per area, storm and quantity, with a 95% interval),
results/events.csv (the dated events used), results/storm_table.csv (one row per area and
storm) and results/figures/storms.png. The storm part of wp/8_risk_factors/risk/indicators.py
(run_area) at edfce2a, with the other indicators removed.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from . import analysis as A
from . import core as C
from .data import HERE, load_area, load_classifier, load_config, mangrove_prob, polite
from .figures import fig_storms, storm_table


def run_area(name, cfg, data, model, n_boot=300):
    d = load_area(Path(data) / name, cfg["start"], cfg["end"])
    pts = d["pts"]
    blocks = C.block_ids(pts.lon.values, pts.lat.values, cfg["block_deg"])
    storms = pd.read_csv(Path(data) / name / "storms.csv")
    spec = cfg["areas"][name]
    events = A.select_events(storms, spec.get("events") or [], d["months"], cfg["storm_km"], cfg["storm_min_kt"])
    prob = mangrove_prob(model, d["emb"])
    ev_months = [e["month"] for e in events]
    ev_years = sorted({int(e["date"][:4]) for e in events})
    rows = []
    for e in events:
        r, eff = A.event_rows(name, d, e, ev_months, blocks, cfg["damage_drop"], "ndvi", n_boot)
        rows += r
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
    ev = pd.DataFrame(events)
    if len(ev):
        ev.insert(0, "area", name)
    return rows, ev


def main():
    import matplotlib
    matplotlib.use("Agg")
    polite()
    cfg = load_config()
    data, res = HERE / cfg["data_dir"], HERE / cfg["results_dir"]
    (res / "figures").mkdir(parents=True, exist_ok=True)
    model = load_classifier()
    rows, events = [], []
    for name in cfg["areas"]:
        r, ev = run_area(name, cfg, data, model)
        rows += r
        events.append(ev)
        print(name, len(ev), "events", flush=True)
    out = pd.DataFrame(rows)
    out[["value", "lo", "hi"]] = out[["value", "lo", "hi"]].astype(float).round(4)
    out.to_csv(res / "storm_rows.csv", index=False)
    ev = pd.concat(events, ignore_index=True)
    ev.to_csv(res / "events.csv", index=False)
    st = storm_table(pd.read_csv(res / "storm_rows.csv"), pd.read_csv(res / "events.csv"))
    st.round(4).to_csv(res / "storm_table.csv", index=False)
    fig_storms(st, cfg, res / "figures" / "storms.png")


if __name__ == "__main__":
    main()
