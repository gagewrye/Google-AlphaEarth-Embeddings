"""The storm placebo test on Landsat 8 and 9 (Hurricane Odile, 2014), from the cached inputs.

    python -m storms.landsat     # results/landsat/landsat_storms.csv

The `landsat` part of wp/8_risk_factors/risk/lead_analysis.py at edfce2a, unchanged except
that the area-median series file is not written.
"""
import numpy as np
import pandas as pd

from . import analysis as A
from . import core as C
from .data import HERE, load_area, load_config, polite
from .figures import storm_table


def looks(d, event_month):
    """Clear looks around an event: median looks per pixel in the pre and post windows, and the
    share of pixels with at least one clear month in both."""
    months = d["months"]
    pre = C._window(months, event_month, *C.WINDOWS["pre"])
    post = C._window(months, event_month, *C.WINDOWS["post"])
    if not pre.any() or not post.any():
        return dict(looks_pre=np.nan, looks_post=np.nan, pixels_usable_pct=np.nan)
    x = d["ndvi"]
    both = np.isfinite(x[:, pre]).any(1) & np.isfinite(x[:, post]).any(1)
    return dict(looks_pre=float(np.median(d["n"][:, pre].sum(1))), looks_post=float(np.median(d["n"][:, post].sum(1))),
                pixels_usable_pct=float(100 * both.mean()))


def landsat(cfg, data, res):
    L = cfg["landsat"]
    rows, events, extra = [], [], []
    for name in L["areas"]:
        path = data / name
        if (path / "NO_MANGROVE.txt").exists():
            extra.append(dict(area=name, event="", note=(path / "NO_MANGROVE.txt").read_text()))
            continue
        d = load_area(path, L["start"], cfg["end"], series="ls")
        blocks = C.block_ids(d["pts"].lon.values, d["pts"].lat.values, cfg["block_deg"])
        spec = cfg["areas"].get(name) or L["extra_areas"][name]
        ev = A.select_events(pd.read_csv(path / "storms_2013.csv"), spec.get("events"), d["months"],
                             cfg["storm_km"], cfg["storm_min_kt"])
        months_ev = [e["month"] for e in ev]
        for e in ev:
            r, eff = A.event_rows(name, d, e, months_ev, blocks, cfg["damage_drop"], "ndvi")
            rows += r
            rec, seen = C.recovery(d["ndvi"], d["months"], e["month"])
            hit = np.isfinite(eff["post"]) & (eff["post"] < -cfg["damage_drop"])
            if hit.sum() >= 30:
                rows.append(A._row(name, "storm", f"{e['name']}: dropped pixels not back to their pre-storm NDVI by the end of the record",
                                   C.block_bootstrap(C.share(~np.isfinite(rec), hit), blocks), hit.sum(), "%", "Landsat"))
            # dense canopy only (pixel's median NDVI over the record >= 0.4), event and placebo years
            dense = C._nanmedian(d["ndvi"]) >= 0.4
            dd = dict(dense_n=int(dense.sum()))
            if dense.sum() >= 100:
                sub = dict(months=d["months"], ndvi=d["ndvi"][dense])
                rr, _ = A.event_rows(name, sub, e, months_ev, blocks[dense], cfg["damage_drop"], "ndvi")
                q = {x["indicator"].split(": ")[1]: x for x in rr}
                k1, k2 = "pixels with NDVI drop > 0.1 1-4 months after", "placebo years, pixels with NDVI drop > 0.1"
                if k1 in q:
                    dd.update(dense_drop_pct=q[k1]["value"], dense_drop_lo=q[k1]["lo"], dense_drop_hi=q[k1]["hi"])
                if k2 in q:
                    dd.update(dense_placebo_max=q[k2]["hi"])
            extra.append(dict(area=name, event=e["name"], **looks(d, e["month"]), **dd))
            events.append(dict(area=name, **e))
    st = storm_table(pd.DataFrame(rows), pd.DataFrame(events))
    st = st.drop(columns=[c for c in st.columns if c.startswith("ae_")])
    st = st.merge(pd.DataFrame(extra), on=["area", "event"], how="outer")
    st.round(3).to_csv(res / "landsat_storms.csv", index=False)
    print(st.drop(columns=["note", "date"], errors="ignore").round(2).to_string(index=False))


def main():
    polite()
    cfg = load_config()
    data, res = HERE / cfg["data_dir"], HERE / cfg["results_dir"] / "landsat"
    res.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    landsat(cfg, data, res)


if __name__ == "__main__":
    main()
