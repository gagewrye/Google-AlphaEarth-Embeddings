"""Leads 2 and 3: the storm placebo test on Landsat, and Sentinel-2 surface reflectance beside
top-of-atmosphere.

    python -m risk.lead_analysis landsat   # results/leads/landsat_storms.csv, landsat_series.csv
    python -m risk.lead_analysis sr        # results/leads/sr_vs_toa.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import analysis as A
from . import core as C
from . import polite
from .ee_pull import load_area
from .pull import HERE, load_config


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
    from .figures import storm_table
    L = cfg["leads"]
    rows, events, series, extra = [], [], [], []
    for name in L["landsat_areas"]:
        path = data / name
        if (path / "NO_MANGROVE.txt").exists():
            extra.append(dict(area=name, event="", note=(path / "NO_MANGROVE.txt").read_text()))
            continue
        d = load_area(path, L["landsat_start"], cfg["end"], series="ls")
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
        s = A.area_series(d)
        s.insert(0, "area", name)
        series.append(s[["area", "month", "ndvi", "ndvi_anom", "valid_share"]])
    st = storm_table(pd.DataFrame(rows), pd.DataFrame(events))
    st = st.drop(columns=[c for c in st.columns if c.startswith("ae_")])
    st = st.merge(pd.DataFrame(extra), on=["area", "event"], how="outer")
    st.round(3).to_csv(res / "landsat_storms.csv", index=False)
    pd.concat(series).round(4).to_csv(res / "landsat_series.csv", index=False)
    print(st.drop(columns=["note", "date"], errors="ignore").round(2).to_string(index=False))


def sr(cfg, data, res):
    start = cfg["leads"]["sr_start"]
    out = []
    for name, spec in cfg["areas"].items():
        both = {k: load_area(data / name, start, cfg["end"], series=k) for k in ("s2", "sr")}
        pts = both["s2"]["pts"]
        blocks = C.block_ids(pts.lon.values, pts.lat.values, cfg["block_deg"])
        res_k = {}
        for k, d in both.items():
            q = {}
            for e in A.select_events(None, spec.get("events"), d["months"]):
                r, eff = A.event_rows(name, d, e, [x["date"][:7] for x in spec.get("events", [])], blocks,
                                      cfg["damage_drop"], "ndvi")
                for x in r:
                    if "placebo" not in x["indicator"] or "pixels" in x["indicator"]:
                        q[x["indicator"]] = (x["value"], x["lo"], x["hi"], x["n"])
                q[f"{e['name']}: _eff"] = eff["post"]
            clim = pd.read_csv(data / name / "climate.csv")
            for x in A.climate_rows(name, d, clim, A.area_series(d))[:3]:
                q[x["indicator"]] = (x["value"], np.nan, np.nan, x["n"],
                                     float(x["note"].split("p = ")[1].split(";")[0]))
            q["NDVI, median over pixels and months"] = (float(np.nanmedian(d["ndvi"])), np.nan, np.nan, len(pts))
            q["clear months per pixel (%)"] = (float(100 * np.isfinite(d["ndvi"]).mean()), np.nan, np.nan, len(pts))
            res_k[k] = q
        for key in res_k["s2"]:
            a, b = res_k["s2"][key], res_k["sr"].get(key)
            if key.endswith("_eff"):
                ok = np.isfinite(a) & np.isfinite(b)
                if ok.sum() > 30:
                    out.append(dict(area=name, quantity=key.replace(": _eff", ": pixel-level correlation of the NDVI change, TOA vs SR"),
                                    toa=float(np.corrcoef(a[ok], b[ok])[0, 1]), n=int(ok.sum())))
                continue
            out.append(dict(area=name, quantity=key, toa=a[0], toa_lo=a[1], toa_hi=a[2],
                            sr=b[0], sr_lo=b[1], sr_hi=b[2], n=a[3],
                            toa_p=a[4] if len(a) > 4 else np.nan, sr_p=b[4] if len(b) > 4 else np.nan))
    t = pd.DataFrame(out)
    t.round(4).to_csv(res / "sr_vs_toa.csv", index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 80, "display.max_rows", 300)
    print(t.round(3).to_string(index=False))


def main():
    polite()
    cfg = load_config()
    data, res = HERE / cfg["data_dir"], HERE / cfg["results_dir"] / "leads"
    res.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    {"landsat": landsat, "sr": sr}[sys.argv[1]](cfg, data, res)


if __name__ == "__main__":
    main()
