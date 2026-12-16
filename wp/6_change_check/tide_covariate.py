"""Tide-stage covariate for annual embeddings: modelled tide height at every satellite
acquisition, summarized per 0.1 degree block and year.

An annual AlphaEarth embedding has no acquisition date: it summarizes every Sentinel-2, Landsat
and Sentinel-1 look of the calendar year. What can differ between two years is the *mix* of tide
stages those looks caught. So the covariate is a per-year summary of tide height over the year's
acquisitions, and it enters a forecast as extra per-pixel inputs next to the embeddings (the
same values for all pixels of a block).

Steps (each a subcommand; `acquisitions` needs Earth Engine, `heights` needs pyTMD from this
package's .venv, the rest need neither):
  acquisitions  acquisition times 2017-2025 at each block centre: Sentinel-2 (with granule cloud
                percentage), Landsat 8/9 (with scene cloud cover), Sentinel-1 IW.
  heights       ocean tide height (m, relative to mean sea level) at each block centre and
                acquisition time from the GOT5.5 global tide model (NASA GSFC; Ray 2013 and
                updates), 1/8 degree, via pyTMD. Block centres on land or in lagoons take the
                nearest model ocean cell (pyTMD extrapolation, cutoff 200 km). Also each
                block's tidal standard deviation from 60 hourly days (Jan-Feb 2020), used to put micro-
                and macro-tidal coasts on one scale.
  features      per block and year, for optical (Sentinel-2 + Landsat) and radar (Sentinel-1):
                mean, 10th and 90th percentile of tide height / block tidal std; once over all
                acquisitions (`all`: known in advance, tides and orbits are predictable) and
                once weighted by each optical scene's clear share (`clear`: what the year
                actually saw; for a future year this needs the weather). -> results/tide/
  validate      compares the model with the imagery: for every sample window (render_chips.py
                scene table) the rank correlation between modelled tide height and the water
                extent seen by Sentinel-2 on the same dates. -> results/tide/validation.csv

usage: python tide_covariate.py acquisitions | heights | features | validate
"""
import argparse
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from wp6lib import tide_stats

HERE = Path(__file__).resolve().parent
log = logging.getLogger("tide")
BLOCK_DEG = 0.1
MODEL = "GOT5.5"
YEARS = list(range(2017, 2026))
STATS = ("mean", "p10", "p90")


def block_table(temporal_dir):
    """Unique 0.1 degree blocks of the temporal chips -> DataFrame(block, region, lon, lat)."""
    rows = []
    for idx in sorted(Path(temporal_dir).glob("*/index.csv")):
        d = pd.read_csv(idx)
        bx, by = np.floor(d.lon / BLOCK_DEG).astype(int), np.floor(d.lat / BLOCK_DEG).astype(int)
        rows.append(pd.DataFrame(dict(block=d.region + "_" + bx.astype(str) + "_" + by.astype(str),
                                      region=d.region, lon=(bx + 0.5) * BLOCK_DEG, lat=(by + 0.5) * BLOCK_DEG)))
    return pd.concat(rows).drop_duplicates("block").reset_index(drop=True)


def year_features(acq, sigma):
    """acq: DataFrame(block, sensor in {s2, landsat, s1}, t [ms], cloud [0-100 or nan], height [m]);
    sigma: Series block -> tidal std (m). -> DataFrame(block, year, {all,clear}_{opt,sar}_{mean,p10,p90},
    all_opt_n, clear_opt_n, sar_n, sigma). Heights are divided by the block's tidal std."""
    acq = acq.copy()
    acq["year"] = pd.to_datetime(acq.t, unit="ms", utc=True).dt.year
    acq["z"] = acq.height / acq.block.map(sigma)
    acq["group"] = np.where(acq.sensor == "s1", "sar", "opt")
    acq["clear_w"] = np.where(acq.group == "opt", 1 - acq.cloud.fillna(50) / 100, 1.0)
    rows = []
    for (block, year), g in acq.groupby(["block", "year"]):
        row = dict(block=block, year=int(year), sigma=float(sigma[block]))
        for grp in ("opt", "sar"):
            h = g[g.group == grp]
            for kind in ("all", "clear"):
                st = tide_stats(h.z, h.clear_w if kind == "clear" else None)
                for k in STATS:
                    row[f"{kind}_{grp}_{k}"] = st[k]
                row[f"{kind}_{grp}_n"] = st["n"]
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ Earth Engine
def cmd_acquisitions(a):
    import ee
    ee.Initialize(project=a.project)
    blocks = block_table(a.temporal)
    out = Path(a.data) / "acquisitions"
    out.mkdir(parents=True, exist_ok=True)

    def job(r):
        f = out / f"{r.block}.parquet"
        if f.exists():
            return
        pt = ee.Geometry.Point([r.lon, r.lat])
        rng = ("2017-01-01", "2026-01-01")
        s2 = ee.ImageCollection("COPERNICUS/S2_HARMONIZED").filterBounds(pt).filterDate(*rng)
        ls = (ee.ImageCollection("LANDSAT/LC08/C02/T1_L2").merge(ee.ImageCollection("LANDSAT/LC09/C02/T1_L2"))
              .filterBounds(pt).filterDate(*rng))
        s1 = (ee.ImageCollection("COPERNICUS/S1_GRD").filterBounds(pt).filterDate(*rng)
              .filter(ee.Filter.eq("instrumentMode", "IW")))
        d = None
        for k in range(6):
            try:
                d = ee.Dictionary(dict(
                    s2=s2.reduceColumns(ee.Reducer.toList(2), ["system:time_start", "CLOUDY_PIXEL_PERCENTAGE"]).get("list"),
                    landsat=ls.reduceColumns(ee.Reducer.toList(2), ["system:time_start", "CLOUD_COVER"]).get("list"),
                    s1=s1.aggregate_array("system:time_start"))).getInfo()
                break
            except ee.EEException:
                import time
                time.sleep(min(60, 2 ** k))
        if d is None:
            raise RuntimeError(f"{r.block}: Earth Engine kept failing")
        parts = [pd.DataFrame(d["s2"], columns=["t", "cloud"]).assign(sensor="s2"),
                 pd.DataFrame(d["landsat"], columns=["t", "cloud"]).assign(sensor="landsat"),
                 pd.DataFrame(dict(t=d["s1"], cloud=np.nan)).assign(sensor="s1")]
        t = pd.concat(parts, ignore_index=True)
        t["t"] = t.t.astype("int64")
        # granules of one overpass (overlapping tiles): keep one per sensor and minute
        t = (t.assign(minute=t.t // 60000).sort_values("cloud").drop_duplicates(["sensor", "minute"])
             .drop(columns="minute").sort_values(["sensor", "t"]))
        t.insert(0, "block", r.block)
        t.to_parquet(f, index=False)

    failed = []
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(job, r): r.block for r in blocks.itertuples()}
        for i, f in enumerate(as_completed(futs)):
            try:
                f.result()
            except Exception as e:
                failed.append((futs[f], str(e)[:200]))
            if (i + 1) % 50 == 0:
                log.info("%d / %d blocks", i + 1, len(futs))
    for b, e in failed:
        log.error("%s: %s", b, e)
    if failed:
        raise SystemExit(f"{len(failed)} block(s) failed; rerun to retry.")
    blocks.to_csv(Path(a.data) / "blocks.csv", index=False)
    log.info("%d blocks -> %s", len(blocks), out)


# ------------------------------------------------------------------ tide model (pyTMD)
def model_heights(lon, lat, t_ms, model_dir):
    """Tide height (m) at points (lon, lat) and UTC times t_ms (one time per point)."""
    import pyTMD.compute
    lon, lat, t_ms = (np.atleast_1d(np.asarray(v, float)) for v in (lon, lat, t_ms))
    h = pyTMD.compute.tide_elevations(lon, lat, t_ms / 1000.0, directory=model_dir, model=MODEL, crs=4326,
                                      epoch=(1970, 1, 1, 0, 0, 0), type="drift", standard="UTC",
                                      method="linear", extrapolate=True, cutoff=200.0)
    return np.asarray(getattr(h, "values", h), float).reshape(len(lon))


def cmd_heights(a):
    data = Path(a.data)
    blocks = pd.read_csv(data / "blocks.csv")
    acq = pd.concat([pd.read_parquet(f) for f in sorted((data / "acquisitions").glob("*.parquet"))], ignore_index=True)
    acq = acq.merge(blocks[["block", "lon", "lat"]], on="block")
    acq["height"] = model_heights(acq.lon, acq.lat, acq.t, a.model_dir)
    acq.drop(columns=["lon", "lat"]).to_parquet(data / "acquisition_tides.parquet", index=False)
    hours = pd.date_range("2020-01-01", "2020-03-01", freq="1h", tz="UTC")[:-1]     # two spring-neap cycles
    t = np.asarray((hours - pd.Timestamp("1970-01-01", tz="UTC")) / pd.Timedelta("1ms"), float)
    n = len(t)
    h = model_heights(np.repeat(blocks.lon.values, n), np.repeat(blocks.lat.values, n), np.tile(t, len(blocks)),
                      a.model_dir).reshape(len(blocks), n)
    rows = [dict(block=b, sigma=float(np.nanstd(v)), range_p01_p99=float(np.nanpercentile(v, 99) - np.nanpercentile(v, 1)),
                 nan_share=float(np.isnan(v).mean())) for b, v in zip(blocks.block, h)]
    blocks.merge(pd.DataFrame(rows), on="block").to_csv(data / "block_tides.csv", index=False)
    log.info("%d acquisitions, %.2f%% without a tide height; %d blocks", len(acq), 100 * acq.height.isna().mean(), len(blocks))
    if a.scenes and Path(a.scenes).exists():       # sample windows, for `validate`
        sc = pd.read_csv(a.scenes).merge(pd.read_csv(a.sheet)[["id", "lon", "lat"]], on="id")
        sc["height"] = model_heights(sc.lon, sc.lat, sc.t, a.model_dir)
        sc.drop(columns=["lon", "lat"]).to_csv(data / "scene_tides.csv.gz", index=False)
        log.info("%d sample scenes with tide heights", len(sc))


def cmd_features(a):
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    acq = pd.read_parquet(data / "acquisition_tides.parquet")
    bt = pd.read_csv(data / "block_tides.csv")
    f = year_features(acq, bt.set_index("block").sigma)
    f = f.merge(bt[["block", "region", "lon", "lat", "range_p01_p99"]], on="block")
    f.round(4).to_csv(out / "tide_features.csv", index=False)
    # how much does the tide mix move from one year to the next?
    f = f.sort_values(["block", "year"])
    rows = []
    for c in ("all_opt_mean", "clear_opt_mean", "all_sar_mean", "clear_opt_p10", "clear_opt_p90"):
        d = f.groupby("block")[c].diff().abs()
        rows.append(dict(feature=c, mean_level=float(f[c].mean()), sd_across_block_years=float(f[c].std()),
                         median_abs_year_step=float(d.median()), p90_abs_year_step=float(d.quantile(0.9))))
    pd.DataFrame(rows).round(4).to_csv(out / "tide_year_to_year.csv", index=False)
    reg = f.groupby("region").agg(blocks=("block", "nunique"), tidal_std_m=("sigma", "median"),
                                  range_m=("range_p01_p99", "median"), opt_looks_per_year=("all_opt_n", "median"),
                                  sar_looks_per_year=("all_sar_n", "median"),
                                  clear_opt_mean_z=("clear_opt_mean", "mean")).round(3)
    reg.to_csv(out / "tide_by_region.csv")
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(reg.to_string())


def cmd_validate(a):
    from scipy.stats import spearmanr
    sc = pd.read_csv(Path(a.data) / "scene_tides.csv.gz")
    sc = sc[(sc.clear >= 0.85) & (sc.cs >= 0.8)].sort_values("clear", ascending=False).drop_duplicates(["id", "date"])
    sc["water_frac"] = sc.water / sc.clear
    key = pd.read_csv(a.sheet)[["id", "lon", "lat"]]
    rows = []
    for pid, g in sc.groupby("id"):
        spread = g.water_frac.quantile(0.9) - g.water_frac.quantile(0.1)
        rho = spearmanr(g.height, g.water_frac).statistic if len(g) >= 8 and g.water_frac.std() > 0 else np.nan
        rows.append(dict(id=pid, dates=len(g), water_spread=spread, rho=rho,
                         tide_sd_at_looks=float(g.height.std()), tide_mean_at_looks=float(g.height.mean())))
    v = pd.DataFrame(rows).merge(key, on="id")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    v.round(4).to_csv(out / "validation.csv", index=False)
    summ = []
    for name, sel in (("all windows", v.rho.notna()), ("water extent varies (p90-p10 >= 0.10)", v.water_spread >= 0.10),
                      ("water extent varies (>= 0.25)", v.water_spread >= 0.25)):
        g = v[sel & v.rho.notna()]
        summ.append(dict(windows=name, n=len(g), median_rho=g.rho.median(), share_rho_gt_0_3=(g.rho > 0.3).mean(),
                         share_rho_gt_0_6=(g.rho > 0.6).mean()))
    s = pd.DataFrame(summ).round(3)
    s.to_csv(out / "validation_summary.csv", index=False)
    print(s.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["acquisitions", "heights", "features", "validate"])
    ap.add_argument("--temporal", default=str(HERE / "data/temporal"))
    ap.add_argument("--data", default=str(HERE / "data/tide"))
    ap.add_argument("--model-dir", default=str(HERE / "data/tide_models"))
    ap.add_argument("--out", default=str(HERE / "results/tide"))
    ap.add_argument("--scenes", default=str(HERE / "results/sample/scenes.csv.gz"))
    ap.add_argument("--sheet", default=str(HERE / "results/sample/sheet.csv"))
    ap.add_argument("--project", default="intricate-web-334523")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    dict(acquisitions=cmd_acquisitions, heights=cmd_heights, features=cmd_features, validate=cmd_validate)[a.cmd](a)


if __name__ == "__main__":
    main()
