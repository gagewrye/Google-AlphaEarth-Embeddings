"""Earth Engine pulls for WP8, all cached on disk under data/<aoi>/ (gitignored).

Two kinds of area share one on-disk layout, so the analysis does not care which it reads:
  points  random pixels inside the Global Mangrove Watch 2020 extent of a bounding box
  grid    every 10 m cell of a small UTM window (used for the drone-labelled chunks)

Per area:  points.parquet           one row per pixel: lon, lat (+ gmw, wc, jrc_occ)
           s2_<year>.npz            v int16 [N, 12, 4] = NDVI, NDMI, MNDWI x 10000 (NODATA where
                                    no clear look) and the number of clear looks, per month
           emb_<year>.npz           x float16 [N, 64], AlphaEarth annual embedding
           climate.csv, storms.csv  monthly rain and temperature; IBTrACS tracks near the box
Sentinel-2 is the harmonized top-of-atmosphere collection masked with Cloud Score+ (cs_cdf >= 0.6),
the same choice as scripts/storm_check.py.
"""
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger("wp8")
S2 = "COPERNICUS/S2_HARMONIZED"
CSP = "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"
EMB = "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL"
GMW = "projects/sat-io/open-datasets/GMW/extent/GMW_V3"
INDICES = ("ndvi", "ndmi", "mndwi")
NODATA = -32768
EMB_BANDS = [f"A{i:02d}" for i in range(64)]
S2_BANDS = [f"m{m:02d}_{k}" for m in range(1, 13) for k in INDICES + ("n",)]


class TooBig(Exception):
    pass


def retry(fn, tries=7):
    import ee
    for k in range(tries):
        try:
            return fn()
        except Exception as e:                       # ee.EEException and transport errors
            msg = str(e).lower()
            if isinstance(e, ee.EEException) and any(s in msg for s in (
                    "timed out", "memory limit", "too many pixels", "computation too complex",
                    "payload size", "too large")):
                raise TooBig(str(e))
            transient = not isinstance(e, ee.EEException) or any(s in msg for s in (
                "too many", "rate", "quota", "429", "500", "503", "unavailable", "internal error",
                "deadline", "connection", "reset"))
            if not transient or k == tries - 1:
                raise
            time.sleep(min(120, 3 * 2 ** k + np.random.rand() * 3))


S2_SR = "COPERNICUS/S2_SR_HARMONIZED"


def _monthly(ee, col):
    """Collection of images with bands ndvi, ndmi, mndwi (masked where not clear) and n ->
    48-band int16 image of monthly medians x 10000 and clear-look counts."""
    empty = ee.Image.constant([0, 0, 0, 0]).rename(list(INDICES) + ["n"]).toFloat().updateMask(0)
    out = []
    for m in range(1, 13):
        c = ee.ImageCollection([empty]).merge(col.filter(ee.Filter.calendarRange(m, m, "month")))
        idx = c.select(list(INDICES)).median().multiply(10000).round().unmask(NODATA)
        n = c.select("n").count().unmask(0)
        out.append(idx.addBands(n).rename([f"m{m:02d}_{k}" for k in INDICES + ("n",)]))
    return ee.Image.cat(out).toInt16()


def landsat_year_image(ee, geom, year):
    """Same layout as s2_year_image from Landsat 8 and 9 Collection 2 Level 2 surface
    reflectance (30 m). Clear = QA_PIXEL has no fill, dilated cloud, cirrus, cloud or shadow."""
    col = (ee.ImageCollection("LANDSAT/LC08/C02/T1_L2").merge(ee.ImageCollection("LANDSAT/LC09/C02/T1_L2"))
           .filterBounds(geom).filterDate(f"{year}-01-01", f"{year + 1}-01-01"))

    def prep(img):
        ok = img.select("QA_PIXEL").bitwiseAnd(0b11111).eq(0)
        r = img.select(["SR_B3", "SR_B4", "SR_B5", "SR_B6"]).multiply(0.0000275).add(-0.2).max(0.001)
        idx = ee.Image.cat([r.normalizedDifference(["SR_B5", "SR_B4"]),
                            r.normalizedDifference(["SR_B5", "SR_B6"]),
                            r.normalizedDifference(["SR_B3", "SR_B6"])]).rename(list(INDICES))
        return (idx.updateMask(ok).addBands(ok.selfMask().rename("n")).toFloat()
                .copyProperties(img, ["system:time_start"]))

    return _monthly(ee, col.map(prep))


def s2_year_image(ee, geom, year, clear=0.6, collection=S2):
    """48-band int16 image: for each month, median NDVI/NDMI/MNDWI x 10000 over clear looks and
    the count of clear looks."""
    col = (ee.ImageCollection(collection).filterBounds(geom)
           .filterDate(f"{year}-01-01", f"{year + 1}-01-01")
           .linkCollection(ee.ImageCollection(CSP), ["cs_cdf"]))

    def prep(img):
        ok = img.select("cs_cdf").gte(clear)
        idx = ee.Image.cat([img.normalizedDifference(["B8", "B4"]),
                            img.normalizedDifference(["B8", "B11"]),
                            img.normalizedDifference(["B3", "B11"])]).rename(list(INDICES))
        return (idx.updateMask(ok).addBands(ok.selfMask().rename("n")).toFloat()
                .copyProperties(img, ["system:time_start"]))

    return _monthly(ee, col.map(prep))


def emb_year_image(ee, geom, year):
    img = (ee.ImageCollection(EMB).filterBounds(geom)
           .filterDate(f"{year}-01-01", f"{year + 1}-01-01").mosaic().select(EMB_BANDS))
    return img.toFloat().unmask(-9)


def _points_fc(ee, lon, lat, ids):
    return ee.FeatureCollection([ee.Feature(ee.Geometry.Point([float(a), float(b)]), {"i": int(i)})
                                 for a, b, i in zip(lon, lat, ids)])


def reduce_points(ee, img, lon, lat, bands, scale=10, batch=500, depth=0):
    """Value of every band at every point -> float32 [N, len(bands)]. Splits a batch that Earth
    Engine refuses as too big."""
    n = len(lon)
    out = np.full((n, len(bands)), np.nan, np.float32)
    for s in range(0, n, batch):
        sl = slice(s, min(n, s + batch))
        ids = np.arange(sl.start, sl.stop)
        fc = _points_fc(ee, lon[sl], lat[sl], ids)
        try:
            got = retry(lambda: img.reduceRegions(fc, ee.Reducer.first(), scale)
                        .select(["i"] + list(bands), None, False).getInfo())
        except TooBig:
            if len(ids) <= 20 or depth > 5:
                raise
            out[sl] = reduce_points(ee, img, lon[sl], lat[sl], bands, scale,
                                    max(20, len(ids) // 3), depth + 1)
            continue
        for f in got["features"]:
            p = f["properties"]
            out[p["i"]] = [p.get(b, np.nan) if p.get(b) is not None else np.nan for b in bands]
    return out


def compute_grid(ee, img, crs, x0, y1, w, h, bands, cell=10):
    """Every band on a UTM grid -> float32 [h*w, len(bands)], row-major from the north-west."""
    grid = {"dimensions": {"width": int(w), "height": int(h)},
            "affineTransform": {"scaleX": cell, "shearX": 0, "translateX": float(x0),
                                "shearY": 0, "scaleY": -cell, "translateY": float(y1)},
            "crsCode": crs}
    arr = retry(lambda: ee.data.computePixels(
        {"expression": img.select(list(bands)), "fileFormat": "NUMPY_NDARRAY", "grid": grid}))
    return np.stack([arr[b].astype(np.float32).ravel() for b in bands], 1)


def grid_points(crs, x0, y1, w, h, cell=10):
    """lon/lat of the cell centres of a UTM window, row-major."""
    from pyproj import Transformer
    xx, yy = np.meshgrid(x0 + (np.arange(w) + 0.5) * cell, y1 - (np.arange(h) + 0.5) * cell)
    lon, lat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(xx.ravel(), yy.ravel())
    return pd.DataFrame(dict(lon=lon, lat=lat, x=xx.ravel(), y=yy.ravel()))


def aux_image(ee, year=2020):
    """Global Mangrove Watch extent, ESA WorldCover 2021 class and JRC water occurrence (%)."""
    gmw = (ee.ImageCollection(GMW).filter(ee.Filter.eq("system:index", f"gmw_v3_{year}")).first()
           .select(0).unmask(0).gt(0).rename("gmw"))
    wc = ee.ImageCollection("ESA/WorldCover/v200").first().select(0).unmask(0).rename("wc")
    occ = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").unmask(0).rename("jrc_occ")
    return ee.Image.cat([gmw, wc, occ]).toInt16()


def tiles(bbox, deg=0.25):
    w, s, e, n = bbox
    xs = np.arange(w, e - 1e-9, deg)
    ys = np.arange(s, n - 1e-9, deg)
    return [(float(x), float(y), float(min(x + deg, e)), float(min(y + deg, n))) for x in xs for y in ys]


def sample_mangrove_points(ee, bbox, n, seed=0, year=2020, workers=3, scale=10):
    """About n random pixels inside the GMW extent of a [west, south, east, north] box, shared
    among 0.25 degree tiles in proportion to their mangrove area."""
    aux = aux_image(ee, year)
    tl = tiles(bbox)

    def count(t):
        r = aux.select("gmw").reduceRegion(ee.Reducer.sum(), ee.Geometry.Rectangle(list(t), None, False),
                                           scale=30, maxPixels=1e9)
        return retry(lambda: r.getInfo())["gmw"] or 0

    with ThreadPoolExecutor(workers) as ex:
        counts = np.array(list(ex.map(count, tl)), float)
    if counts.sum() == 0:
        raise SystemExit(f"no Global Mangrove Watch {year} mangrove inside {bbox}")
    alloc = np.ceil(n * counts / counts.sum()).astype(int)

    def draw(job):
        t, k, j = job
        if k == 0:
            return []
        fc = aux.stratifiedSample(numPoints=int(k), classBand="gmw", classValues=[0, 1],
                                  classPoints=[0, int(k)], scale=scale, seed=seed + j, geometries=True,
                                  region=ee.Geometry.Rectangle(list(t), None, False), tileScale=4)
        got = retry(lambda: fc.getInfo())["features"]
        return [dict(lon=f["geometry"]["coordinates"][0], lat=f["geometry"]["coordinates"][1],
                     **f["properties"]) for f in got]

    with ThreadPoolExecutor(workers) as ex:
        rows = sum(ex.map(draw, [(t, k, j) for j, (t, k) in enumerate(zip(tl, alloc))]), [])
    df = pd.DataFrame(rows)
    if len(df) > n:
        df = df.sample(n, random_state=seed)
    return df.sort_values(["lon", "lat"]).reset_index(drop=True), float(counts.sum() * 0.09)


def climate_monthly(ee, bbox, start="2017-01", end="2026-11"):
    """Monthly rainfall (CHIRPS, mm) and ERA5-Land mean and minimum 2 m air temperature (deg C),
    averaged over the box. Coarse (5 km and 9 km): regional context, not site conditions."""
    geom = ee.Geometry.Rectangle(list(bbox), None, False)
    y0, m0 = map(int, start.split("-"))
    y1, m1 = map(int, end.split("-"))
    n = (y1 - y0) * 12 + (m1 - m0) + 1
    first = ee.Date.fromYMD(y0, m0, 1)
    chirps = ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY")
    era = ee.ImageCollection("ECMWF/ERA5_LAND/MONTHLY_AGGR")

    def one(k):
        a = first.advance(ee.Number(k), "month")
        b = a.advance(1, "month")
        rain = chirps.filterDate(a, b).sum().rename("rain_mm")
        e = era.filterDate(a, b).select(["temperature_2m", "temperature_2m_min"]).mean() \
            .subtract(273.15).rename(["t_mean_c", "t_min_c"])
        img = ee.Image.cat([rain, e])
        return ee.Feature(None, img.reduceRegion(ee.Reducer.mean(), geom, 5000, maxPixels=1e9)) \
            .set("month", a.format("YYYY-MM"), "chirps_days", chirps.filterDate(a, b).size())

    fc = ee.FeatureCollection(ee.List.sequence(0, n - 1).map(one))
    rows = [f["properties"] for f in retry(lambda: fc.getInfo())["features"]]
    df = pd.DataFrame(rows).sort_values("month").reset_index(drop=True)
    df.loc[df.chirps_days < 27, "rain_mm"] = np.nan         # incomplete month
    return df[["month", "rain_mm", "t_mean_c", "t_min_c"]]


def storms_near(ee, bbox, km=150, since=2017):  # noqa: D401
    """Tropical cyclones whose IBTrACS track passed within km of the box: closest-approach time
    wind_kt (strongest wind, knots, USA agency, on the track points within 50 km of the closest
    one) and max_wind_kt (strongest anywhere inside km). The Earth Engine copy
    of IBTrACS ends in May 2024; later storms must be given by hand in the config."""
    geom = ee.Geometry.Rectangle(list(bbox), None, False)
    fc = (ee.FeatureCollection("NOAA/IBTrACS/v4").filterBounds(geom.buffer(km * 1000))
          .filter(ee.Filter.gte("SEASON", since))
          .map(lambda f: f.set("dist_km", f.geometry().distance(geom, 100).divide(1000)))
          .select(["SID", "NAME", "ISO_TIME", "USA_WIND", "dist_km"], None, False))
    rows = [f["properties"] for f in retry(lambda: fc.getInfo())["features"]]
    if not rows:
        return pd.DataFrame(columns=["name", "date", "wind_kt", "max_wind_kt", "min_dist_km"])
    df = pd.DataFrame(rows)
    df["USA_WIND"] = pd.to_numeric(df["USA_WIND"], errors="coerce")
    out = []
    for (_, name), g in df.groupby(["SID", "NAME"]):
        c = g.loc[g.dist_km.idxmin()]
        near = g[g.dist_km <= c.dist_km + 50]            # track points around closest approach
        out.append(dict(name=str(name).title(), date=str(c.ISO_TIME)[:10],
                        wind_kt=float(near.USA_WIND.max()), max_wind_kt=float(g.USA_WIND.max()),
                        min_dist_km=round(float(c.dist_km), 1)))
    return pd.DataFrame(out).sort_values("date").reset_index(drop=True)


def pull_area(ee, out, pts, years_s2, years_emb, grid=None, workers=3, series="s2"):
    """Fetch and cache the Sentinel-2 monthly indices and the embeddings for one area.
    `grid` = (crs, x0, y1, w, h) switches from point sampling to a dense window."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    lon, lat = pts.lon.values, pts.lat.values
    geom = ee.Geometry.Rectangle([float(lon.min()) - .01, float(lat.min()) - .01,
                                  float(lon.max()) + .01, float(lat.max()) + .01], None, False)

    def job(kind, year):
        path = out / f"{kind}_{year}.npz"
        if path.exists():
            return
        img = {"s2": lambda: s2_year_image(ee, geom, year),
               "sr": lambda: s2_year_image(ee, geom, year, collection=S2_SR),
               "ls": lambda: landsat_year_image(ee, geom, year),
               "emb": lambda: emb_year_image(ee, geom, year)}[kind]()
        bands = EMB_BANDS if kind == "emb" else S2_BANDS
        if grid is None:
            v = reduce_points(ee, img, lon, lat, bands, scale=30 if kind == "ls" else 10,
                              batch=1000 if kind == "emb" else 500)
        else:
            v = compute_grid(ee, img, *grid, bands)
        tmp = out / f"{kind}_{year}.tmp.npz"
        if kind != "emb":
            v = np.where(np.isfinite(v), v, NODATA).reshape(len(lon), 12, 4)
            np.savez_compressed(tmp, v=v.astype(np.int16))
        else:
            np.savez_compressed(tmp, x=np.where(v < -8, np.nan, v).astype(np.float16))
        tmp.replace(path)
        log.info("%s %s %s", out.name, kind, year)

    jobs = [(series, y) for y in years_s2] + [("emb", y) for y in years_emb]
    failed = []
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(job, *j): j for j in jobs}
        for f, j in futs.items():
            try:
                f.result()
            except Exception as e:                    # keep going; report at the end
                failed.append((j, str(e)[:200]))
                log.error("%s %s failed: %s", out.name, j, str(e)[:200])
    return failed


def load_area(path, start="2017-01", end="2026-11", series="s2"):
    """Read an area's cache -> dict(pts, months, ndvi/ndmi/mndwi [N, T] float32 with NaN,
    n [N, T], emb [N, Y, 64], emb_years)."""
    from .core import month_list
    path = Path(path)
    pts = pd.read_parquet(path / "points.parquet")
    months = month_list(start, end)
    years = sorted({int(m[:4]) for m in months})
    stack = []
    for y in years:
        f = path / f"{series}_{y}.npz"
        stack.append(np.load(f)["v"] if f.exists() else np.full((len(pts), 12, 4), NODATA, np.int16))
    v = np.concatenate(stack, 1)
    all_m = [f"{y}-{m:02d}" for y in years for m in range(1, 13)]
    keep = [all_m.index(m) for m in months]
    v = v[:, keep]
    out = dict(pts=pts, months=months, n=v[..., 3].clip(0))
    for k, name in enumerate(INDICES):
        a = v[..., k].astype(np.float32) / 10000
        a[(v[..., k] == NODATA) | (v[..., 3] <= 0)] = np.nan
        out[name] = a
    ey = sorted(int(f.stem[4:]) for f in path.glob("emb_*.npz") if ".tmp" not in f.name)
    out["emb_years"] = ey
    if ey:
        out["emb"] = np.stack([np.load(path / f"emb_{y}.npz")["x"].astype(np.float32) for y in ey], 1)
    return out
