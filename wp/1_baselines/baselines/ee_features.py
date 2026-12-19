"""
Earth Engine pulls for the baseline feature sets, keyed to the shared extraction.

Two keys, both taken from the shared data and never re-drawn:
  chips   <shared>/chips/<region>/index.csv gives each chip's CRS and upper-left corner (x0, y1) on
          AlphaEarth's native UTM 10 m grid. Every raster here is requested with computePixels on
          a grid derived from that corner, so pixel (i, j) of a baseline raster is pixel (i, j) of
          the AlphaEarth chip.
  points  <shared>/processed/<region>_labeled.parquet stores pixel-centre longitude/latitude
          (ee.Image.pixelLonLat sampled on the region's AlphaEarth projection at 10 m). Sampling
          any image at those coordinates with the same projection and scale returns the same pixel.

Rasters per chip (all float32 from Earth Engine, stored float16):
  s2    [13, 256, 256] at 10 m, centred on the chip (64 px margin each side, context for Clay and
        MOSAIKS): Sentinel-2 SR 2020 median B2,B3,B4,B5,B6,B7,B8,B8A,B11,B12 (reflectance),
        Sentinel-1 2020 mean VV, VH (dB), Copernicus GLO-30 elevation (m).
  ccdc  [54, 128, 128] at 10 m (nearest from 30 m): CCDC segment covering mid-year, 6 Landsat
        bands x 8 harmonic coefficients + 6 RMSE.
  hls   [18, 224, 224] at 30 m, centred on the chip: three HLS L30 frames (Jan-Apr, May-Aug,
        Sep-Dec), bands B2,B3,B4,B5,B6,B7 each, least-cloudy-first mosaics. Input to Prithvi.
"""
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

S2_BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
S1_BANDS = ["VV", "VH"]
S2_STACK = S2_BANDS + S1_BANDS + ["DEM"]
CCDC_SRC = ["BLUE", "GREEN", "RED", "NIR", "SWIR1", "SWIR2"]
CCDC_COEF = ["int", "slp", "cos1", "sin1", "cos2", "sin2", "cos3", "sin3"]
CCDC_BANDS = [f"{b}_{c}" for b in CCDC_SRC for c in CCDC_COEF] + [f"{b}_rmse" for b in CCDC_SRC]
HLS_SRC = ["B2", "B3", "B4", "B5", "B6", "B7"]     # blue, green, red, narrow NIR, SWIR1, SWIR2
HLS_PERIODS = [("01-01", "05-01"), ("05-01", "09-01"), ("09-01", "01-01")]
HLS_BANDS = [f"T{t}_{b}" for t in range(len(HLS_PERIODS)) for b in HLS_SRC]
CCDC_ASSET = "projects/CCDC/v4"
S2_MARGIN = 64       # px of context around the 128 px chip in the s2 raster
HLS_PX = 224
NODATA = -9999.0


# ------------------------------------------------------------------ pure helpers (testable)
def chip_grid(x0, y1, crs, px=128, margin=0, scale=10):
    """computePixels grid for a chip, grown by `margin` pixels on every side."""
    n = px + 2 * margin
    return {"dimensions": {"width": n, "height": n},
            "affineTransform": {"scaleX": scale, "shearX": 0, "translateX": x0 - margin * scale,
                                "shearY": 0, "scaleY": -scale, "translateY": y1 + margin * scale},
            "crsCode": crs}


def centred_grid(x0, y1, crs, px=128, out_px=HLS_PX, scale=30, chip_scale=10):
    """Grid of out_px pixels at `scale` m sharing the chip's centre (for the HLS patch)."""
    cx, cy = x0 + px * chip_scale / 2, y1 - px * chip_scale / 2
    half = out_px * scale / 2
    return {"dimensions": {"width": out_px, "height": out_px},
            "affineTransform": {"scaleX": scale, "shearX": 0, "translateX": cx - half,
                                "shearY": 0, "scaleY": -scale, "translateY": cy + half},
            "crsCode": crs}


def to_stack(structured, bands):
    """computePixels structured array -> float32 [len(bands), H, W]."""
    return np.stack([structured[b] for b in bands]).astype(np.float32)


# ------------------------------------------------------------------ Earth Engine images
def s2_composite(year, cs_min=0.6):
    """Annual median of Cloud Score+ masked Sentinel-2 surface reflectance, in reflectance units."""
    import ee
    cs = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
    col = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
           .filterDate(f"{year}-01-01", f"{year + 1}-01-01")
           .linkCollection(cs, ["cs_cdf"])
           .map(lambda im: im.updateMask(im.select("cs_cdf").gte(cs_min))))
    return col.select(S2_BANDS).median().divide(10000).toFloat()


def s1_composite(year):
    """Annual mean of Sentinel-1 IW backscatter (dB), all orbits."""
    import ee
    col = (ee.ImageCollection("COPERNICUS/S1_GRD")
           .filterDate(f"{year}-01-01", f"{year + 1}-01-01")
           .filter(ee.Filter.eq("instrumentMode", "IW"))
           .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
           .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH")))
    return col.select(S1_BANDS).mean().toFloat()


def dem_image():
    import ee
    return ee.ImageCollection("COPERNICUS/DEM/GLO30").select("DEM").mosaic().toFloat()


def s2_stack(year):
    """13 bands; masked pixels (no clear observation, no S1 pass, no DEM) become NODATA."""
    import ee
    return ee.Image.cat([s2_composite(year), s1_composite(year), dem_image()]).unmask(NODATA)


def ccdc_image(year):
    """Coefficients of the CCDC segment covering mid-year (nearest segment when the date falls in
    a gap between segments), as 54 scalar bands. The intercept is re-referenced to mid-year
    (c0 + c1 * t) so it is a reflectance rather than an extrapolation to year 0. NODATA where the
    asset has no segment."""
    import ee
    t = year + 0.5
    ccd = ee.ImageCollection(CCDC_ASSET).mosaic()
    t_start, t_end = ccd.select("tStart"), ccd.select("tEnd")
    n_seg = t_start.arrayLength(0)
    # distance of each segment from t (0 when it covers t), plus a far-away padding segment so
    # every pixel has at least one row to pick
    dist = t_start.subtract(t).max(t_end.multiply(-1).add(t)).max(0)
    dist = dist.arrayCat(ee.Image(ee.Array([1e6])), 0)
    pick = dist.eq(dist.arrayReduce(ee.Reducer.min(), [0]).arrayGet([0]))
    out = []
    for b in CCDC_SRC:
        coefs = ccd.select(f"{b}_coefs").arrayCat(ee.Image(ee.Array([[0.0] * 8])), 0)
        row = coefs.arrayMask(pick.toArray(1)).arraySlice(0, 0, 1).arrayProject([1])
        c = row.arrayFlatten([[f"{b}_{k}" for k in CCDC_COEF]])
        mid = c.select(f"{b}_int").add(c.select(f"{b}_slp").multiply(t)).rename(f"{b}_int")
        out.append(c.addBands(mid, overwrite=True))
    for b in CCDC_SRC:
        rmse = ccd.select(f"{b}_rmse").arrayCat(ee.Image(ee.Array([0.0])), 0)
        out.append(rmse.arrayMask(pick).arraySlice(0, 0, 1).arrayGet([0]).rename(f"{b}_rmse"))
    img = ee.Image.cat(out).select(CCDC_BANDS).toFloat()
    return img.updateMask(n_seg.gt(0)).unmask(NODATA)


def hls_frames(year, geom):
    """Three HLS L30 frames for Prithvi. Each frame is a mosaic of the period's scenes with the
    least cloudy scene on top and Fmask cloud, adjacent-cloud and shadow pixels removed; what is
    still empty is filled from the rest of the year the same way. Reflectance units."""
    import ee
    base = (ee.ImageCollection("NASA/HLS/HLSL30/v002").filterBounds(geom)
            .filterDate(f"{year}-01-01", f"{year + 1}-01-01"))

    def clean(im):
        f = im.select("Fmask")
        bad = f.bitwiseAnd(0b1110).neq(0)       # bit 1 cloud, 2 adjacent, 3 shadow
        return im.select(HLS_SRC).updateMask(bad.Not())

    def best_first(col):                         # mosaic: last image wins -> sort cloudy first
        return col.sort("CLOUD_COVERAGE", False).map(clean).mosaic()

    frames = []
    for i, (a, b) in enumerate(HLS_PERIODS):
        end = f"{year + 1}-{b}" if b == "01-01" else f"{year}-{b}"
        col = base.filterDate(f"{year}-{a}", end)
        # year-wide fill underneath, the period's scenes on top
        img = ee.ImageCollection(base.sort("CLOUD_COVERAGE", False).map(clean)
                                 .merge(col.sort("CLOUD_COVERAGE", False).map(clean))).mosaic()
        frames.append(img.select(HLS_SRC, [f"T{i}_{s}" for s in HLS_SRC]))
    return ee.Image.cat(frames).toFloat().unmask(NODATA)


def aef_image(year, bbox):
    """AlphaEarth mosaic with the region's native projection restored, exactly as
    mangrove_embed.extract.build_images does. Returns (projection, image)."""
    import ee
    region = ee.Geometry.Rectangle(bbox)
    col = (ee.ImageCollection("GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL")
           .filterDate(f"{year}-01-01", f"{year + 1}-01-01").filterBounds(region))
    proj = col.filterBounds(region.centroid(1)).first().select(0).projection()
    bands = [f"A{i:02d}" for i in range(64)]
    return proj, col.mosaic().select(bands).setDefaultProjection(proj)


# ------------------------------------------------------------------ fetching
def _retry(fn, tries=8):
    import ee
    for k in range(tries):
        try:
            return fn()
        except Exception as e:  # ee.EEException, HttpError, connection resets
            msg = str(e).lower()
            transient = any(s in msg for s in (
                "too many", "rate", "quota", "429", "503", "500", "unavailable", "internal error",
                "timed out", "deadline", "connection", "reset", "broken pipe", "eof"))
            if not transient or k == tries - 1:
                raise
            time.sleep(min(120, 3 * 2 ** k + np.random.rand() * 3))
    raise RuntimeError("unreachable")


def fetch_raster(img, grid, bands):
    import ee
    req = {"expression": img, "fileFormat": "NUMPY_NDARRAY", "grid": grid}
    return to_stack(_retry(lambda: ee.data.computePixels(req)), bands)


def _save(path, **arrays):
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def pull_chips(kind, shared_chips, out_dir, regions=None, year=2020, workers=3, project=None,
               limit=None):
    """Pull one raster kind ('s2', 'ccdc', 'hls') for every chip in the shared index. Resumable:
    finished chips are skipped. Returns the number of chips that failed."""
    import ee
    ee.Initialize(project=project)
    shared_chips, out_dir = Path(shared_chips), Path(out_dir)
    idx_files = sorted(shared_chips.glob("*/index.csv"))
    failed = 0
    for idx in idx_files:
        region = idx.parent.name
        if regions and region not in regions:
            continue
        index = pd.read_csv(idx)
        if limit:
            index = index.head(limit)
        out = out_dir / kind / region
        out.mkdir(parents=True, exist_ok=True)
        todo = [r for r in index.itertuples() if not (out / f"{r.chip}.npz").exists()]
        if not todo:
            continue
        img_cache = {}

        def job(r):
            if kind == "s2":
                if "s2" not in img_cache:
                    img_cache["s2"] = s2_stack(year)
                x = fetch_raster(img_cache["s2"], chip_grid(r.x0, r.y1, r.crs, margin=S2_MARGIN),
                                 S2_STACK)
            elif kind == "ccdc":
                if "ccdc" not in img_cache:
                    img_cache["ccdc"] = ccdc_image(year)
                x = fetch_raster(img_cache["ccdc"], chip_grid(r.x0, r.y1, r.crs), CCDC_BANDS)
            elif kind == "hls":
                grid = centred_grid(r.x0, r.y1, r.crs)
                geom = ee.Geometry.Point([r.lon, r.lat]).buffer(4000).bounds()
                x = fetch_raster(hls_frames(year, geom), grid, HLS_BANDS)
            else:
                raise ValueError(kind)
            x = np.clip(x, -30000, 30000)
            _save(out / f"{r.chip}.npz", x=x.astype(np.float16))

        t0 = time.time()
        with ThreadPoolExecutor(workers) as ex:
            futs = {ex.submit(job, r): r.chip for r in todo}
            for i, f in enumerate(as_completed(futs)):
                try:
                    f.result()
                except Exception as e:
                    failed += 1
                    log.error("%s %s/%s failed: %s", kind, region, futs[f], str(e)[:200])
                if (i + 1) % 50 == 0:
                    log.info("%s %s: %d/%d (%.1f s/chip)", kind, region, i + 1, len(todo),
                             (time.time() - t0) / (i + 1))
        log.info("%s %s: done, %d chips in %.0f s", kind, region, len(todo), time.time() - t0)
    return failed


POINT_BANDS = S2_STACK + CCDC_BANDS


def pull_points(shared_processed, out_dir, regions_bbox, year=2020, workers=3, project=None,
                batch=400, sets=("labeled",)):
    """Sample the s2 stack, CCDC and (as an alignment check) AlphaEarth at the shared labeled
    points. Writes <out_dir>/points/<region>_<set>.parquet with one row per shared row (same
    order, `pid` = row number), columns POINT_BANDS + chk_A00..chk_A63."""
    import ee
    ee.Initialize(project=project)
    out = Path(out_dir) / "points"
    out.mkdir(parents=True, exist_ok=True)
    failed = 0
    for region, bbox in regions_bbox.items():
        for s in sets:
            src = Path(shared_processed) / f"{region}_{s}.parquet"
            dst = out / f"{region}_{s}.parquet"
            if dst.exists() or not src.exists():
                continue
            pts = pd.read_parquet(src, columns=["longitude", "latitude"])
            proj, aef = aef_image(year, bbox)
            chk = [f"chk_A{i:02d}" for i in range(64)]
            img = ee.Image.cat([s2_stack(year), ccdc_image(year),
                                aef.rename(chk).unmask(NODATA)])
            cols = ["pid"] + POINT_BANDS + chk

            def job(lo):
                sub = pts.iloc[lo:lo + batch]
                fc = ee.FeatureCollection([
                    ee.Feature(ee.Geometry.Point([float(x), float(y)]), {"pid": int(i)})
                    for i, x, y in zip(sub.index, sub.longitude, sub.latitude)])
                sampled = img.sampleRegions(collection=fc, properties=["pid"], scale=10,
                                            projection=proj, tileScale=16, geometries=False)
                df = _retry(lambda: ee.data.computeFeatures(
                    {"expression": sampled.select(cols), "fileFormat": "PANDAS_DATAFRAME"}))
                return df.reindex(columns=cols)

            parts, ok = [], True
            with ThreadPoolExecutor(workers) as ex:
                futs = [ex.submit(job, lo) for lo in range(0, len(pts), batch)]
                for f in as_completed(futs):
                    try:
                        parts.append(f.result())
                    except Exception as e:
                        ok = False
                        failed += 1
                        log.error("points %s %s failed: %s", region, s, str(e)[:300])
            if not ok:
                continue
            df = pd.concat(parts).set_index("pid").reindex(range(len(pts)))
            df.reset_index().to_parquet(dst, index=False)
            log.info("points %s %s: %d rows, %d missing", region, s, len(df),
                     int(df[POINT_BANDS[0]].isna().sum()))
    return failed
