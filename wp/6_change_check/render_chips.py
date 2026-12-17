"""Step 2 of the blind check: before / after Sentinel-2 image chips for every id on the sheet.

Reads only sheet.csv (id, coordinates, years): this script never opens the key, so nothing about
the predictions can reach the images. For each id and each of the two years it pulls, on the
pixel's own 10 m grid (the AlphaEarth grid), a 1.08 km window of Sentinel-2 surface reflectance
(COPERNICUS/S2_SR_HARMONIZED), cloud-masked with Cloud Score+ (cs_cdf >= 0.6):
  median      per-band median of all clear looks in the calendar year (the period one annual
              embedding summarizes)
  low water   the single clear date (>= 85% of the window clear, mean cs_cdf >= 0.8) with the
              smallest water extent
  high water  the single clear date with the largest water extent
Water extent = share of clear window pixels with MNDWI > 0 that day. The two dates bracket the
tide (and flood) stages Sentinel-2 saw that year, so a labeller can tell a tide-stage difference
from a lasting one. The per-date table (date, clear share, water share) is kept for the tide
model check (tide_covariate.py --validate).

One PNG per id, 6 columns x 4 rows:
  columns  true colour (median) | false colour SWIR1/NIR/red (median) | NDVI (median) |
           MNDWI (median) | false colour, low-water date | false colour, high-water date
  rows     before year 1.08 km | before year 270 m zoom | after year 1.08 km | after year zoom
The magenta square marks the 10 m pixel (zoom rows) and the zoom extent (wide rows). Stretches
are fixed, identical for both years and all ids.

usage: python render_chips.py [--sheet results/sample/sheet.csv] [--out data/label_chips]
"""
import argparse
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
log = logging.getLogger("render_chips")
S2, CSP = "COPERNICUS/S2_SR_HARMONIZED", "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"
SPAN = 1                           # years per period (--span; 2 = year and the next one)
BANDS = ["B2", "B3", "B4", "B8", "B11"]
WIDE, ZOOM, CLEAR = 108, 27, 0.6
C = WIDE // 2                      # target pixel index in the wide window
PANEL = 216                        # screen px per panel (wide x2, zoom x8)
COLS = ["true colour (median)", "false colour (median)", "NDVI (median)", "MNDWI (median)",
        "false colour, LOW-water date", "false colour, HIGH-water date"]


# ------------------------------------------------------------------ pure helpers (testable)
def window_origin(x, y, n=WIDE, res=10.0):
    """Upper-left corner of an n-px window whose pixel [n // 2, n // 2] is the pixel centred on (x, y)."""
    return x - res / 2 - (n // 2) * res, y + res / 2 + (n // 2) * res


def pick_dates(scenes, min_clear=0.85, min_cs=0.8, fallback=0.6):
    """scenes: DataFrame(date, clear, water[, cs]) with one row per Sentinel-2 image (clear =
    share of the window with cs_cdf >= 0.6, water = share that is clear water, cs = mean cs_cdf,
    which drops hazy and sun-glint scenes). One row per date is kept (the clearest); among dates
    with clear >= min_clear and cs >= min_cs (else clear >= fallback) return (low-water row,
    high-water row) by water / clear. None when no date qualifies."""
    if not len(scenes):
        return None, None
    s = scenes.sort_values("clear", ascending=False).drop_duplicates("date").copy()
    s["water_frac"] = s.water / s.clear.clip(lower=1e-6)
    cs = s.cs if "cs" in s else pd.Series(1.0, index=s.index)
    for thr in (min_clear, fallback):
        ok = s[(s.clear >= thr) & ((cs >= min_cs) | (thr == fallback))]
        if len(ok) >= 2 or (thr == fallback and len(ok)):
            ok = ok.sort_values(["water_frac", "date"])
            return ok.iloc[0], ok.iloc[-1]
    return None, None


def stretch(a, hi, gamma=1.6):
    return np.clip(np.asarray(a, np.float32) / hi, 0, 1) ** (1 / gamma)


def views(img):
    """img float [5, H, W] reflectance (B2 B3 B4 B8 B11; nan = no clear look) -> dict of uint8
    RGB arrays [H, W, 3]: tc, fc, ndvi, mndwi. No-data pixels are mid-grey."""
    from matplotlib import colormaps
    b2, b3, b4, b8, b11 = img
    bad = ~np.isfinite(img).all(0)
    tc = np.stack([stretch(b4, 0.22), stretch(b3, 0.22), stretch(b2, 0.22)], -1)
    fc = np.stack([stretch(b11, 0.35), stretch(b8, 0.45), stretch(b4, 0.22)], -1)
    with np.errstate(invalid="ignore", divide="ignore"):
        ndvi = (b8 - b4) / (b8 + b4)
        mndwi = (b3 - b11) / (b3 + b11)
    out = dict(tc=tc, fc=fc, ndvi=colormaps["RdYlGn"](np.clip((ndvi + 0.2) / 1.1, 0, 1))[..., :3],
               mndwi=colormaps["BrBG"](np.clip((mndwi + 0.6) / 1.2, 0, 1))[..., :3])
    for k, v in out.items():
        v = np.nan_to_num(np.asarray(v, np.float32))
        v[bad] = 0.5
        out[k] = (v * 255).astype(np.uint8)
    return out


def panel(rgb, zoom):
    """[WIDE, WIDE, 3] -> PANEL x PANEL RGB with the magenta marker (nearest-neighbour scaling)."""
    from PIL import Image, ImageDraw
    if zoom:
        h = ZOOM // 2
        rgb = rgb[C - h:C + h + 1, C - h:C + h + 1]
    k = PANEL // rgb.shape[0]
    im = Image.fromarray(rgb).resize((PANEL, PANEL), Image.NEAREST)
    d = ImageDraw.Draw(im)
    if zoom:   # outline just outside the target pixel
        a = (ZOOM // 2) * k
        d.rectangle([a - 1, a - 1, a + k, a + k], outline=(255, 0, 255), width=1)
    else:      # extent of the zoom panel
        a, b = (C - ZOOM // 2) * k, (C + ZOOM // 2 + 1) * k
        d.rectangle([a, a, b, b], outline=(255, 0, 255), width=1)
    return im


def _font(size):
    from PIL import ImageFont
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def compose(pid, lon, lat, years, data, info):
    """data[year] = dict(median, low, high: float [5, WIDE, WIDE] or None); info[year] = dict of
    header text parts -> PIL image."""
    from PIL import Image, ImageDraw
    gap, head, top, foot = 4, 20, 40, 36
    W = 6 * PANEL + 5 * gap + 2 * gap
    H = top + 2 * (head + 2 * PANEL + gap) + foot
    im = Image.new("RGB", (W, H), (20, 20, 20))
    d = ImageDraw.Draw(im)
    f, fb = _font(13), _font(15)
    d.text((gap, 2), f"{pid}   lat {lat:.5f}  lon {lon:.5f}   magenta square = the 10 m pixel to label "
                     f"(zoom rows) / zoom extent (wide rows)", fill=(255, 255, 255), font=fb)
    for c, name in enumerate(COLS):
        d.text((gap + c * (PANEL + gap), 22), name, fill=(200, 200, 200), font=f)
    grey = np.full((WIDE, WIDE, 3), 60, np.uint8)
    y = top
    for which, yr in zip(("BEFORE", "AFTER"), years):
        d.text((gap, y + 2), f"{which} {yr if SPAN == 1 else f'{yr}-{yr + SPAN - 1}'}: {info[yr]}", fill=(255, 255, 0), font=f)
        y += head
        v = {k: (views(a) if a is not None else None) for k, a in data[yr].items()}
        imgs = [v["median"][k] if v["median"] else grey for k in ("tc", "fc", "ndvi", "mndwi")]
        imgs += [v[k]["fc"] if v[k] else grey for k in ("low", "high")]
        for zoom in (False, True):
            for c, rgb in enumerate(imgs):
                im.paste(panel(rgb, zoom), (gap + c * (PANEL + gap), y))
            d.rectangle([gap, y, gap + 78, y + 17], fill=(20, 20, 20))
            d.text((gap + 3, y + 2), "270 m zoom" if zoom else "1.08 km", fill=(255, 255, 255), font=f)
            y += PANEL + (gap if zoom else 0)
    d.text((gap, H - foot + 2), "false colour = SWIR1 / NIR / red: vegetation green, open water black or dark blue, "
                                "wet mud and shallow water blue to purple, dry bare ground and sand pink to white, "
                                "built-up grey-purple.", fill=(200, 200, 200), font=f)
    d.text((gap, H - foot + 18), "NDVI: red-brown = no vegetation, yellow = sparse, dark green = dense canopy.   "
                                 "MNDWI: blue-green = water or wet, brown = dry land or vegetation.   "
                                 "grey = no clear look.", fill=(200, 200, 200), font=f)
    return im


# ------------------------------------------------------------------ Earth Engine
def _retry(fn, tries=6):
    import time

    import ee
    for k in range(tries):
        try:
            return fn()
        except (ee.EEException, ConnectionError, OSError) as e:
            if k == tries - 1:
                raise
            time.sleep(min(60, 2 ** k + np.random.rand()))


def year_scenes(geom, crs, year):
    """Per Sentinel-2 image over the window in `year`: date, clear share, clear-water share."""
    import ee
    col = (ee.ImageCollection(S2).filterBounds(geom).filterDate(f"{year}-01-01", f"{year + SPAN}-01-01")
           .linkCollection(ee.ImageCollection(CSP), ["cs_cdf"]))

    def stat(img):
        clear = img.select("cs_cdf").gte(CLEAR).unmask(0)
        water = img.normalizedDifference(["B3", "B11"]).gt(0).unmask(0).And(clear)
        r = ee.Image.cat([clear.rename("clear"), water.rename("water"),
                          img.select("cs_cdf").unmask(0).rename("cs")]).reduceRegion(
            ee.Reducer.mean(), geom, crs=crs, scale=20)
        return ee.Feature(None, r).set("t", img.get("system:time_start"), "sid", img.get("system:index"))

    fc = ee.FeatureCollection(col.map(stat))
    keys = ["t", "sid", "clear", "water", "cs"]          # toList drops images with a missing value
    rows = _retry(lambda: fc.reduceColumns(ee.Reducer.toList(len(keys)), keys).get("list").getInfo())
    s = pd.DataFrame(rows, columns=keys)
    if len(s):
        s["date"] = [datetime.fromtimestamp(t / 1000, timezone.utc).strftime("%Y-%m-%d") for t in s.t]
    return s


def fetch_year(crs, x0, y1, year, scenes):
    """-> (dict(median, low, high) of float [5, WIDE, WIDE] reflectance with nan, header text)."""
    import ee
    geom = ee.Geometry.Rectangle([x0, y1 - WIDE * 10, x0 + WIDE * 10, y1], crs, False)
    lo, hi = pick_dates(scenes)

    def masked(img):
        return img.select(BANDS).updateMask(img.select("cs_cdf").gte(CLEAR))

    col = (ee.ImageCollection(S2).filterBounds(geom).filterDate(f"{year}-01-01", f"{year + SPAN}-01-01")
           .linkCollection(ee.ImageCollection(CSP), ["cs_cdf"]))
    parts = {"median": col.map(masked).median()}
    for k, row in (("low", lo), ("high", hi)):
        if row is not None:
            parts[k] = masked(ee.Image(col.filter(ee.Filter.eq("system:index", row.sid)).first()))
    img = ee.Image.cat([parts[k].unmask(-1).toFloat().rename([f"{k}_{b}" for b in BANDS]) for k in parts])
    req = {"expression": img, "fileFormat": "NUMPY_NDARRAY",
           "grid": {"dimensions": {"width": WIDE, "height": WIDE},
                    "affineTransform": {"scaleX": 10, "shearX": 0, "translateX": x0,
                                        "shearY": 0, "scaleY": -10, "translateY": y1},
                    "crsCode": crs}}
    arr = _retry(lambda: ee.data.computePixels(req))
    out = {}
    for k in ("median", "low", "high"):
        if k not in parts:
            out[k] = None
            continue
        a = np.stack([arr[f"{k}_{b}"] for b in BANDS]).astype(np.float32)
        a[:, (a < 0).any(0)] = np.nan
        out[k] = a / 1e4
    n = int((scenes.clear >= 0.5).sum()) if len(scenes) else 0
    txt = f"{len(scenes)} Sentinel-2 images, {n} at least half clear"
    if lo is not None:
        txt += (f"  |  low-water date {lo.date} (water {100 * lo.water_frac:.0f}% of window)"
                f"  |  high-water date {hi.date} (water {100 * hi.water_frac:.0f}%)")
    else:
        txt += "  |  no single clear date"
    return out, txt, (lo, hi)


def render_one(r, out, cache):
    import ee
    png = out / f"{r.id}.png"
    if png.exists():
        return None
    x0, y1 = window_origin(r.x, r.y)
    geom = ee.Geometry.Rectangle([x0, y1 - WIDE * 10, x0 + WIDE * 10, y1], r.crs, False)
    years = (int(r.year_before), int(r.year_after))
    data, info, rows = {}, {}, []
    for yr in years:
        f = cache / f"{r.id}_{yr}.npz"
        sc = year_scenes(geom, r.crs, yr)
        d, txt, (lo, hi) = fetch_year(r.crs, x0, y1, yr, sc)
        np.savez_compressed(f, **{k: v for k, v in d.items() if v is not None})
        data[yr], info[yr] = d, txt
        if len(sc):
            sc = sc.assign(id=r.id, year=yr, picked="")
            for tag, row in (("low", lo), ("high", hi)):
                if row is not None:
                    sc.loc[sc.sid == row.sid, "picked"] = sc.loc[sc.sid == row.sid, "picked"] + tag
            rows.append(sc[["id", "year", "date", "t", "clear", "water", "cs", "picked"]])
    compose(r.id, r.lon, r.lat, years, data, info).save(png, optimize=True)
    return pd.concat(rows) if rows else None


def main():
    global S2, SPAN
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", default=str(HERE / "results/sample/sheet.csv"))
    ap.add_argument("--out", default=str(HERE / "data/label_chips"))
    ap.add_argument("--scenes", default=str(HERE / "results/sample/scenes.csv.gz"))
    ap.add_argument("--project", default="intricate-web-334523")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--span", type=int, default=1, help="years per period, starting at year_before / year_after")
    ap.add_argument("--collection", default=S2, help="Sentinel-2 collection (S2_HARMONIZED = top of atmosphere, for years before 2019)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    S2, SPAN = a.collection, a.span
    import ee
    ee.Initialize(project=a.project)
    sheet = pd.read_csv(a.sheet)
    if a.ids:
        sheet = sheet[sheet.id.isin(a.ids)]
    out, cache = Path(a.out), Path(a.out).parent / (Path(a.out).name + "_cache")
    out.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    scenes = [pd.read_csv(a.scenes)] if Path(a.scenes).exists() else []
    failed = []
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(render_one, r, out, cache): r.id for r in sheet.itertuples()}
        for i, f in enumerate(as_completed(futs)):
            try:
                s = f.result()
                if s is not None:
                    scenes.append(s)
            except Exception as e:
                failed.append((futs[f], str(e)[:300]))
            if (i + 1) % 20 == 0:
                log.info("%d / %d", i + 1, len(futs))
                pd.concat(scenes).to_csv(a.scenes, index=False)
    if scenes:
        pd.concat(scenes).drop_duplicates(["id", "year", "t"]).to_csv(a.scenes, index=False)
    for i, e in failed:
        log.error("%s failed: %s", i, e)
    if failed:
        raise SystemExit(f"{len(failed)} id(s) failed; rerun to retry.")
    log.info("%d chips in %s", len(list(out.glob('*.png'))), out)


if __name__ == "__main__":
    main()
