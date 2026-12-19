"""Step 3: AlphaEarth and Sentinel-2 rasters per chunk (ROI), in WP9's file format.

  data_dir/ee/<chunk>_ae<year>.npz   x float16 [64, H, W]  AlphaEarth annual embedding
  data_dir/ee/<chunk>_s2_<tag>.npz   x float16 [10, H, W]  Sentinel-2 L1C TOA, Cloud Score+ cs_cdf >= cs_min,
                                     median over the window; tag = year (flight-month +- 1 window of
                                     that year) or "off" (the window six months away)
  --controls adds every AlphaEarth year 2017-2025, Sentinel-2 for the flight year +-1, +-2, and "off".
  each with n (valid observations), x0, y1, cell, crs, and disp_mean / disp_max (below).

The image grid is Lambert-93 (EPSG:2154), so the rasters must be too for WP9's data.py to read
them unchanged. The 10 m grid is placed so that one of its nodes lies on a node of the native UTM
10 m grid (the AlphaEarth / Sentinel-2 pixel grid) at the ROI centre, and Earth Engine resamples
by nearest neighbour, so no values are mixed. Away from the centre the two grids drift apart by
the difference in meridian convergence; disp_mean / disp_max record, over the ROI's cells, the
distance from each requested cell centre to the native pixel centre whose value it receives.

Each request is logged to data_dir/ee_requests.csv (seconds, bytes). Quota or rate errors are
retried with exponential back-off; if they persist the run stops and says so.

    python -m pubdrone.fetch_ee [--workers 3] [--controls] [--limit N]
"""
import argparse
import csv
import json
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .common import load_config, utm_epsg

EMB = "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL"
AE_BANDS = [f"A{i:02d}" for i in range(64)]
AE_YEARS = list(range(2017, 2026))     # the collection holds 2017-2025


class QuotaBlocked(RuntimeError):
    pass


def snapped_grid(bounds, epsg_utm, cell=10, pad=6):
    """(x0, y1, w, h) of a Lambert-93 grid covering bounds + pad cells, one node on a native UTM node."""
    from pyproj import Transformer
    fwd = Transformer.from_crs("EPSG:2154", f"EPSG:{epsg_utm}", always_xy=True)
    inv = Transformer.from_crs(f"EPSG:{epsg_utm}", "EPSG:2154", always_xy=True)
    left, bottom, right, top = bounds
    ux, uy = fwd.transform((left + right) / 2, (bottom + top) / 2)
    nx, ny = inv.transform(round(ux / cell) * cell, round(uy / cell) * cell)
    x0 = nx + cell * math.floor((left - nx) / cell) - pad * cell
    x1 = nx + cell * math.ceil((right - nx) / cell) + pad * cell
    y1 = ny + cell * math.ceil((top - ny) / cell) + pad * cell
    y0 = ny + cell * math.floor((bottom - ny) / cell) - pad * cell
    return x0, y1, int(round((x1 - x0) / cell)), int(round((y1 - y0) / cell))


def displacement(grid, epsg_utm, bounds, cell=10):
    """Mean and max distance (m) from the grid's cell centres inside bounds to the nearest native pixel centre."""
    from pyproj import Transformer
    x0, y1, w, h = grid
    xs = x0 + cell * (np.arange(w) + 0.5)
    ys = y1 - cell * (np.arange(h) + 0.5)
    xs, ys = xs[(xs > bounds[0]) & (xs < bounds[2])], ys[(ys > bounds[1]) & (ys < bounds[3])]
    X, Y = np.meshgrid(xs, ys)
    ux, uy = Transformer.from_crs("EPSG:2154", f"EPSG:{epsg_utm}", always_xy=True).transform(X, Y)
    dx = ux - (np.floor(ux / cell) * cell + cell / 2)
    dy = uy - (np.floor(uy / cell) * cell + cell / 2)
    d = np.hypot(dx, dy)
    return float(d.mean()), float(d.max())


def ee_grid(x0, y1, w, h, cell=10, crs="EPSG:2154"):
    return {"dimensions": {"width": int(w), "height": int(h)},
            "affineTransform": {"scaleX": cell, "shearX": 0, "translateX": x0, "shearY": 0, "scaleY": -cell, "translateY": y1},
            "crsCode": crs}


def ae_image(ee, year):
    img = ee.ImageCollection(EMB).filterDate(f"{year}-01-01", f"{year + 1}-01-01").mosaic().select(AE_BANDS)
    return ee.Image.cat([img.toFloat().unmask(0), img.select(0).mask().rename("valid").toFloat()])


def s2_image(ee, cfg, start, end):
    cs = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
    col = (ee.ImageCollection(cfg["s2_collection"]).filterDate(start, end).linkCollection(cs, ["cs_cdf"])
           .map(lambda im: im.updateMask(im.select("cs_cdf").gte(cfg["cs_min"]))))
    col = col.select(cfg["s2_bands"])
    n = col.select(0).count().unmask(0).rename("valid").toFloat()
    return ee.Image.cat([col.median().divide(10000).toFloat().unmask(0), n])


def shift_years(window, dy):
    a, b = window
    return [f"{int(a[:4]) + dy}{a[4:]}", f"{int(b[:4]) + dy}{b[4:]}"]


def jobs_for(chunks, cfg, controls):
    data = Path(cfg["data_dir"])
    out = []
    for c in chunks:
        s = cfg["sites"][c["site"]]
        lon, lat = _lonlat(c["bounds"])
        epsg = utm_epsg(lon, lat)
        g = snapped_grid(c["bounds"], epsg, cfg["cell_m"], cfg["pad_px"])
        y = s["year"]
        ae_years = AE_YEARS if controls else [y]          # every year: WP9's multi-year inputs (aem, ae3)
        s2_years = s["years"] if controls else [y]
        for yy in ae_years:
            out.append((data / "ee" / f"{c['name']}_ae{yy}.npz", ("ae", yy), g, epsg, c["bounds"]))
        for yy in s2_years:
            out.append((data / "ee" / f"{c['name']}_s2_{yy}.npz", ("s2", shift_years(s["s2_flight"], yy - y)), g, epsg, c["bounds"]))
        if controls:
            out.append((data / "ee" / f"{c['name']}_s2_off.npz", ("s2", s["s2_offseason"]), g, epsg, c["bounds"]))
    return out


def _lonlat(b):
    from pyproj import Transformer
    return Transformer.from_crs("EPSG:2154", "EPSG:4326", always_xy=True).transform((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def compute(ee, img, grid, tries=7):
    for k in range(tries):
        try:
            return ee.data.computePixels({"expression": img, "fileFormat": "NUMPY_NDARRAY", "grid": grid})
        except ee.EEException as e:
            msg = str(e).lower()
            transient = any(s in msg for s in ("too many", "rate", "quota", "429", "503", "unavailable", "internal error", "deadline"))
            if not transient:
                raise
            if k == tries - 1:
                raise QuotaBlocked(str(e)[:300])
            time.sleep(min(120, 2 ** (k + 1) + np.random.rand()))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--controls", action="store_true", help="also the other years and the off-season Sentinel-2 window")
    ap.add_argument("--limit", type=int, help="only the first N chunks (feasibility test)")
    ap.add_argument("--only", choices=["ae", "s2"])
    a = ap.parse_args()
    cfg = load_config(a.config)
    import ee
    ee.Initialize(project=cfg["project"])
    data = Path(cfg["data_dir"])
    chunks = json.loads((data / "chunks8.json").read_text())[:a.limit]
    jobs = [j for j in jobs_for(chunks, cfg, a.controls) if not j[0].exists() and (not a.only or j[1][0] == a.only)]
    log_path = data / "ee_requests.csv"
    new = not log_path.exists()
    lock = threading.Lock()
    logf = open(log_path, "a", newline="")
    w = csv.writer(logf)
    if new:
        w.writerow(["file", "kind", "seconds", "bytes", "pixels", "disp_mean", "disp_max", "time"])
    stop = threading.Event()

    def run(path, kind, g, epsg, bounds):
        if stop.is_set():
            return
        img = ae_image(ee, kind[1]) if kind[0] == "ae" else s2_image(ee, cfg, *kind[1])
        bands = AE_BANDS if kind[0] == "ae" else cfg["s2_bands"]
        t0 = time.time()
        arr = compute(ee, img, ee_grid(*g[:4], cfg["cell_m"]))
        dt = time.time() - t0
        x = np.stack([arr[b] for b in bands]).astype(np.float16)
        dm, dx = displacement(g, epsg, bounds, cfg["cell_m"])
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez_compressed(tmp, x=x, n=arr["valid"].astype(np.int16), x0=g[0], y1=g[1], cell=cfg["cell_m"],
                            crs="EPSG:2154", native_epsg=epsg, disp_mean=dm, disp_max=dx)
        tmp.replace(path)
        with lock:
            w.writerow([path.name, kind[0], round(dt, 2), path.stat().st_size, int(g[2] * g[3]), round(dm, 2), round(dx, 2),
                        time.strftime("%Y-%m-%dT%H:%M:%S")])
            logf.flush()

    failed, t0 = [], time.time()
    print(f"{len(jobs)} requests for {len(chunks)} chunks", flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(run, *j): j[0] for j in jobs}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                f.result()
            except QuotaBlocked as e:
                stop.set()
                failed.append((futs[f].name, "QUOTA: " + str(e)))
            except Exception as e:
                failed.append((futs[f].name, str(e)[:300]))
            if i % 50 == 0 or i == len(futs):
                print(f"{i}/{len(futs)} requests, {time.time() - t0:.0f} s", flush=True)
    logf.close()
    for n, e in failed[:20]:
        print("FAILED", n, e)
    if stop.is_set():
        raise SystemExit("Earth Engine kept refusing for quota or rate reasons; stopped. Finished files are kept.")
    if failed:
        raise SystemExit(f"{len(failed)} request(s) failed; rerun to retry.")


if __name__ == "__main__":
    main()
