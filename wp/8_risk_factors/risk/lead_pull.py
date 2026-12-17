"""Earth Engine pulls for the lead follow-ups (all cached; safe to rerun).

    python -m risk.lead_pull sr        # Sentinel-2 surface reflectance, 2019-2026, every area
    python -m risk.lead_pull landsat   # Landsat 8/9 NDVI, 2013-2026, Baja areas + Black River
    python -m risk.lead_pull patch     # embeddings 2017, 2018, 2024, 2025 on a window per drone site
    python -m risk.lead_pull all
"""
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import ee_pull as E
from . import polite
from .pull import HERE, load_config

log = logging.getLogger("wp8")


def area_bbox(cfg, name):
    return (cfg["areas"].get(name) or cfg["leads"]["extra_areas"][name])["bbox"]


def points(ee, cfg, name, data):
    out = data / name
    out.mkdir(parents=True, exist_ok=True)
    p = out / "points.parquet"
    if not p.exists():
        pts, ha = E.sample_mangrove_points(ee, area_bbox(cfg, name), cfg["n_points"], cfg["seed"],
                                           workers=cfg["workers"])
        pts.to_parquet(p)
        (out / "gmw_ha.txt").write_text(f"{ha:.1f}")
    return pd.read_parquet(p)


def pull_sr(ee, cfg, data):
    years = list(range(int(cfg["leads"]["sr_start"][:4]), int(cfg["end"][:4]) + 1))
    failed = []
    for name in cfg["areas"]:
        failed += E.pull_area(ee, data / name, points(ee, cfg, name, data), years, [],
                              workers=cfg["workers"], series="sr")
    return failed


def pull_landsat(ee, cfg, data):
    years = list(range(int(cfg["leads"]["landsat_start"][:4]), int(cfg["end"][:4]) + 1))
    failed = []
    for name in cfg["leads"]["landsat_areas"]:
        try:
            pts = points(ee, cfg, name, data)
        except SystemExit as e:                      # no mangrove in the box: a result, not a failure
            (data / name).mkdir(parents=True, exist_ok=True)
            (data / name / "NO_MANGROVE.txt").write_text(str(e))
            log.info("%s: %s", name, e)
            continue
        out = data / name
        if not (out / "storms_2013.csv").exists():
            E.storms_near(ee, area_bbox(cfg, name), km=300, since=2013).to_csv(out / "storms_2013.csv", index=False)
        if not (out / "climate.csv").exists():
            E.climate_monthly(ee, area_bbox(cfg, name), cfg["start"], cfg["end"]).to_csv(out / "climate.csv", index=False)
        failed += E.pull_area(ee, out, pts, years, [], workers=cfg["workers"], series="ls")
    return failed


def site_window(cfg, site, pad):
    """Bounding 10 m window of a site's drone chunks plus a margin -> (crs, x0, y1, w, h)."""
    x0 = y0 = np.inf
    x1 = y1 = -np.inf
    crs = None
    for f in sorted((Path(cfg["drone"]["agg_dir"]) / site).glob("*.npz")):
        a = np.load(f)
        h, w = a["n_px"].shape
        crs = str(a["crs"])
        x0, x1 = min(x0, float(a["x0"])), max(x1, float(a["x0"]) + 10 * w)
        y1, y0 = max(y1, float(a["y1"])), min(y0, float(a["y1"]) - 10 * h)
    return crs, x0 - 10 * pad, y1 + 10 * pad, int(round((x1 - x0) / 10)) + 2 * pad, int(round((y1 - y0) / 10)) + 2 * pad


def pull_patch(ee, cfg, data):
    failed = []
    for site in cfg["drone"]["sites"]:
        crs, x0, y1, w, h = site_window(cfg, site, cfg["leads"]["patch_pad_px"])
        out = data / "patch" / site
        out.mkdir(parents=True, exist_ok=True)
        geom = ee.Geometry.Rectangle([x0, y1 - 10 * h, x0 + 10 * w, y1], crs, False)
        for year in (2017, 2018, 2024, 2025):
            path = out / f"emb_{year}.npz"
            if path.exists():
                continue
            try:
                img = E.emb_year_image(ee, geom, year)
                parts = [E.compute_grid(ee, img, crs, x0, y1, w, h, E.EMB_BANDS[k:k + 8]) for k in range(0, 64, 8)]
                x = np.concatenate(parts, 1).reshape(h, w, 64)
                tmp = out / f"emb_{year}.tmp.npz"
                np.savez_compressed(tmp, x=np.where(x < -8, np.nan, x).astype(np.float16), x0=x0, y1=y1, crs=crs)
                tmp.replace(path)
                log.info("patch %s %s (%dx%d)", site, year, w, h)
            except Exception as e:
                failed.append((site, year, str(e)[:200]))
                log.error("patch %s %s failed: %s", site, year, str(e)[:200])
    return failed


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    polite()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    cfg = load_config()
    data = HERE / cfg["data_dir"]
    import ee
    ee.Initialize(project=cfg["project"])
    failed = []
    if what in ("patch", "all"):
        failed += pull_patch(ee, cfg, data)
    if what in ("sr", "all"):
        failed += pull_sr(ee, cfg, data)
    if what in ("landsat", "all"):
        failed += pull_landsat(ee, cfg, data)
    if failed:
        raise SystemExit(f"{len(failed)} pulls failed (rerun to retry): {failed[:5]}")
    log.info("lead pull complete: %s", what)


if __name__ == "__main__":
    main()
