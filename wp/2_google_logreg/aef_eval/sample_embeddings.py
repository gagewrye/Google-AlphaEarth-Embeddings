"""Sample GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL at every evaluation point and year.

    python -m aef_eval.sample_embeddings --root data/zenodo_16585402/extracted/evaluation \
        --out data/embeddings --workers 3

Points are grouped by (year, UTM zone) and sampled on that zone's 10 m UTM grid, which is the grid
the product is stored on, so each point gets the native pixel that contains it. Every batch is
cached as a parquet file; a rerun only pulls the batches that are missing. At most 3 workers,
because the Earth Engine quota is shared.
"""
from __future__ import annotations

import argparse
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from .datasets import BANDS, SPECS, point_requests

log = logging.getLogger("wp2.sample")
EMB = "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL"
PROJECT = "intricate-web-334523"
BATCH = 1000


def utm_epsg(lon, lat):
    """EPSG code of the UTM zone holding each point (326xx north, 327xx south)."""
    zone = np.clip(np.floor((np.asarray(lon) + 180) / 6).astype(int) + 1, 1, 60)
    return np.where(np.asarray(lat) >= 0, 32600, 32700) + zone


def plan_batches(req, batch=BATCH):
    """Split requests into deterministic batches keyed (year, epsg, index)."""
    req = req.copy()
    req["epsg"] = utm_epsg(req.x, req.y)
    req = req.sort_values(["year", "epsg", "y", "x"]).reset_index(drop=True)
    req["chunk"] = req.groupby(["year", "epsg"]).cumcount() // batch
    return {f"{y}_{e}_{c:04d}": g[["x", "y", "year"]].reset_index(drop=True)
            for (y, e, c), g in req.groupby(["year", "epsg", "chunk"])}


def _pull(ee, pts, year, epsg):
    img = (ee.ImageCollection(EMB).filterDate(f"{year}-01-01", f"{year + 1}-01-01")
           .mosaic().select(BANDS))
    fc = ee.FeatureCollection([
        ee.Feature(ee.Geometry.Point([float(x), float(y)]), {"i": i})
        for i, (x, y) in enumerate(zip(pts.x, pts.y))])
    out = img.reduceRegions(collection=fc, reducer=ee.Reducer.first(),
                            crs=f"EPSG:{epsg}", scale=10)
    df = ee.data.computeFeatures({"expression": out.select(["i"] + BANDS, None, False),
                                  "fileFormat": "PANDAS_DATAFRAME"})
    df = df.set_index("i").reindex(range(len(pts))) if len(df) else pd.DataFrame(index=range(len(pts)))
    return df.reindex(columns=BANDS).to_numpy(dtype="float32")


def pull_with_retry(ee, pts, year, epsg, tries=7):
    for k in range(tries):
        try:
            return _pull(ee, pts, year, epsg)
        except Exception as e:  # noqa: BLE001 - EE raises several exception types
            if k == tries - 1:
                raise
            wait = min(120, 2 ** (k + 1)) + np.random.rand() * 3
            log.warning("batch %s/%s failed (%s); retry in %.0fs", year, epsg, str(e)[:120], wait)
            time.sleep(wait)


def run(root, out, workers=3, names=None, limit=None):
    return run_requests(point_requests(root, names), out, workers, limit)


def run_requests(req, out, workers=3, limit=None):
    """Sample an explicit table of (x, y, year) requests into `out` (its own cache directory)."""
    import ee
    ee.Initialize(project=PROJECT)
    out = Path(out)
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    batches = plan_batches(req)
    todo = [k for k in batches if not (cache / f"{k}.parquet").exists()]
    # smallest (year, zone) groups first, so the two LUCAS evaluations (2018, Europe: half of all
    # points) come last and the other thirteen can be evaluated while they finish
    group_size = pd.Series([k.rsplit("_", 1)[0] for k in batches]).value_counts()
    todo.sort(key=lambda k: (group_size[k.rsplit("_", 1)[0]], k))
    if limit:
        todo = todo[:limit]
    log.info("%d batches, %d to pull", len(batches), len(todo))

    def work(key):
        pts = batches[key]
        year, epsg = key.split("_")[:2]
        arr = pull_with_retry(ee, pts, int(year), int(epsg))
        df = pd.concat([pts, pd.DataFrame(arr, columns=BANDS)], axis=1)
        tmp = cache / f"{key}.tmp"
        df.to_parquet(tmp)
        tmp.replace(cache / f"{key}.parquet")
        return key

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=min(workers, 3)) as ex:
        for n, f in enumerate(as_completed([ex.submit(work, k) for k in todo]), 1):
            f.result()
            if n % 20 == 0 or n == len(todo):
                log.info("%d/%d batches (%.0f s)", n, len(todo), time.time() - t0)
    if limit:
        return None
    return merge(batches, cache, out)


def merge(batches, cache, out, partial=False):
    """Concatenate cached batches into embeddings.parquet (embeddings_partial.parquet if some
    batches are still missing and partial=True)."""
    have = [k for k in batches if (cache / f"{k}.parquet").exists()]
    if len(have) < len(batches) and not partial:
        raise RuntimeError(f"{len(batches) - len(have)} batches missing")
    name = "embeddings.parquet" if len(have) == len(batches) else "embeddings_partial.parquet"
    emb = pd.concat([pd.read_parquet(cache / f"{k}.parquet") for k in have], ignore_index=True)
    emb.to_parquet(out / name)
    log.info("wrote %s: %d rows, %d masked", out / name, len(emb),
             int(emb[BANDS].isna().any(axis=1).sum()))
    return emb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/zenodo_16585402/extracted/evaluation")
    ap.add_argument("--out", default="data/embeddings")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--datasets", nargs="*", choices=list(SPECS))
    ap.add_argument("--limit", type=int, help="pull only this many batches (smoke test)")
    ap.add_argument("--merge-partial", action="store_true",
                    help="no pulls: write embeddings_partial.parquet from the batches cached so far")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if a.merge_partial:
        out = Path(a.out)
        merge(plan_batches(point_requests(a.root, a.datasets)), out / "cache", out, partial=True)
    else:
        run(a.root, a.out, a.workers, a.datasets, a.limit)


if __name__ == "__main__":
    main()
