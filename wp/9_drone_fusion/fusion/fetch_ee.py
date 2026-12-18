"""Step 2: pull the 10 m satellite inputs for every chunk footprint from Earth Engine.

For each chunk, on a UTM 10 m grid snapped to multiples of 10 m (the Sentinel-2 and AlphaEarth
native grid, so nothing is resampled) and padded by pad_px:

  data/ee/<chunk>_ae<year>.npz   x float16 [64, H, W]: AlphaEarth annual embedding, for the
                                 flight year and the other years in the site's `years`
  data/ee/<chunk>_s2_<tag>.npz   x float16 [10, H, W]: Sentinel-2 L1C top-of-atmosphere
                                 reflectance, median of the Cloud Score+ (cs_cdf >= cs_min) clear
                                 observations in the window; n = clear observations per pixel.
                                 tag = year (the flight-month window in that year) or "off"
                                 (the off-season window of the flight year)
  each file also stores x0, y1 (upper-left corner, m), cell and crs.

Only the windows' coordinates go to Earth Engine. Outputs stay in the gitignored data folder.

    python -m fusion.fetch_ee [--workers 3]
"""
import argparse
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .common import HERE, load_config

sys.path.insert(0, str(HERE.parents[1] / "src"))


def chunk_grid(bounds, cell=10, pad=6):
    """(x0, y1, width, height) of the padded window snapped outward to multiples of cell."""
    left, bottom, right, top = bounds
    x0 = math.floor(left / cell) * cell - pad * cell
    y1 = math.ceil(top / cell) * cell + pad * cell
    x1 = math.ceil(right / cell) * cell + pad * cell
    y0 = math.floor(bottom / cell) * cell - pad * cell
    return x0, y1, int(round((x1 - x0) / cell)), int(round((y1 - y0) / cell))


def ee_grid(crs, x0, y1, w, h, cell=10):
    return {"dimensions": {"width": int(w), "height": int(h)},
            "affineTransform": {"scaleX": cell, "shearX": 0, "translateX": x0,
                                "shearY": 0, "scaleY": -cell, "translateY": y1},
            "crsCode": crs}


def s2_windows(site):
    """{tag: (start, end)} for one site: the flight-month window in each year, plus 'off'."""
    a, b = site["s2_window"]
    out = {str(y): (f"{y}-{a}", f"{y}-{b}") for y in site["years"]}
    out["off"] = tuple(site["s2_offseason"])
    return out


def ae_image(ee, year):
    from mangrove_embed import BANDS
    from mangrove_embed.extract import EMB
    img = ee.ImageCollection(EMB).filterDate(f"{year}-01-01", f"{year + 1}-01-01").mosaic().select(BANDS)
    return ee.Image.cat([img.toFloat().unmask(0), img.select(0).mask().rename("valid").toFloat()])


def s2_image(ee, cfg, start, end):
    cs = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
    col = (ee.ImageCollection(cfg["s2_collection"]).filterDate(start, end)
           .linkCollection(cs, ["cs_cdf"])
           .map(lambda im: im.updateMask(im.select("cs_cdf").gte(cfg["cs_min"]))))
    col = col.select(cfg["s2_bands"])
    n = col.select(0).count().unmask(0).rename("valid").toFloat()
    return ee.Image.cat([col.median().divide(10000).toFloat().unmask(0), n])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--chunks", default="chunks.json", help="chunk list in data/ (chunks8.json for the hand-labelled set)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    import ee
    from mangrove_embed import BANDS
    from mangrove_embed.extract import _with_retry
    ee.Initialize(project=cfg["project"])
    data = Path(cfg["data_dir"])
    chunks = json.loads((data / a.chunks).read_text())
    jobs = []
    for c in chunks:
        s = cfg["sites"][c["site"]]
        g = chunk_grid(c["bounds"], cfg["cell_m"], cfg["pad_px"])
        for y in s["years"]:
            jobs.append((data / "ee" / f"{c['name']}_ae{y}.npz", ("ae", y), g, s["crs"]))
        for tag, win in s2_windows(s).items():
            jobs.append((data / "ee" / f"{c['name']}_s2_{tag}.npz", ("s2", win), g, s["crs"]))

    def run(path, kind, g, crs):
        if path.exists():
            return
        img = ae_image(ee, kind[1]) if kind[0] == "ae" else s2_image(ee, cfg, *kind[1])
        bands = BANDS if kind[0] == "ae" else cfg["s2_bands"]
        arr = _with_retry(lambda: ee.data.computePixels(
            {"expression": img, "fileFormat": "NUMPY_NDARRAY", "grid": ee_grid(crs, *g, cfg["cell_m"])}))
        x = np.stack([arr[b] for b in bands]).astype(np.float16)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, x=x, n=arr["valid"].astype(np.int16), x0=g[0], y1=g[1],
                            cell=cfg["cell_m"], crs=crs)
        tmp.replace(path)

    failed = []
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(run, *j): j[0] for j in jobs}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                f.result()
            except Exception as e:
                failed.append((futs[f].name, str(e)[:300]))
            if i % 50 == 0 or i == len(futs):
                print(f"{i}/{len(futs)} requests done", flush=True)
    for n, e in failed:
        print("FAILED", n, e)
    if failed:
        raise SystemExit(f"{len(failed)} request(s) failed; rerun to retry (finished files are kept).")


if __name__ == "__main__":
    main()
