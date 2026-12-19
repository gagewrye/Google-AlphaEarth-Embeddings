"""Step 3: pull AlphaEarth embeddings and the label-source layers for each chunk window.

For every chunk aggregated by aggregate.py, on exactly its UTM 10 m window (plus pad_px), with
ee.data.computePixels on the embedding's native grid (no resampling):

  data/ee/<site>/<chunk>_emb<year>.npz   x float16 [64, H, W], valid bool [H, W]
      years: the site's flight year, its stable_years and the 2020 label year
  data/ee/<site>/<chunk>_aux.npz
      class<year>  the repo's 11-class training label (mangrove_embed.extract.class_image),
                   255 = masked; 2020 always, the flight year too when GMW v3 has it
      seasonality  JRC Global Surface Water months of water per year (0-12)
      gwl<year>    GWL_FCS30 class for the flight year (187 = tidal flat)
      wc, ghsl     ESA WorldCover v200 class, GHSL built surface (m2 per 100 m2 cell)
      gmw<year>    GMW v3 extent (0/1) for 2017-2020

Only the windows' coordinates are sent to Earth Engine. Outputs stay in the gitignored data folder.

    python -m drone_val.fetch_ee [--workers 3]
"""
import argparse
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .common import HERE, load_config

sys.path.insert(0, str(HERE.parents[1] / "src"))

GMW_YEARS = (1996, 2007, 2008, 2009, 2010, 2015, 2016, 2017, 2018, 2019, 2020)
GWL_YEARS = range(2000, 2023)


def window(agg, pad):
    """(x0, y1, width, height) of the padded window, from an aggregate.py npz."""
    cell = float(agg["cell_m"]) if "cell_m" in agg else 10.0
    h, w = agg["n_px"].shape
    return float(agg["x0"]) - pad * cell, float(agg["y1"]) + pad * cell, w + 2 * pad, h + 2 * pad


def grid(crs, x0, y1, w, h, cell=10):
    return {"dimensions": {"width": int(w), "height": int(h)},
            "affineTransform": {"scaleX": cell, "shearX": 0, "translateX": x0,
                                "shearY": 0, "scaleY": -cell, "translateY": y1},
            "crsCode": crs}


def emb_image(ee, year, bands):
    from mangrove_embed.extract import EMB
    col = ee.ImageCollection(EMB).filterDate(f"{year}-01-01", f"{year + 1}-01-01")
    img = col.mosaic().select(bands)
    return ee.Image.cat([img.toFloat(), img.select(0).mask().rename("valid").toFloat()])


def aux_image(ee, repo_cfg, proj, site_year, label_year):
    from mangrove_embed.extract import class_image, gmw_extent_image
    bands = []
    for y in sorted({label_year, site_year} & set(GMW_YEARS)):
        labels, _ = class_image(repo_cfg, proj, year=y)
        bands.append(labels.unmask(255).rename(f"class{y}"))
    bands.append(ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("seasonality").unmask(0)
                 .rename("seasonality"))
    gy = site_year if site_year in GWL_YEARS else max(GWL_YEARS)
    bands.append(ee.ImageCollection("projects/sat-io/open-datasets/GWL_FCS30")
                 .filter(ee.Filter.eq("system:index", f"GWL_FCS30_{gy}")).first()
                 .select(0).unmask(0).rename(f"gwl{gy}"))
    bands.append(ee.ImageCollection("ESA/WorldCover/v200").first().select(0).unmask(0).rename("wc"))
    bands.append(ee.ImageCollection("JRC/GHSL/P2023A/GHS_BUILT_S_10m").first()
                 .select("built_surface").unmask(0).rename("ghsl"))
    for y in (2017, 2018, 2019, 2020):
        bands.append(gmw_extent_image(y).rename(f"gmw{y}"))
    return ee.Image.cat([b.toFloat() for b in bands])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config")
    ap.add_argument("--data-dir")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    cfg = load_config(a.config)
    import ee
    from mangrove_embed import BANDS
    from mangrove_embed.config import load as load_repo_cfg
    from mangrove_embed.extract import _with_retry
    ee.Initialize(project=cfg["project"])
    repo_cfg = load_repo_cfg()
    data = Path(a.data_dir or HERE / cfg["data_dir"])
    jobs = []
    for site, s in cfg["sites"].items():
        years = sorted(set(s["stable_years"]) | {s["year"], cfg["label_year"]})
        for f in sorted((data / "agg" / site).glob("*.npz")):
            agg = np.load(f)
            x0, y1, w, h = window(agg, cfg["pad_px"])
            g = grid(s["crs"], x0, y1, w, h, cfg["cell_m"])
            out = data / "ee" / site
            for y in years:
                jobs.append((out / f"{f.stem}_emb{y}.npz", ("emb", y), g, s))
            jobs.append((out / f"{f.stem}_aux.npz", ("aux", None), g, s))

    def run(path, kind, g, s):
        if path.exists():
            return
        proj = ee.Projection(s["crs"]).atScale(cfg["cell_m"])
        if kind[0] == "emb":
            img = emb_image(ee, kind[1], BANDS)
        else:
            img = aux_image(ee, repo_cfg, proj, s["year"], cfg["label_year"])
        arr = _with_retry(lambda: ee.data.computePixels(
            {"expression": img, "fileFormat": "NUMPY_NDARRAY", "grid": g}))
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npz")
        if kind[0] == "emb":
            valid = arr["valid"] > 0
            x = np.stack([arr[b] for b in BANDS]).astype(np.float32)
            x[:, ~valid] = 0
            np.savez_compressed(tmp, x=x.astype(np.float16), valid=valid)
        else:
            np.savez_compressed(tmp, **{n: arr[n].astype(np.int16) for n in arr.dtype.names})
        tmp.replace(path)

    failed = []
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(run, *j): j[0] for j in jobs}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                f.result()
            except Exception as e:
                failed.append((futs[f].name, str(e)[:300]))
            if i % 10 == 0 or i == len(futs):
                print(f"{i}/{len(futs)} requests done", flush=True)
    for n, e in failed:
        print("FAILED", n, e)
    if failed:
        raise SystemExit(f"{len(failed)} request(s) failed; rerun to retry (finished files are kept).")


if __name__ == "__main__":
    main()
