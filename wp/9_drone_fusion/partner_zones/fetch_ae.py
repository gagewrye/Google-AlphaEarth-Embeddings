"""Pull AlphaEarth annual embeddings (GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL) for the zone footprints.

    python -I fetch_ae.py <year> <mosaic.tif> [<mosaic.tif> ...]

Same method as wp9 fusion.fetch_ee: native UTM 10 m grid (the mosaic's own UTM zone), snapped outward to
multiples of 10 m and padded by 6 px, the year's mosaic of the collection, unmask(0) plus a valid band,
fetched with computePixels. Only the grid (CRS + affine + size) goes to Earth Engine, in 256 x 256 px
blocks. Output: <zones_dir>/ae/<stem>_ae<year>.tif, float32, 65 bands (A00..A63, valid), DEFLATE.
"""
import math
import sys
import time
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin
from pyproj.aoi import AreaOfInterest
from pyproj.database import query_utm_crs_info
from rasterio.warp import transform_bounds

PKG = Path(__file__).resolve().parents[1]            # wp/9_drone_fusion
sys.path.insert(0, str(PKG))
sys.path.insert(0, str(PKG.parents[1] / "src"))
from fusion.common import load_config  # noqa: E402
from fusion.fetch_ee import ae_image, chunk_grid, ee_grid  # noqa: E402
from mangrove_embed import BANDS  # noqa: E402
from mangrove_embed.extract import _with_retry  # noqa: E402

import ee  # noqa: E402

CELL, PAD, BLK = 10, 6, 256
CFG = load_config()
OUT = Path(CFG["zones_dir"]) / "ae"


def utm_of(s):
    """EPSG code of the WGS 84 UTM zone the mosaic lies in."""
    w, so, e, n = transform_bounds(s.crs, "EPSG:4326", *s.bounds)
    return "EPSG:" + query_utm_crs_info(datum_name="WGS 84", area_of_interest=AreaOfInterest(w, so, e, n))[0].code


year = int(sys.argv[1])
ee.Initialize(project=CFG["project"])
img = ae_image(ee, year)
for src_p in sys.argv[2:]:
    src_p = Path(src_p)
    dst = OUT / f"{src_p.stem}_ae{year}.tif"
    if dst.exists():
        print("exists", dst); continue
    with rasterio.open(src_p) as s:
        CRS = utm_of(s)
        b = transform_bounds(s.crs, CRS, *s.bounds, densify_pts=21)
    x0, y1, W, H = chunk_grid(b, CELL, PAD)
    arr = np.zeros((65, H, W), np.float32)
    t0 = time.time()
    for r in range(0, H, BLK):
        for c in range(0, W, BLK):
            w, h = min(BLK, W - c), min(BLK, H - r)
            g = ee_grid(CRS, x0 + c * CELL, y1 - r * CELL, w, h, CELL)
            a = _with_retry(lambda: ee.data.computePixels({"expression": img, "fileFormat": "NUMPY_NDARRAY", "grid": g}))
            arr[:, r:r + h, c:c + w] = np.stack([a[k] for k in BANDS + ["valid"]])
    tmp = dst.with_suffix(".tmp.tif")
    with rasterio.open(tmp, "w", driver="GTiff", width=W, height=H, count=65, dtype="float32", crs=CRS,
                       transform=from_origin(x0, y1, CELL, CELL), tiled=True, blockxsize=256, blockysize=256,
                       compress="deflate", predictor=3) as d:
        d.write(arr)
        d.descriptions = tuple(BANDS + ["valid"])
        d.update_tags(source=f"GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL {year}, mosaic, unmask(0); band 65 = valid mask")
    tmp.replace(dst)
    print(dst, (W, H), f"valid {arr[64].mean():.3f}", f"{time.time() - t0:.0f} s", flush=True)
