"""WP6's own multi-year temporal chips: the same files `mangrove temporal-chips` writes, pulled in
an order that lets the blind sample start early.

`mangrove temporal-chips --config config.yaml` goes region by region, one request per chip and
year. This script builds the same images (temporal.plan_region, temporal.year_image,
chips.to_arrays, temporal.stack_years) and writes the same `data/temporal/<region>/chip_NNNN.npz`
files, but (1) plans every region's footprints first, (2) pulls all nine years of a chip in one
request, and (3) pulls the held-out test-block chips of the shipped change model
(seg.train.split_blocks(df, 0.2, seed + 1) on 0.1 degree blocks, seed 0: the split in
change.run and report.compute) before the training chips. Chips are cached, so rerunning resumes
and `mangrove temporal-chips` afterwards is a no-op.

usage: python pull_temporal.py [--config config.yaml] [--workers 3] [--only-test]
"""
import argparse
import io
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import ee
import numpy as np
import pandas as pd
from tqdm import tqdm

from mangrove_embed import BANDS, config
from mangrove_embed.chips import to_arrays
from mangrove_embed.extract import EMB, _with_retry
from mangrove_embed.seg.train import add_blocks, split_blocks
from mangrove_embed.temporal import LABEL_YEARS, YEARS, plan_region, stack_years, year_image

HERE = Path(__file__).resolve().parent
log = logging.getLogger("pull_temporal")
BLOCK_DEG, SPLIT_SEED = 0.1, 0 + 1     # change.run: block_deg 0.1, test = split_blocks(df, 0.2, seed + 1)


def fetch_stack(img, crs, x0, y1, px):
    """All years of one chip in a single computePixels call (594 bands, ~39 MB): about 2.5x
    faster than chips.fetch_chip once per year, and the arrays are identical (checked)."""
    req = {"expression": img, "fileFormat": "NPY",
           "grid": {"dimensions": {"width": px, "height": px},
                    "affineTransform": {"scaleX": 10, "shearX": 0, "translateX": float(x0),
                                        "shearY": 0, "scaleY": -10, "translateY": float(y1)},
                    "crsCode": crs}}
    return np.load(io.BytesIO(_with_retry(lambda: ee.data.computePixels(req))), max_header_size=1_000_000)


def test_mask(index):
    """The shipped model's held-out chips, from the full planned index (all regions)."""
    return split_blocks(add_blocks(index, BLOCK_DEG), 0.2, SPLIT_SEED)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(HERE / "config.yaml"))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--n-change", type=int, default=100)
    ap.add_argument("--coastal-year", type=int, default=2020)
    ap.add_argument("--only-test", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    cfg = config.load(a.config)
    ee.Initialize(project=cfg.project)
    root = Path(cfg.data_dir) / "temporal"
    index = pd.concat([plan_region(n, b, cfg, a.n_change, a.coastal_year, LABEL_YEARS)
                       for n, b in cfg.regions.items()], ignore_index=True)
    index["test"] = test_mask(index)
    log.info("%d chips planned, %d in test blocks", len(index), int(index.test.sum()))
    big = {}
    for name, bbox in cfg.regions.items():
        proj = (ee.ImageCollection(EMB).filterDate(f"{a.coastal_year}-01-01", f"{a.coastal_year + 1}-01-01")
                .filterBounds(ee.Geometry.Rectangle(bbox).centroid(1)).first().select(0).projection())
        big[name] = ee.Image.cat([year_image(bbox, cfg, proj, y, a.coastal_year) for y in YEARS]).rename(
            [f"y{y}_{b}" for y in YEARS for b in BANDS + ["class", "valid"]])

    def job(r):
        path = root / r.region / f"{r.chip}.npz"
        if path.exists():
            return
        arr = fetch_stack(big[r.region], r.crs, r.x0, r.y1, cfg.chip_px)
        per_year = [to_arrays({b: arr[f"y{y}_{b}"] for b in BANDS + ["class", "valid"]}) for y in YEARS]
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **stack_years(per_year, YEARS))
        tmp.rename(path)

    for part, sel in (("test", index.test), ("train", ~index.test)):
        if part == "train" and a.only_test:
            break
        failed = []
        with ThreadPoolExecutor(a.workers) as ex:
            futs = {ex.submit(job, r): f"{r.region}/{r.chip}" for r in index[sel].itertuples()}
            for f in tqdm(as_completed(futs), total=len(futs), desc=part, mininterval=60):
                try:
                    f.result()
                except Exception as e:
                    failed.append((futs[f], str(e)[:200]))
        for c, e in failed:
            log.error("%s failed: %s", c, e)
        if failed:
            raise SystemExit(f"{len(failed)} {part} chip(s) failed; rerun to retry.")
        log.info("%s chips done", part)


if __name__ == "__main__":
    main()
