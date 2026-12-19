"""
Pull every Earth Engine input for WP1, keyed to the shared extraction.

    python -m baselines.pull [--kinds points s2 ccdc hls] [--regions ...] [--wait]

--wait keeps passing over the shared data until `_SHARED_DONE.txt` appears and everything that
exists has been pulled, so it can be started while the shared extraction is still running.
Resumable; at most 3 concurrent requests.
"""
import argparse
import logging
import time
from pathlib import Path

import yaml

from . import DATA, PROJECT, SHARED_DATA, YEAR
from .ee_features import pull_chips, pull_points

DEFAULT_CFG = Path(__file__).resolve().parents[3] / "configs" / "default.yaml"


def regions_bbox():
    return yaml.safe_load(open(DEFAULT_CFG, encoding="utf-8"))["regions"]


def one_pass(kinds, regions, workers):
    bbox = regions_bbox()
    if regions:
        bbox = {k: v for k, v in bbox.items() if k in regions}
    failed = 0
    for kind in kinds:
        if kind == "points":
            failed += pull_points(SHARED_DATA / "processed", DATA, bbox, YEAR, workers, PROJECT)
        else:
            failed += pull_chips(kind, SHARED_DATA / "chips", DATA, list(bbox), YEAR, workers,
                                 PROJECT)
    return failed


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", nargs="*", default=["points", "s2", "ccdc", "hls"])
    ap.add_argument("--regions", nargs="*")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--wait", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")
    while True:
        done = (SHARED_DATA / "_SHARED_DONE.txt").exists()
        failed = one_pass(a.kinds, a.regions, a.workers)
        if not a.wait or (done and not failed):
            break
        if (SHARED_DATA / "_SHARED_FAILED.txt").exists():
            logging.error("shared extraction failed; stopping")
            break
        time.sleep(120)
    logging.info("pull finished, %d failures in the last pass", failed)
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
