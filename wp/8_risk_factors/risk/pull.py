"""Step 1: fetch and cache everything the analysis needs from Earth Engine.

    python -m risk.pull                         # every area in config.yaml, then the drone chunks
    python -m risk.pull --areas la_paz          # some areas
    python -m risk.pull --bbox -110.5 24.08 -110.25 24.36 --name my_lagoon     # a new area
    python -m risk.pull --drone-only

Safe to rerun: finished files are skipped.
"""
import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import ee_pull as E
from . import polite

HERE = Path(__file__).resolve().parents[1]
log = logging.getLogger("wp8")


def load_config(path=None):
    return yaml.safe_load(open(path or HERE / "config.yaml", encoding="utf-8"))


def years_of(cfg):
    return list(range(int(cfg["start"][:4]), int(cfg["end"][:4]) + 1))


def pull_bbox(ee, cfg, name, bbox, data):
    out = data / name
    out.mkdir(parents=True, exist_ok=True)
    p = out / "points.parquet"
    if not p.exists():
        pts, ha = E.sample_mangrove_points(ee, bbox, cfg["n_points"], cfg["seed"], workers=cfg["workers"])
        pts.to_parquet(p)
        (out / "gmw_ha.txt").write_text(f"{ha:.1f}")
        log.info("%s: %d points, GMW 2020 extent %.0f ha", name, len(pts), ha)
    pts = pd.read_parquet(p)
    if not (out / "climate.csv").exists():
        E.climate_monthly(ee, bbox, cfg["start"], cfg["end"]).to_csv(out / "climate.csv", index=False)
    if not (out / "storms.csv").exists():
        E.storms_near(ee, bbox, km=300).to_csv(out / "storms.csv", index=False)
    return E.pull_area(ee, out, pts, years_of(cfg), cfg["emb_years"], workers=cfg["workers"])


def pull_drone(ee, cfg, data):
    """Dense pulls on the 10 m grid of each drone chunk aggregated by WP3 (private inputs)."""
    failed = []
    for site in cfg["drone"]["sites"]:
        for f in sorted((Path(cfg["drone"]["agg_dir"]) / site).glob("*.npz")):
            agg = np.load(f)
            h, w = agg["n_px"].shape
            grid = (str(agg["crs"]), float(agg["x0"]), float(agg["y1"]), w, h)
            out = data / "drone" / site / f.stem
            out.mkdir(parents=True, exist_ok=True)
            p = out / "points.parquet"
            if not p.exists():
                pts = E.grid_points(*grid)
                aux = E.compute_grid(ee, E.aux_image(ee), *grid, ["gmw", "wc", "jrc_occ"])
                pts[["gmw", "wc", "jrc_occ"]] = aux
                pts.to_parquet(p)
            failed += E.pull_area(ee, out, pd.read_parquet(p), years_of(cfg), cfg["emb_years"],
                                  grid=grid, workers=cfg["workers"])
    return failed


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config")
    ap.add_argument("--areas", nargs="*")
    ap.add_argument("--bbox", nargs=4, type=float, metavar=("W", "S", "E", "N"))
    ap.add_argument("--name")
    ap.add_argument("--n-points", type=int)
    ap.add_argument("--data-dir")
    ap.add_argument("--drone-only", action="store_true")
    ap.add_argument("--no-drone", action="store_true")
    a = ap.parse_args()
    polite()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    cfg = load_config(a.config)
    if a.n_points:
        cfg["n_points"] = a.n_points
    data = Path(a.data_dir or HERE / cfg["data_dir"])
    import ee
    ee.Initialize(project=cfg["project"])
    failed = []
    if a.bbox:
        if not a.name:
            raise SystemExit("--bbox needs --name")
        failed += pull_bbox(ee, cfg, a.name, a.bbox, data)
    elif not a.drone_only:
        for name, ar in cfg["areas"].items():
            if a.areas and name not in a.areas:
                continue
            failed += pull_bbox(ee, cfg, name, ar["bbox"], data)
    if not a.bbox and not a.no_drone and not a.areas:
        failed += pull_drone(ee, cfg, data)
    if failed:
        raise SystemExit(f"{len(failed)} pulls failed (rerun to retry): {failed[:5]}")
    log.info("pull complete")


if __name__ == "__main__":
    main()
