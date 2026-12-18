"""Step 1 (FLAIR-HUB): index every patch from the dataset's own metadata and draw the ROIs to prepare.

Reads four GeoPackages that `--fetch` pulls out of data/GLOBAL_ALL_MTD.zip on Hugging Face by
range requests (about 27 MB of the 2.1 GB archive): patch geometry and ROI, flight date, label
class counts, and the official split columns. Writes

  raw_dir/mtd/*.gpkg                    the four metadata files (not committed)
  data_dir/selection.json               the drawn ROIs and their patches (rois_per_domain per departement)
  data_dir/sites.json                   one entry per domain (departement and flight year): year, crs, Sentinel-2 windows, years
  results/flair_hub_domains.csv         per departement: year, flight months, ROIs, patches, area,
                                        centroid, UTM zone, official split, class shares (all patches)

    python -m pubdrone.flair_index [--fetch]
"""
import argparse
import json
import sqlite3
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .common import load_config, new_csv, utm_epsg

GPKG = ["GLOBAL_ALL_MTD_GEOM", "GLOBAL_AERIAL_MTD_DATES", "GLOBAL_AERIAL_MTD_LABEL-COSIA", "GLOBAL_ALL_MTD_SPLIT"]


def fetch(cfg):
    from .hf import RangeFile
    out = Path(cfg["raw_dir"]) / "mtd"
    out.mkdir(parents=True, exist_ok=True)
    z = zipfile.ZipFile(RangeFile(cfg["flair"]["repo"], "data/GLOBAL_ALL_MTD.zip"))
    for k in GPKG:
        if not (out / f"{k}.gpkg").exists():
            (out / f"{k}.gpkg").write_bytes(z.read(f"GLOBAL_ALL_MTD/{k}.gpkg"))


def read_table(path, table, cols):
    with sqlite3.connect(path) as c:
        return pd.read_sql(f'select {", ".join(chr(34) + x + chr(34) for x in cols)} from "{table}"', c)


def patches(cfg):
    """One row per patch: patch_id, domain, year, roi, row, col, bounds, date, split, 19 class counts."""
    mtd = Path(cfg["raw_dir"]) / "mtd"
    g = read_table(mtd / "GLOBAL_ALL_MTD_GEOM.gpkg", "GLOBAL_ALL_MTD_GEOM",
                   ["patch_id", "patch_xmin", "patch_xmax", "patch_ymin", "patch_ymax", "patch_row", "patch_col",
                    "ROI_id", "ROI_xmin", "ROI_xmax", "ROI_ymin", "ROI_ymax"])
    d = read_table(mtd / "GLOBAL_AERIAL_MTD_DATES.gpkg", "GLOBAL_AERIAL_MTD_DATES", ["patch_id", "date", "camera"])
    lab = read_table(mtd / "GLOBAL_AERIAL_MTD_LABEL-COSIA.gpkg", "GLOBAL_AERIAL_MTD_LABEL-COSIA",
                     ["patch_id"] + [f"label-cosia_{i}" for i in range(19)])
    s = read_table(mtd / "GLOBAL_ALL_MTD_SPLIT.gpkg", "GLOBAL_ALL_MTD_SPLIT", ["patch_id", "split_flairhub"])
    p = g.merge(d, on="patch_id").merge(lab, on="patch_id").merge(s, on="patch_id")
    for c in ("ROI_xmin", "ROI_xmax", "ROI_ymin", "ROI_ymax"):
        p[c] = p[c].astype(float)
    p["domain"] = p["patch_id"].str.split("_").str[0]                 # e.g. D004-2021
    p["dept"] = p["domain"].str.split("-").str[0]                     # D004
    p["year"] = p["domain"].str.split("-").str[1].astype(int)
    p["roi"] = p["ROI_id"].str.split("_", n=1).str[1]                 # AA-S1-32
    p["month"] = p["date"].str[4:6].astype(int)
    return p


def lonlat(x, y):
    from pyproj import Transformer
    t = Transformer.from_crs("EPSG:2154", "EPSG:4326", always_xy=True)
    return t.transform(x, y)


def s2_window(month, year):
    """WP9's rule: the flight month +- 1, as (start, end) dates; end exclusive."""
    a = pd.Timestamp(year=year, month=month, day=1) - pd.DateOffset(months=1)
    b = pd.Timestamp(year=year, month=month, day=1) + pd.DateOffset(months=2)
    return a, b


def select_rois(p, cfg):
    """rois_per_domain ROIs per departement (seed), each with up to tiles_per_roi patches."""
    f = cfg["flair"]
    rng = np.random.default_rng(f["seed"])
    out = []
    for dom, q in sorted(p.groupby("domain")):
        sizes = q.groupby("roi").size()
        ok = sorted(sizes[sizes >= f["min_roi_patches"]].index)
        pick = sorted(rng.choice(ok, min(f["rois_per_domain"], len(ok)), replace=False)) if ok else []
        for roi in pick:
            r = q[q["roi"] == roi].sort_values(["patch_row", "patch_col"])
            if len(r) > f["tiles_per_roi"]:
                r = r.iloc[np.sort(rng.choice(len(r), f["tiles_per_roi"], replace=False))]
            out.append(dict(name=f"{dom}_{roi}", domain=dom, site=dom, dept=dom.split("-")[0], roi=roi,
                            year=int(r["year"].iloc[0]),
                            roi_bounds=[float(r["ROI_xmin"].iloc[0]), float(r["ROI_ymin"].iloc[0]),
                                        float(r["ROI_xmax"].iloc[0]), float(r["ROI_ymax"].iloc[0])],
                            n_roi_patches=int(sizes[roi]), split_flairhub=r["split_flairhub"].mode().iloc[0],
                            dates=sorted(r["date"].unique().tolist()),
                            patches=[dict(id=pid, row=int(a), col=int(b), xmin=float(x), ymax=float(y))
                                     for pid, a, b, x, y in zip(r["patch_id"], r["patch_row"], r["patch_col"],
                                                                r["patch_xmin"], r["patch_ymax"])]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config")
    ap.add_argument("--fetch", action="store_true", help="pull the metadata GeoPackages first")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.fetch:
        fetch(cfg)
    p = patches(cfg)
    data = Path(cfg["data_dir"])
    data.mkdir(parents=True, exist_ok=True)

    # per departement summary and site entries
    cls = [f"label-cosia_{i}" for i in range(19)]
    rows, sites = [], {}
    for dom, q in sorted(p.groupby("domain")):
        dept, year = dom.split("-")[0], int(dom.split("-")[1])
        cx, cy = (q["patch_xmin"].mean() + q["patch_xmax"].mean()) / 2, (q["patch_ymin"].mean() + q["patch_ymax"].mean()) / 2
        lon, lat = lonlat(cx, cy)
        month = int(q["month"].mode().iloc[0])
        tot = q[cls].sum()
        rows.append(dict(domain=dom, dept=dept, year=year,
                         flight_years=";".join(sorted(q["date"].str[:4].unique())),
                         flight_months=";".join(str(m) for m in sorted(q["month"].unique())),
                         main_month=month, n_rois=q["roi"].nunique(), n_patches=len(q),
                         area_km2=round(len(q) * 0.1024 ** 2, 2), lon=round(lon, 4), lat=round(lat, 4),
                         utm_epsg=utm_epsg(lon, lat), split_flairhub=q["split_flairhub"].mode().iloc[0],
                         **{f"share_{i}": round(tot[c] / tot.sum(), 4) for i, c in enumerate(cls)}))
        a0, b0 = s2_window(month, year)
        off = month + 6 if month <= 6 else month - 6
        a1, b1 = s2_window(off, year)
        sites[dom] = dict(dept=dept, year=year, crs="EPSG:2154", lon=round(lon, 4), lat=round(lat, 4),
                           utm_epsg=utm_epsg(lon, lat), month=month,
                           s2_flight=[a0.strftime("%Y-%m-%d"), b0.strftime("%Y-%m-%d")],
                           s2_offseason=[a1.strftime("%Y-%m-%d"), b1.strftime("%Y-%m-%d")],
                           years=sorted({year + d for d in [0] + cfg["year_offsets"] if 2017 <= year + d <= 2025}))
    (data / "sites.json").write_text(json.dumps(sites, indent=1))
    out = Path(cfg["results_dir"]) / "flair_hub_domains.csv"
    if out.exists():
        print(f"{out} exists, not rewritten")
    else:
        pd.DataFrame(rows).to_csv(new_csv(out), index=False)
    sel = select_rois(p, cfg)
    (data / "selection.json").write_text(json.dumps(sel, indent=1))
    print(f"{len(rows)} departements, {p['roi'].nunique()} ROI names, {len(p)} patches; "
          f"selected {len(sel)} ROIs, {sum(len(s['patches']) for s in sel)} patches")


if __name__ == "__main__":
    main()
