"""Other global products on the same drone cells: GMW v4.0 (10 m, 2020) and the annual 30 m
fractional canopy cover of Zhang et al. (2026), beside GMW v3, the training label, the embedding
maps and a Sentinel-2 NDVI rule.

    python -m drone_val.products fetch     # Zenodo tiles -> data/products/ (only the tiles needed)
    python -m drone_val.products score     # results/products/*.csv (aggregate metrics only)
    python -m drone_val.products report > results/products/tables.md

Sources (both CC BY 4.0, read from Zenodo with HTTP range requests, so only the 1 degree tiles
over the sites are downloaded):
  GMW v4.0    Bunting et al. (2024), doi:10.5281/zenodo.12756047, version 4.0.19, 2020 only,
              Sentinel-2, 0.0001 degree (about 10 m) tiles in EPSG:4326, 1 = mangrove
  FCC         Zhang et al. (2026), CGMD-AFCC30, doi:10.5281/zenodo.18732598 (2012-2023),
              Landsat, 0.00027 degree (30 m) tiles in EPSG:4326, canopy cover in percent

Grid. The drone cells are on the embeddings' UTM 10 m grid; both products are in geographic
coordinates. Nothing is resampled or averaged: each 10 m cell takes the value of the product
pixel that contains the cell's centre (nearest neighbour), which is also how Earth Engine put the
25 m GMW v3 on this grid in fetch_ee.py. A 30 m canopy pixel therefore answers for about nine
cells. `shift` rows in the output move the product by whole cells as a registration check.

Only tile names (1 degree) and byte ranges go to Zenodo. Outputs under data/ are gitignored.
"""
import argparse
import datetime
import io
import json
import math
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .common import HERE, SUMMARY_COLUMNS, THRESHOLDS, binary_metrics, load_config

ZENODO = "https://zenodo.org/api/records/{record}/files/{file}/content"
GMW4 = dict(record="12756047", file="gmw_mng_2020_v4019_gtiff.zip", year=2020,
            doi="10.5281/zenodo.12756047", version="4.0.19", licence="CC-BY-4.0")
FCC = dict(record="18732598", file="CGMD_AFCC30_{year}.zip", doi="10.5281/zenodo.18732598",
           licence="CC-BY-4.0")
NODATA = 255
PAD = 3   # cells of margin kept around each chunk window for the shift check


# ------------------------------------------------------------------ download
class HttpFile(io.RawIOBase):
    """Read-only seekable view of a URL through HTTP range requests."""

    def __init__(self, url):
        self.url, self.pos, self.fetched = url, 0, 0
        with self._get(0, 0) as r:
            self.size = int(r.headers["Content-Range"].split("/")[1])

    def _get(self, a, b):
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={a}-{b}",
                                                        "User-Agent": "research-client"})
        return urllib.request.urlopen(req, timeout=120)

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def readinto(self, b):
        if self.pos >= self.size or not len(b):
            return 0
        with self._get(self.pos, min(self.pos + len(b), self.size) - 1) as r:
            d = r.read()
        b[:len(d)] = d
        self.pos += len(d)
        self.fetched += len(d)
        return len(d)


def degree_cells(lon0, lat0, lon1, lat1):
    """(lon, lat) of the south-west corner of every 1 degree cell a lon/lat box touches."""
    return [(x, y) for x in range(math.floor(lon0), math.floor(lon1) + 1)
            for y in range(math.floor(lat0), math.floor(lat1) + 1)]


def gmw_name(lon, lat):
    """GMW v4 tile whose south-west corner is (lon, lat): tiles are named by their NORTH-west corner."""
    n = lat + 1
    return f"GMW_{'N' if n >= 0 else 'S'}{abs(n):02d}{'E' if lon >= 0 else 'W'}{abs(lon):03d}_v4019_mng.tif"


def fcc_name(year, lon, lat):
    """CGMD-AFCC30 tile, named by its south-west corner."""
    return f"FCC_{year}_{'E' if lon >= 0 else 'W'}{abs(lon)}_{'N' if lat >= 0 else 'S'}{abs(lat)}.tif"


def fetch_members(url, names, out_dir):
    """Extract the zip members whose base name is in `names` into out_dir (flat). Members that do
    not exist are skipped: a product has no tile where it maps nothing. Returns names present."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [n for n in names if not (out_dir / n).exists()]
    have = [n for n in names if (out_dir / n).exists()]
    if not todo:
        return have
    f = HttpFile(url)
    with zipfile.ZipFile(io.BufferedReader(f, 4 << 20)) as z:
        by_base = {Path(i.filename).name: i for i in z.infolist()}
        for n in todo:
            if n in by_base:
                tmp = out_dir / (n + ".part")
                tmp.write_bytes(z.read(by_base[n]))
                tmp.replace(out_dir / n)
                have.append(n)
    print(f"{url.split('/')[-2]}: {len(have)}/{len(names)} tiles present, "
          f"{f.fetched / 1e6:.1f} of {f.size / 1e6:.0f} MB read", flush=True)
    return have


# ------------------------------------------------------------------ sampling
def cell_centres(x0, y1, w, h, cell=10.0):
    """UTM coordinates of the cell centres of a north-up window, as [h, w] arrays."""
    xs = x0 + (np.arange(w) + 0.5) * cell
    ys = y1 - (np.arange(h) + 0.5) * cell
    return np.meshgrid(xs, ys)


def sample_nearest(tiles, crs, x0, y1, w, h, cell=10.0, fill=NODATA):
    """Value of the product pixel containing each cell centre. tiles: raster paths in one CRS.
    Cells no tile covers, and the tiles' own nodata, get `fill`."""
    import rasterio
    from rasterio.warp import transform
    X, Y = cell_centres(x0, y1, w, h, cell)
    out = np.full(X.shape, fill, np.uint8)
    for path in tiles:
        with rasterio.open(path) as ds:
            px, py = transform(crs, ds.crs, X.ravel(), Y.ravel())
            inv, px, py = ~ds.transform, np.asarray(px), np.asarray(py)
            col, row = inv.a * px + inv.b * py + inv.c, inv.d * px + inv.e * py + inv.f
            col, row = np.floor(col).astype(int), np.floor(row).astype(int)
            ok = (col >= 0) & (col < ds.width) & (row >= 0) & (row < ds.height)
            if not ok.any():
                continue
            r0, r1, c0, c1 = row[ok].min(), row[ok].max() + 1, col[ok].min(), col[ok].max() + 1
            a = ds.read(1, window=((r0, r1), (c0, c1)))
            v = a[row[ok] - r0, col[ok] - c0].astype(np.int64)
            if ds.nodata is not None:
                v[v == ds.nodata] = fill
            out.ravel()[np.flatnonzero(ok)] = np.clip(v, 0, 255)
    return out


def lonlat_box(crs, x0, y1, w, h, cell=10.0):
    from rasterio.warp import transform_bounds
    return transform_bounds(crs, "EPSG:4326", x0, y1 - h * cell, x0 + w * cell, y1)


def fetch(cfg, data_dir):
    """Download the tiles over every chunk window and sample them onto the padded cell grid:
    data/products/<site>/<chunk>.npz with gmw4_2020 (0/1) and fcc<year> (percent, 255 = none)."""
    data_dir = Path(data_dir)
    tiles_dir = data_dir / "products" / "tiles"
    jobs, want = [], {}
    for site, s in cfg["sites"].items():
        years = sorted({s["year"], cfg["label_year"]})
        for f in sorted((data_dir / "agg" / site).glob("*.npz")):
            agg = np.load(f)
            h, w = agg["n_px"].shape
            win = (float(agg["x0"]) - PAD * 10.0, float(agg["y1"]) + PAD * 10.0, w + 2 * PAD, h + 2 * PAD)
            cells = degree_cells(*lonlat_box(s["crs"], *win))
            jobs.append((site, f.stem, s["crs"], win, cells, years))
            want.setdefault(("gmw4", 2020), set()).update(gmw_name(*c) for c in cells)
            for y in years:
                want.setdefault(("fcc", y), set()).update(fcc_name(y, *c) for c in cells)
    have, sources = {}, []
    for (prod, y), names in sorted(want.items()):
        spec = GMW4 if prod == "gmw4" else FCC
        url = ZENODO.format(record=spec["record"], file=spec["file"].format(year=y))
        got = fetch_members(url, sorted(names), tiles_dir / f"{prod}_{y}")
        have[(prod, y)] = set(got)
        sources.append(dict(product=prod, year=y, doi=spec["doi"], file=spec["file"].format(year=y),
                            licence=spec["licence"], tiles=sorted(got)))
    for site, stem, crs, win, cells, years in jobs:
        out = {}
        t = [tiles_dir / "gmw4_2020" / n for n in map(lambda c: gmw_name(*c), cells)
             if n in have[("gmw4", 2020)]]
        g = sample_nearest(t, crs, *win, fill=0)       # no tile = nothing mapped there
        out["gmw4_2020"] = (g == 1).astype(np.uint8)
        for y in years:
            t = [tiles_dir / f"fcc_{y}" / fcc_name(y, *c) for c in cells if fcc_name(y, *c) in have[("fcc", y)]]
            out[f"fcc{y}"] = sample_nearest(t, crs, *win, fill=NODATA)
        dst = data_dir / "products" / site / f"{stem}.npz"
        dst.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dst, pad=PAD, **out)
    return sources


# ------------------------------------------------------------------ scoring
def cell_values(data_dir, site, d, key, pad=PAD):
    """Product layer `key` at the scored cells of score.load_site's dict d."""
    out = np.zeros(len(d["x"]), np.uint8)
    for stem in np.unique(d["chunk"]):
        agg = np.load(Path(data_dir) / "agg" / site / f"{stem}.npz")
        a = np.load(Path(data_dir) / "products" / site / f"{stem}.npz")[key]
        m = d["chunk"] == stem
        col = np.rint((d["x"][m] - float(agg["x0"])) / 10.0).astype(int) + pad
        row = np.rint((float(agg["y1"]) - d["y"][m]) / 10.0).astype(int) + pad
        out[m] = a[row, col]
    return out


def flight_year_ndvi(s2_dir, site, d, year, min_months=6):
    """Mean Sentinel-2 NDVI of the flight year per scored cell, from WP8's cache (one row per cell
    of the chunk window, row-major; NDVI * 10000, -32768 = none). NaN under min_months months."""
    out = np.full(len(d["x"]), np.nan)
    for stem in np.unique(d["chunk"]):
        p = Path(s2_dir) / site / stem
        pts = pd.read_parquet(p / "points.parquet", columns=["x", "y"])
        v = np.load(p / f"s2_{year}.npz")["v"]
        ndvi = v[..., 0].astype(np.float64) / 10000
        ndvi[(v[..., 0] == -32768) | (v[..., 3] <= 0)] = np.nan
        n = np.isfinite(ndvi).sum(1)
        mean = np.where(n >= min_months, np.nansum(ndvi, 1) / np.maximum(n, 1), np.nan)
        key = {(int(x // 10), int(y // 10)): i for i, (x, y) in enumerate(zip(pts.x, pts.y))}
        m = np.flatnonzero(d["chunk"] == stem)
        # d's x, y are the cell's west and north edges; index by the cell's centre
        idx = [key[(int((x + 5) // 10), int((y - 5) // 10))] for x, y in zip(d["x"][m], d["y"][m])]
        out[m] = mean[idx]
    return out


def score_candidates(cands, canopy, cells, fcc=None):
    """Rows of metrics. cands: {name: (seed or None, bool [N])}-like list of (name, seed, pred);
    canopy: drone mangrove fraction [N]; cells: {name: bool [N]}; fcc: {name: fraction [N]}."""
    rows = []
    for cname, m in cells.items():
        if not m.any():
            continue
        for name, seed, pred in cands:
            for t in THRESHOLDS:
                b = binary_metrics(canopy[m] >= t, pred[m])
                rows.append(dict(cells=cname, product=name, seed=seed, threshold=t, **b,
                                 mapped_share=float(pred[m].mean()),
                                 mean_canopy=float(canopy[m].mean()),
                                 mae=float(np.abs(pred[m] - canopy[m]).mean()),
                                 bias=float(pred[m].mean() - canopy[m].mean())))
        for name, f in (fcc or {}).items():
            rows.append(dict(cells=cname, product=name, seed=None, threshold=np.nan, n=int(m.sum()),
                             mean_canopy=float(canopy[m].mean()),
                             mae=float(np.abs(f[m] - canopy[m]).mean()),
                             bias=float(f[m].mean() - canopy[m].mean())))
    return rows


def extent_rows(cands, canopy, ref, m, t=0.5):
    """Each product against the canopy target and against reference extents, on cells m.
    ref: {name: (pred bool [N], defined bool [N])}."""
    rows = []
    truth = canopy >= t
    for name, seed, pred in cands:
        r = dict(product=name, seed=seed, n=int(m.sum()),
                 iou_vs_canopy=binary_metrics(truth[m], pred[m])["iou"],
                 mangrove_canopy_under=int((pred & ~truth & m).sum()),
                 canopy_not_mangrove=int((~pred & truth & m).sum()))
        for rname, (rp, rd) in ref.items():
            k = m & rd
            r[f"iou_vs_{rname}"] = binary_metrics(rp[k], pred[k])["iou"] if name != rname else np.nan
        rows.append(r)
    return rows


def shift_rows(pieces, layer, name, max_shift=1, t=0.5):
    """Mangrove IoU with the product moved by (dx, dy) whole cells. layer: {chunk: padded bool}."""
    rows = []
    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            tp = un = 0
            for pc in pieces:
                h, w = pc["keep"].shape
                p = layer[pc["chunk"]][PAD + dy:PAD + dy + h, PAD + dx:PAD + dx + w]
                truth = np.nan_to_num(pc["frac"][1]) >= t
                tp += (p & truth & pc["keep"]).sum()
                un += ((p | truth) & pc["keep"]).sum()
            rows.append(dict(product=name, dx_cells=dx, dy_cells=dy, mangrove_iou=float(tp / max(un, 1))))
    return rows


def site_candidates(d, s, label_year, layers, models, ndvi=None, ndvi_threshold=None):
    """Every map as (name, seed, bool [N]), the cells every one of them is defined on, the label's
    own defined cells, and the continuous canopy estimates. layers: {key: uint8 [N]}."""
    from .score import IGNORE, model_proba
    n = len(d["x"])

    def is_mangrove(b, X):            # the argmax class is mangrove (as score.predict; any class ids)
        return np.asarray(b["classes"])[model_proba(b["model"], X).argmax(1)] == 1

    gmw3 = d["aux"][f"gmw{label_year}"] > 0
    gmw4 = layers["gmw4_2020"] == 1
    lab = d["aux"][f"class{label_year}"].astype(int)
    cands = [(f"gmw_v3_{label_year}", None, gmw3), ("gmw_v4_2020", None, gmw4),
             (f"labels_{label_year}", None, lab == 1)]
    ok = np.ones(n, bool)
    emb = {}
    for (split, name, seed), b in sorted(models.items()):
        if not name.startswith("logreg") or split not in (f"holdout_{s['holdout']}", "pooled"):
            continue                # logreg, or logreg_<tag> for a refit on other labels
        kind = "pooled" if split == "pooled" else "heldout"
        emb[(f"{name}_{kind}", seed)] = is_mangrove(b, d["emb"][s["year"]])
        cands.append((f"alphaearth_{name}_{kind}", seed, emb[(f"{name}_{kind}", seed)]))
    if ndvi is not None:
        ok &= np.isfinite(ndvi)
        green = np.nan_to_num(ndvi, nan=-1.0) >= ndvi_threshold
        cands += [("s2_ndvi_rule", None, green), (f"gmw_v3_{label_year}_and_ndvi", None, gmw3 & green),
                  ("gmw_v4_2020_and_ndvi", None, gmw4 & green)]
        cands += [(f"alphaearth_{k}_and_ndvi", seed, p & green) for (k, seed), p in sorted(emb.items())]
    fcc = {}
    for y in sorted({s["year"], label_year}):
        v = layers.get(f"fcc{y}")
        if v is None or (v == NODATA).all():
            continue
        ok &= v != NODATA
        f = np.where(v == NODATA, 0, v) / 100.0
        tag = f"fcc_{y}"
        cands += [(f"{tag}_ge50", None, f >= 0.5), (f"{tag}_ge50_in_gmw_v4", None, (f >= 0.5) & gmw4)]
        fcc[tag] = f
        fcc[f"{tag}_in_gmw_v4"] = np.where(gmw4, f, 0.0)
    return cands, ok, lab != IGNORE, fcc


def run(cfg, data_dir, results_dir, models=None, s2_dir=None, ndvi_thresholds=None, write=True,
        model_dirs=("models",)):
    """Score every product on the same cells. models as in score.run (default: the logreg bundles
    in data/<model_dirs>; a bundle named logreg_<tag> is scored as its own row)."""
    from . import score as S
    data_dir, results_dir = Path(data_dir), Path(results_dir)
    if models is None:
        import joblib
        models = {}
        for f in [f for m in model_dirs for f in sorted((data_dir / m).glob("*logreg*.joblib"))]:
            b = joblib.load(f)
            models[(f"holdout_{b['holdout']}" if b["holdout"] else "pooled", b["name"], b["seed"])] = b
    thr = json.load(open(ndvi_thresholds))["per_site"] if s2_dir and ndvi_thresholds else {}
    ly = cfg["label_year"]
    detail, extent, shift = [], [], []
    for site, s in cfg["sites"].items():
        if not (data_dir / "products" / site).exists():
            continue
        d = S.load_site(data_dir, site, cfg)
        keys = np.load(next((data_dir / "products" / site).glob("*.npz"))).files
        layers = {k: cell_values(data_dir, site, d, k) for k in keys if k != "pad"}
        ndvi = flight_year_ndvi(s2_dir, site, d, s["year"]) if site in thr else None
        cands, ok, lab_ok, fcc = site_candidates(d, s, ly, layers, models, ndvi,
                                                 thr.get(site, {}).get("transfer"))
        ref = np.stack([S.predict(models[S.REFERENCE], d["emb"][y])[0] == 1 for y in s["stable_years"]])
        cells = dict(all=ok, stable=ok & (ref.min(0) == ref.max(0)), label_defined=ok & lab_ok)
        canopy = d["frac"][:, 1]
        lab_name = f"labels_{ly}"
        for r in score_candidates(cands, canopy, cells, fcc):
            if r["product"] == lab_name and r["cells"] != "label_defined":
                continue        # the label is undefined on some cells; scored on its own set only
            detail.append(dict(site=site, **r))
        refs = {c[0]: (c[2], np.ones(len(ok), bool)) for c in cands if c[0] in (f"gmw_v3_{ly}", "gmw_v4_2020")}
        refs[lab_name] = (next(c[2] for c in cands if c[0] == lab_name), lab_ok)
        extent += [dict(site=site, **r) for r in extent_rows(
            [c for c in cands if c[0] != lab_name], canopy, refs, cells["all"])]
        for key, name in (("gmw4_2020", "gmw_v4_2020"),):
            layer = {pc["chunk"]: np.load(data_dir / "products" / site / f"{pc['chunk']}.npz")[key] == 1
                     for pc in d["pieces"]}
            shift += [dict(site=site, **r) for r in shift_rows(d["pieces"], layer, name)]
    detail = pd.DataFrame(detail)
    num = ["iou", "precision", "recall", "balanced_accuracy", "mapped_share", "mae", "bias"]
    g = detail.groupby(["site", "cells", "product", "threshold"], dropna=False, sort=False)
    scores = g[num].mean().join(g["iou"].std().rename("iou_sd")).join(
        g[["n", "n_pos", "mean_canopy"]].first()).join(g.size().rename("n_seeds")).reset_index()
    ext = pd.DataFrame(extent)
    ext = ext.groupby(["site", "product"], sort=False).mean(numeric_only=True).drop(columns="seed").reset_index()
    out = dict(product_detail=detail, product_scores=scores, extent_agreement=ext,
               shift_check=pd.DataFrame(shift), summary=to_summary(detail, S.git_commit()))
    if write:
        results_dir.mkdir(parents=True, exist_ok=True)
        for k, df in out.items():
            path = results_dir / f"{k}.csv"
            if path.exists() and not path.parent.name.startswith("products"):
                raise SystemExit(f"{path} exists: results go in their own folder, never over a package CSV")
            df.to_csv(path, index=False, float_format="%.4f")
    return out


FEATURES = [("alphaearth", "alphaearth"), ("gmw_v3", "gmw_v3_25m"),
            ("gmw_v4", "gmw_v4_10m"), ("fcc", "cgmd_afcc30"),
            ("labels", "global_products"), ("s2_ndvi", "sentinel2_ndvi")]


def to_summary(detail, commit):
    """Team-format rows: threshold 0.5, every cell set (named in the notes column)."""
    date = datetime.date.today().isoformat()
    rows = []
    d = detail[(detail.threshold == 0.5)]
    for r in d.itertuples():
        feat = next(v for k, v in FEATURES if r.product.startswith(k))
        if r.product.endswith("_and_ndvi"):
            feat += "+sentinel2_ndvi"
        if "_in_gmw_v4" in r.product:
            feat += "+gmw_v4_10m"
        split = ("pooled" if "pooled" in r.product else "holdout" if "heldout" in r.product else "none")
        base = dict(package="wp3_drone", model=r.product, features=feat, split=split, region=r.site,
                    seed="" if pd.isna(r.seed) else int(r.seed), n_labels=r.n, commit=commit, date=date,
                    notes=f"cells={r.cells}; truth=drone canopy fraction>=0.5; n_pos={r.n_pos}; no training")
        for metric, v in (("mangrove_iou", r.iou), ("mangrove_precision", r.precision),
                          ("mangrove_recall", r.recall), ("balanced_accuracy", r.balanced_accuracy)):
            rows.append(dict(base, metric=metric, value=v))
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


# ------------------------------------------------------------------ report
LABELS = [("gmw_v3_2020", "GMW v3.0 2020 extent (25 m)"), ("gmw_v4_2020", "GMW v4.0 2020 extent (10 m)"),
          ("labels_2020", "2020 training label (GMW v3 and other products)"),
          ("alphaearth_logreg_heldout", "AlphaEarth logreg, region held out"),
          ("alphaearth_logreg_pooled", "AlphaEarth logreg, pooled"),
          ("s2_ndvi_rule", "Sentinel-2 NDVI rule alone"),
          ("gmw_v3_2020_and_ndvi", "GMW v3.0 and NDVI rule"), ("gmw_v4_2020_and_ndvi", "GMW v4.0 and NDVI rule"),
          ("alphaearth_logreg_heldout_and_ndvi", "AlphaEarth logreg held out and NDVI rule"),
          ("alphaearth_logreg_pooled_and_ndvi", "AlphaEarth logreg pooled and NDVI rule"),
          ("alphaearth_logreg_v4labels_heldout", "AlphaEarth logreg on GMW v4.0 labels, region held out"),
          ("alphaearth_logreg_v4labels_pooled", "AlphaEarth logreg on GMW v4.0 labels, pooled"),
          ("alphaearth_logreg_v4labels_heldout_and_ndvi", "AlphaEarth logreg on GMW v4.0 labels held out and NDVI rule"),
          ("alphaearth_logreg_v4labels_pooled_and_ndvi", "AlphaEarth logreg on GMW v4.0 labels pooled and NDVI rule"),
          ("alphaearth_logreg_v4nlabels_heldout", "AlphaEarth logreg on GMW v4.0 labels (v3-only kept as not mangrove), region held out"),
          ("alphaearth_logreg_v4nlabels_pooled", "AlphaEarth logreg on GMW v4.0 labels (v3-only kept as not mangrove), pooled"),
          ("alphaearth_logreg_v4nlabels_heldout_and_ndvi", "AlphaEarth logreg on GMW v4.0 labels (v3-only kept) held out and NDVI rule"),
          ("alphaearth_logreg_v4nlabels_pooled_and_ndvi", "AlphaEarth logreg on GMW v4.0 labels (v3-only kept) pooled and NDVI rule")]
SITES = {"jamaica": "Jamaica", "la_paz": "La Paz", "puerto_san_carlos": "Puerto San Carlos"}


def label_of(p):
    d = dict(LABELS)
    if p in d:
        return d[p]
    if p.startswith("fcc_"):
        y = p.split("_")[1]
        return f"Canopy cover {y} (30 m) >= 50%" + (" inside GMW v4.0" if p.endswith("in_gmw_v4") else "")
    return p


def report(results_dir):
    res = Path(results_dir)
    sc = pd.read_csv(res / "product_scores.csv")
    ext = pd.read_csv(res / "extent_agreement.csv")
    sh = pd.read_csv(res / "shift_check.csv")
    sites = {s: SITES.get(s, s) for s in list(SITES) + list(sc.site.unique()) if s in set(sc.site)}
    order = [k for k, _ in LABELS] + sorted(p for p in sc["product"].unique() if p.startswith("fcc_") and "ge50" in p)
    out = ["# Global products on the drone cells", "",
           "Generated by `python -m drone_val.products report`. Truth: drone mangrove canopy fraction "
           "of the 10 m cell. Embedding rows are the mean over seeds 0-2.", ""]
    f3 = lambda v: "" if pd.isna(v) else f"{v:.3f}"
    for cells, title in (("all", "All fully covered cells, the same cells for every row"),
                         ("stable", "Cells the reference map calls unchanged (`stable`), the same cells for every row"),
                         ("label_defined", "Cells where the 2020 training label is defined")):
        out += [f"## {title} (canopy >= 0.5)", "",
                "| site | map | IoU | precision | recall | balanced accuracy | share mapped | cells | canopy cells |",
                "|---|---|---|---|---|---|---|---|---|"]
        t = sc[(sc.cells == cells) & (sc.threshold == 0.5)]
        for site, sname in sites.items():
            for p in order:
                r = t[(t.site == site) & (t["product"] == p)]
                if r.empty:
                    continue
                r = r.iloc[0]
                iou = f3(r.iou) + (f" ± {r.iou_sd:.3f}" if r.n_seeds > 1 else "")
                out.append(f"| {sname} | {label_of(p)} | {iou} | {f3(r.precision)} | {f3(r.recall)} | "
                           f"{f3(r.balanced_accuracy)} | {f3(r.mapped_share)} | {int(r.n):,} | {int(r.n_pos):,} |")
        out.append("")
    out += ["## Mangrove IoU by drone fraction threshold (all cells)", "",
            "| site | map | 0.3 | 0.5 | 0.7 |", "|---|---|---|---|---|"]
    t = sc[sc.cells == "all"]
    for site, sname in sites.items():
        for p in order:
            r = t[(t.site == site) & (t["product"] == p)].set_index("threshold")
            if len(r):
                out.append(f"| {sname} | {label_of(p)} | " + " | ".join(f3(r.iou.get(x, np.nan)) for x in THRESHOLDS) + " |")
    out += ["", "## Extent against canopy, and extent against extent (all cells, canopy >= 0.5)", "",
            "| site | map | IoU vs canopy | IoU vs GMW v3.0 2020 | IoU vs GMW v4.0 2020 | IoU vs 2020 training label | mapped, canopy < 0.5 | canopy >= 0.5, not mapped |",
            "|---|---|---|---|---|---|---|---|"]
    for site, sname in sites.items():
        for p in order:
            r = ext[(ext.site == site) & (ext["product"] == p)]
            if len(r):
                r = r.iloc[0]
                out.append(f"| {sname} | {label_of(p)} | {f3(r.iou_vs_canopy)} | {f3(r.get('iou_vs_gmw_v3_2020'))} | {f3(r.get('iou_vs_gmw_v4_2020'))} | "
                           f"{f3(r.get('iou_vs_labels_2020'))} | {r.mangrove_canopy_under:,.0f} | {r.canopy_not_mangrove:,.0f} |")
    fr = sc[sc.threshold.isna() & (sc.cells == "all")]
    if len(fr):
        out += ["", "## Canopy-fraction error (all cells)", "",
                "| site | estimate | MAE | bias | mean drone canopy |", "|---|---|---|---|---|"]
        hard = sc[(sc.cells == "all") & (sc.threshold == 0.5) & sc["product"].isin(["gmw_v3_2020", "gmw_v4_2020"])]
        for site, sname in sites.items():
            for r in hard[hard.site == site].itertuples():
                out.append(f"| {sname} | {label_of(r.product)} as 0/1 | {r.mae:.3f} | {r.bias:+.3f} | {r.mean_canopy:.3f} |")
            for r in fr[fr.site == site].itertuples():
                y = r.product.split("_")[1]
                nm = f"Canopy cover {y} (30 m)" + (", zero outside GMW v4.0" if "in_gmw" in r.product else "")
                out.append(f"| {sname} | {nm} | {r.mae:.3f} | {r.bias:+.3f} | {r.mean_canopy:.3f} |")
    out += ["", "## Registration check: GMW v4.0 moved by whole cells (IoU, canopy >= 0.5)", "",
            "| site | no shift | best shift | best (dx, dy) cells |", "|---|---|---|---|"]
    for site, sname in sites.items():
        t = sh[sh.site == site]
        if len(t):
            b = t.loc[t.mangrove_iou.idxmax()]
            z = t[(t.dx_cells == 0) & (t.dy_cells == 0)].mangrove_iou.iloc[0]
            out.append(f"| {sname} | {z:.3f} | {b.mangrove_iou:.3f} | ({int(b.dx_cells)}, {int(b.dy_cells)}) |")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=["fetch", "score", "report"])
    ap.add_argument("--config")
    ap.add_argument("--data-dir")
    ap.add_argument("--results-dir")
    ap.add_argument("--s2-dir", help="WP8's per-cell Sentinel-2 cache (data/drone); 'none' to skip the NDVI rows")
    ap.add_argument("--ndvi-thresholds", help="WP8's results/drone_threshold.json")
    ap.add_argument("--model-dirs", nargs="*", default=["models"], help="folders under data/ holding logreg bundles")
    a = ap.parse_args()
    cfg = load_config(a.config)
    data = Path(a.data_dir or HERE / cfg["data_dir"])
    res = Path(a.results_dir or HERE / cfg["results_dir"] / "products")
    pc = cfg.get("products", {})
    if a.step == "fetch":
        src = fetch(cfg, data)
        res.mkdir(parents=True, exist_ok=True)
        json.dump(src, open(res / "sources.json", "w"), indent=1)
    elif a.step == "score":
        s2 = a.s2_dir or pc.get("s2_dir")
        s2 = None if s2 in (None, "none") or not Path(s2).exists() else s2
        out = run(cfg, data, res, s2_dir=s2, ndvi_thresholds=a.ndvi_thresholds or pc.get("ndvi_thresholds"),
                  model_dirs=a.model_dirs)
        t = out["product_scores"]
        with pd.option_context("display.width", 250, "display.max_rows", 500):
            print(t[(t.threshold == 0.5)][["site", "cells", "product", "iou", "iou_sd", "precision",
                                           "recall", "balanced_accuracy", "n", "n_pos"]].round(3).to_string(index=False))
    else:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stdout.write(report(res))


if __name__ == "__main__":
    main()
