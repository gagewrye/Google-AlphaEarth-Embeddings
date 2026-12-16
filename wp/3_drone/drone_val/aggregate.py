"""Step 2: aggregate 0.1 m drone labels to fractional cover on the embedding's UTM 10 m grid.

The AlphaEarth annual embeddings are stored in UTM with pixel edges on multiples of 10 m, and
the drone chunks are in the same UTM zone, so no reprojection is needed: every drone pixel is
assigned to the 10 m cell that contains its centre and classes are counted per cell.

Per chunk it writes data/agg/<site>/<chunk>.npz (private, gitignored):
  counts  uint32 [9, H, W]   drone pixels per class value 0..8 (0 = unlabelled)
  narrow  uint32 [H, W]      road pixels (class 7) that lie on road narrower than narrow_road_m
  n_px    uint32 [H, W]      drone pixels that fall in the cell
  x0, y1  west and north edge of the window (m), crs, cell_m, full_px (pixels in a whole cell)
A cell is "fully covered" when it holds full_px drone pixels and none is unlabelled.

    python -m drone_val.aggregate [--labels-dir DIR]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .common import HERE, N_DRONE, load_config

ROAD = 7


def cell_index(origin, res, n, cell):
    """Cell number of each of n pixel centres along one axis (pixel i centre = origin + (i+.5)*res;
    res is negative for the y axis of a north-up raster)."""
    return np.floor((origin + (np.arange(n) + 0.5) * res) / cell).astype(np.int64)


def _reduce(a, starts, axis):
    return np.add.reduceat(a, starts, axis=axis, dtype=np.uint32)


def block_counts(mask, row_starts, col_starts):
    """Number of True pixels per (row group, col group)."""
    return _reduce(_reduce(mask, row_starts, 0), col_starts, 1)


def narrow_road_mask(road, res, narrow_m, work_res=0.5):
    """Road pixels on road narrower than narrow_m. Width is measured by a morphological opening
    with a disc of diameter narrow_m on a work_res copy of the mask: what the disc cannot enter
    is narrow."""
    from scipy import ndimage as ndi
    f = max(1, int(round(work_res / res)))
    h, w = road.shape
    hh, ww = -(-h // f), -(-w // f)
    pad = np.zeros((hh * f, ww * f), bool)
    pad[:h, :w] = road
    small = pad.reshape(hh, f, ww, f).mean((1, 3)) >= 0.5
    if not small.any():
        return np.zeros_like(road)
    r = narrow_m / 2 / (res * f)
    core = ndi.distance_transform_edt(small) >= r            # centres a disc fits at
    wide = small & (ndi.distance_transform_edt(~core) <= r) if core.any() else np.zeros_like(small)
    narrow = small & ~wide
    return np.repeat(np.repeat(narrow, f, 0), f, 1)[:h, :w] & road


def aggregate_array(labels, x_west, y_north, res, cell=10.0, narrow_m=10.0):
    """labels uint8 [h, w] north-up, upper-left corner (x_west, y_north), square pixels of `res`.
    Returns dict(counts, narrow, n_px, x0, y1, full_px) on the cell grid (edges on multiples of
    `cell`), rows north to south."""
    h, w = labels.shape
    cx = cell_index(x_west, res, w, cell)
    cy = cell_index(y_north, -res, h, cell)      # decreasing down the rows
    col_starts = np.flatnonzero(np.r_[True, np.diff(cx) != 0])
    row_starts = np.flatnonzero(np.r_[True, np.diff(cy) != 0])
    counts = np.stack([block_counts(labels == v, row_starts, col_starts) for v in range(N_DRONE)])
    other = block_counts(labels >= N_DRONE, row_starts, col_starts)
    if other.any():
        raise ValueError("label values outside 0..8")
    road = labels == ROAD
    narrow = (block_counts(narrow_road_mask(road, res, narrow_m), row_starts, col_starts)
              if road.any() else np.zeros(counts.shape[1:], np.uint32))
    return dict(counts=counts, narrow=narrow, n_px=counts.sum(0, dtype=np.uint32),
                x0=float(cx[0] * cell), y1=float((cy[0] + 1) * cell),
                full_px=int(round(cell / res)) ** 2)


def full_cover(agg):
    """Cells holding a whole cell's worth of drone pixels, all labelled."""
    return (agg["n_px"] == agg["full_px"]) & (agg["counts"][0] == 0)


def fractions(agg):
    """Fractional cover per class value [9, H, W] (NaN where the cell has no drone pixel)."""
    n = np.where(agg["n_px"] > 0, agg["n_px"], np.nan)
    return agg["counts"] / n


def aggregate_file(path, cell=10.0, narrow_m=10.0):
    import rasterio
    with rasterio.open(path) as ds:
        t = ds.transform
        if abs(t.b) > 1e-9 or abs(t.d) > 1e-9 or abs(abs(t.a) - abs(t.e)) > 1e-9 or t.e > 0:
            raise ValueError(f"{path}: not a north-up raster with square pixels")
        if not ds.crs or not ds.crs.is_projected:
            raise ValueError(f"{path}: needs a projected (UTM) CRS")
        out = aggregate_array(ds.read(1), t.c, t.f, t.a, cell, narrow_m)
        out["crs"] = ds.crs.to_string()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config")
    ap.add_argument("--labels-dir")
    ap.add_argument("--inventory", help="label_inventory.csv from inventory.py")
    ap.add_argument("--data-dir")
    a = ap.parse_args()
    cfg = load_config(a.config)
    labels_dir = Path(a.labels_dir or cfg["labels_dir"])
    inv = pd.read_csv(a.inventory or HERE / cfg["results_dir"] / "label_inventory.csv")
    out_dir = Path(a.data_dir or HERE / cfg["data_dir"]) / "agg"
    rows = []
    for r in inv[inv.scored].itertuples():
        if r.site not in cfg["sites"]:
            print(f"skip {r.chunk}: site {r.site}")
            continue
        agg = aggregate_file(labels_dir / r.chunk / r.file, cfg["cell_m"], cfg["narrow_road_m"])
        if agg["crs"] != cfg["sites"][r.site]["crs"]:
            raise SystemExit(f"{r.chunk}: CRS {agg['crs']} is not the site's embedding CRS")
        if agg["x0"] % cfg["cell_m"] or agg["y1"] % cfg["cell_m"]:
            raise SystemExit(f"{r.chunk}: window not aligned to the {cfg['cell_m']} m grid")
        dst = out_dir / r.site / f"{r.chunk}.npz"
        dst.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dst, **agg)
        full = full_cover(agg)
        fr = fractions(agg)
        row = dict(site=r.site, chunk=r.chunk, file=r.file, crs=agg["crs"],
                   cells=int(full.size), cells_any=int((agg["n_px"] > 0).sum()),
                   cells_full=int(full.sum()))
        for v in range(1, N_DRONE):
            row[f"mean_frac_{v}"] = round(float(fr[v][full].mean()), 4) if full.any() else np.nan
        row["road_narrow_share"] = round(float(agg["narrow"].sum() / max(agg["counts"][ROAD].sum(), 1)), 4)
        rows.append(row)
        print(row)
    out = HERE / cfg["results_dir"] / "aggregation.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
