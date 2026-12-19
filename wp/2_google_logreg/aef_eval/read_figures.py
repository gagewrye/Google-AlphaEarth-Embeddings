"""Read the AlphaEarth (AEF) bar heights out of the paper's result figures.

The paper (arXiv 2507.22291v2) gives per-method results only as bar charts, all for the max
trial: Figure S16 (classification), S17 (regression R2) and S19 (change detection). This script
measures the AEF bars (kNN k=1, kNN k=3, linear, and the unsupervised threshold for change) in
each panel of the PNGs served with the arXiv HTML version. The y axis is calibrated from the
panel's horizontal grid lines; the value of the top grid line and the tick step are transcribed
by eye from the tick labels in PANELS below.

    python -m aef_eval.read_figures --figdir <dir with the PNGs> --out google_reported_figures.csv

One pixel is 0.0003-0.001 on the value axis; bar tops are located to about +-2 px, so read values
are good to roughly +-0.003. The values are bar heights, i.e. the plotted means.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

FIG_URL = "https://arxiv.org/html/2507.22291v2/figures/supplement/"
Image.MAX_IMAGE_PIXELS = None
# file -> (figure, bar names of the AEF group, panels sorted by column then row:
#          (dataset, value of top grid line, tick step))
PANELS = {
    "classification_aef.png": ("Figure S16", ["knn1", "knn3", "linear"], [
        ("africa_crop_mask", 0.8, 0.2), ("canada_crops_coarse", 0.4, 0.2),
        ("canada_crops_fine", 0.4, 0.2), ("descals", 0.8, 0.2), ("ethiopia_crops", 0.4, 0.2),
        ("glance", 0.6, 0.2), ("lcmap_lc", 0.8, 0.2), ("lcmap_lu", 0.8, 0.2),
        ("lucas_lc", 0.3, 0.1), ("lucas_lu", 0.4, 0.1), ("us_trees", 0.20, 0.05)]),
    "regression-r2_aef.png": ("Figure S17", ["knn1", "knn3", "linear"], [
        ("aster_ged", 0.75, 0.25), ("openet_ensemble", 0.6, 0.2)]),
    "changedetection_aef.png": ("Figure S19", ["knn1", "knn3", "linear", "dot_product"], [
        ("lcmap_lcc", 0.8, 0.2), ("lcmap_luc", 0.8, 0.2)]),
}


def _runs(mask, min_len):
    """(start, end) of runs of True at least min_len long."""
    idx = np.flatnonzero(np.diff(np.r_[0, mask.astype(np.int8), 0]))
    return [(a, b - 1) for a, b in zip(idx[::2], idx[1::2]) if b - a >= min_len]


def find_frames(rgb):
    """Axes frames (x0, y0, x1, y1): pairs of long black vertical lines with equal y extent
    (the left and right sides of an axes box; legends only ever cut the top side)."""
    dark = rgb.sum(2) < 150
    h, w = dark.shape
    sides = {}
    for x in np.flatnonzero(dark.sum(0) > 0.06 * h):
        for a, b in _runs(dark[:, x], int(0.06 * h)):
            key = next((k for k in sides if abs(k[0] - a) < 8 and abs(k[1] - b) < 8), (a, b))
            sides.setdefault(key, []).append(x)
    out = []
    for (a, b), xs in sides.items():
        xs = np.sort(xs)
        edges = [int(g.mean()) for g in np.split(xs, np.flatnonzero(np.diff(xs) > 8) + 1)]
        # panels side by side share a y extent: their sides come as left, right, left, right
        out += [(l, a, r, b) for l, r in zip(edges[::2], edges[1::2]) if r - l > 0.2 * w]
    return sorted(out, key=lambda f: (round(f[0] / (0.2 * w)), f[1]))    # by column, then row


def grid_rows(rgb, box):
    """Pixel rows of the light-grey horizontal grid lines inside a frame, top first."""
    x0, y0, x1, y1 = box
    sub = rgb[y0 + 6:y1 - 5, x0 + 6:x1 - 5].astype(int)
    grey = (np.ptp(sub, axis=2) < 14) & (sub.sum(2) > 380) & (sub.sum(2) < 660)
    ys = np.flatnonzero(grey.mean(1) > 0.08)
    groups = np.split(ys, np.flatnonzero(np.diff(ys) > 2) + 1) if len(ys) else []
    rows = [float(g.mean()) + y0 + 6 for g in groups if len(g) <= 10]
    if len(rows) < 3:
        return rows
    # keep only rows on the regular lattice set by the two lowest lines (drops legend borders)
    spacing = rows[-1] - rows[-2]
    k = (rows[-1] - np.array(rows)) / spacing
    return [r for r, ki in zip(rows, k) if abs(ki - round(ki)) < 0.03]


def bar_tops(rgb, box, n_bars):
    """Top pixel row of each bar in the right-most (AEF) group of a panel."""
    x0, y0, x1, y1 = box
    sub = rgb[y0 + 6:y1 - 5, x0 + 6:x1 - 5].astype(int)
    r, g, b = sub[..., 0], sub[..., 1], sub[..., 2]
    red = (r > 190) & (g < 90) & (b < 90)                      # error bars
    colour = (np.ptp(sub, axis=2) > 50) & ~red
    cols = colour.sum(0) > 0.02 * sub.shape[0]
    groups = _runs(cols, 10)
    lo, hi = groups[-1]
    edges = np.linspace(lo, hi + 1, n_bars + 1)
    tops = []
    for k in range(n_bars):
        a, e = int(round(edges[k])), int(round(edges[k + 1]))
        pad = max(2, (e - a) // 10)
        # Per column, the first bar-coloured pixel. Columns under an error-bar cap or a hatch dot
        # start lower, so the bar top is the level the highest columns agree on (15th percentile).
        # Bar pixels are those close to the bar's own fill colour (sampled near its base), which
        # leaves out the red error bars and their anti-aliased edges.
        strip = colour[:, a + pad:e - pad]
        low = np.flatnonzero(strip.mean(1) > 0.5)[-40:]
        base = sub[low, a + pad:e - pad][strip[low]]
        fill = np.abs(sub - np.median(base, axis=0)).sum(2) < 60
        col_tops = [np.flatnonzero(fill[:, x])[0] for x in range(a + pad, e - pad)
                    if fill[:, x].any()]
        tops.append(float(np.percentile(col_tops, 15)) + y0 + 6 if col_tops else np.nan)
    return tops


def read_figure(path, bars, panels):
    rgb = np.asarray(Image.open(path).convert("RGB"))
    frames = find_frames(rgb)
    if len(frames) != len(panels):
        raise RuntimeError(f"{path}: found {len(frames)} axes, expected {len(panels)}")
    rows = []
    for box, (dataset, top_val, step) in zip(frames, panels):
        grid = grid_rows(rgb, box)
        px = float(np.median(np.diff(grid))) / step
        for name, t in zip(bars, bar_tops(rgb, box, len(bars))):
            rows.append(dict(dataset=dataset, model=name, value=round(top_val - (t - grid[0]) / px, 4),
                             px_per_unit=round(px, 1), n_grid_lines=len(grid)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--figdir", required=True)
    ap.add_argument("--out", default="google_reported_figures.csv")
    a = ap.parse_args()
    rows = []
    for fn, (figure, bars, panels) in PANELS.items():
        for r in read_figure(Path(a.figdir) / fn, bars, panels):
            rows.append(dict(r, figure=figure, source=FIG_URL + fn))
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    print(df.pivot(index="dataset", columns="model", values="value").to_string())


if __name__ == "__main__":
    main()
