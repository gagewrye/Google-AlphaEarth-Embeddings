"""Lead check: where the 2020 training label and the drone label disagree on mangrove, which
one does the drone image itself support?

For every scored chunk, the share of drone image pixels per 10 m cell that are green vegetation
(excess green (2G - R - B) / (R + G + B) > --exg) is computed from the RGB orthomosaic, with no
use of either label. Cells are then grouped by (label says mangrove, drone mangrove fraction) and
the mean green share and the drone class mix of each group are written to
results/lead_label_disagreement.csv. A group the label calls mangrove but that is not green and
that the drone labellers called bare soil or water is a label error, not a drone-label error.

    python -m drone_val.greenness [--labels-dir DIR]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .aggregate import block_counts, cell_index, fractions, full_cover
from .common import DRONE_CLASSES, HERE, load_config


def green_mask(rgb, alpha=None, exg=0.05):
    """rgb uint8 [3, h, w] -> bool [h, w] of green-vegetation pixels."""
    r, g, b = (rgb[i].astype(np.float32) for i in range(3))
    m = (2 * g - r - b) / (r + g + b + 1.0) > exg
    return m & (alpha > 0) if alpha is not None else m


def green_share(path, cell=10.0, exg=0.05, rows_per_block=1024):
    """Green pixels per cell [H, W] for an RGB(A) GeoTIFF on the aggregate.py cell grid."""
    import rasterio
    from rasterio.windows import Window
    with rasterio.open(path) as ds:
        t = ds.transform
        cx = cell_index(t.c, t.a, ds.width, cell)
        cy = cell_index(t.f, t.e, ds.height, cell)
        col_starts = np.flatnonzero(np.r_[True, np.diff(cx) != 0])
        out = np.zeros((cy[0] - cy[-1] + 1, cx[-1] - cx[0] + 1), np.uint32)
        for r0 in range(0, ds.height, rows_per_block):
            n = min(rows_per_block, ds.height - r0)
            a = ds.read(window=Window(0, r0, ds.width, n))
            g = green_mask(a[:3], a[3] if ds.count >= 4 else None, exg)
            rc = cy[0] - cy[r0:r0 + n]
            row_starts = np.flatnonzero(np.r_[True, np.diff(rc) != 0])
            out[rc[row_starts]] += block_counts(g, row_starts, col_starts)
    return out


def group_table(lab_mangrove, lab_defined, frac, green):
    """Rows per (label, drone) group over the given flat cells."""
    f = frac[:, 1]
    groups = {
        "label mangrove, drone mangrove >= 0.5": lab_mangrove & (f >= 0.5),
        "label mangrove, drone mangrove 0.1-0.5": lab_mangrove & (f >= 0.1) & (f < 0.5),
        "label mangrove, drone mangrove < 0.1": lab_mangrove & (f < 0.1),
        "label other, drone mangrove >= 0.5": lab_defined & ~lab_mangrove & (f >= 0.5),
        "label other, drone mangrove < 0.1": lab_defined & ~lab_mangrove & (f < 0.1),
        "label masked, drone mangrove >= 0.5": ~lab_defined & (f >= 0.5),
        "label masked, drone mangrove < 0.5": ~lab_defined & (f < 0.5),
    }
    rows = []
    for name, m in groups.items():
        row = dict(group=name, n=int(m.sum()))
        if m.any():
            row["green_share"] = float(green[m].mean())
            for v, cname in DRONE_CLASSES.items():
                row[f"drone_{cname.replace(' / ', '_').replace(' ', '_')}"] = float(frac[m, v].mean())
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config")
    ap.add_argument("--labels-dir")
    ap.add_argument("--data-dir")
    ap.add_argument("--exg", type=float, default=0.05)
    a = ap.parse_args()
    cfg = load_config(a.config)
    labels_dir = Path(a.labels_dir or cfg["labels_dir"])
    data = Path(a.data_dir or HERE / cfg["data_dir"])
    pad, ly = cfg["pad_px"], cfg["label_year"]
    rows = []
    for site in cfg["sites"]:
        acc = {k: [] for k in ("lab", "frac", "green", "chunk")}
        for f in sorted((data / "agg" / site).glob("*.npz")):
            agg = dict(np.load(f))
            cache = f.with_name(f.stem + "_green.npy")
            if cache.exists():
                green = np.load(cache)
            else:
                img = [p for p in (labels_dir / f.stem).glob("Chunk*.tif")]
                if len(img) != 1:
                    raise SystemExit(f"{f.stem}: expected one orthomosaic, found {len(img)}")
                green = green_share(img[0], cfg["cell_m"], a.exg)
                np.save(cache, green)
            full = full_cover(agg)
            if green.shape != full.shape:
                raise SystemExit(f"{f.stem}: image grid {green.shape} != label grid {full.shape}")
            h, w = full.shape
            lab = np.load(data / "ee" / site / f"{f.stem}_aux.npz")[f"class{ly}"][pad:pad + h, pad:pad + w]
            acc["lab"].append(lab[full]); acc["frac"].append(fractions(agg)[:, full].T)
            acc["green"].append((green / agg["full_px"])[full])
            acc["chunk"].append(np.full(int(full.sum()), f.stem))
        if not acc["lab"]:
            continue
        lab, frac, green, chunk = (np.concatenate(acc[k]) for k in ("lab", "frac", "green", "chunk"))
        for scope, m in [("site", np.ones(len(lab), bool))] + [(c, chunk == c) for c in np.unique(chunk)]:
            rows += [dict(site=site, scope=scope, **r)
                     for r in group_table((lab == 1)[m], (lab != 255)[m], frac[m], green[m])]
    out = HERE / cfg["results_dir"] / "lead_label_disagreement.csv"
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False, float_format="%.4f")
    with pd.option_context("display.width", 250, "display.max_rows", 500, "display.max_columns", 30):
        print(df[df.scope == "site"].round(3).to_string(index=False))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
