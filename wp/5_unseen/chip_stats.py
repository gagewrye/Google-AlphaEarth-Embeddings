"""
Label composition of the extracted unseen-region chips (labels only, no model output):
valid pixels per class and region -> wp/5_unseen/results/chip_label_px.csv

    python wp/5_unseen/chip_stats.py
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def label_counts(chips_dir, n_classes=11):
    """{region: array of valid-pixel counts for classes 1..n} over every chip under chips_dir."""
    out = {}
    for d in sorted(Path(chips_dir).iterdir()):
        files = sorted(d.glob("chip_*.npz"))
        if not files:
            continue
        c = np.zeros(n_classes + 1, np.int64)
        for f in files:
            y = np.load(f)["y"]
            c += np.bincount(y[y <= n_classes].ravel(), minlength=n_classes + 1)
        out[d.name] = c[1:]
    return out


def main():
    from mangrove_embed import CLASS_NAMES
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--chips", default=str(HERE / "data" / "chips"))
    ap.add_argument("--out", default=str(HERE / "results" / "chip_label_px.csv"))
    a = ap.parse_args()
    df = pd.DataFrame(label_counts(a.chips), index=CLASS_NAMES).T
    df.index.name = "region"
    df.insert(0, "valid_px", df.sum(axis=1))
    df.to_csv(a.out)
    print(df.to_string())


if __name__ == "__main__":
    main()
