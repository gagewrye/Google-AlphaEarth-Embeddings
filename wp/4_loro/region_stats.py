"""
Label make-up of each region's chips, to read LORO failures against: share of valid pixels per
class, share of pixels masked as ambiguous, and how far the region's class mix sits from the
pooled mix of the other regions (total variation distance, 0 = same mix, 1 = disjoint).

  python wp/4_loro/region_stats.py [--config wp/4_loro/config.yaml]

Writes <results_dir>/region_stats.csv.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

IGNORE = 255


def region_stats(chips_dir):
    from mangrove_embed import CLASS_NAMES
    from mangrove_embed.seg.train import load_index
    df = load_index(chips_dir)
    n = len(CLASS_NAMES)
    counts, masked, chips, empty = {}, {}, {}, {}
    for region, g in df.groupby("region"):
        c, ign, no_mangrove = np.zeros(n, np.int64), 0, 0
        for p in g.path:
            y = np.load(p)["y"]
            ok = y != IGNORE
            b = np.bincount(y[ok].astype(int) - 1, minlength=n)[:n]
            c += b
            ign += int((~ok).sum())
            no_mangrove += int(b[0] == 0)
        counts[region], masked[region], chips[region], empty[region] = c, ign, len(g), no_mangrove
    rows = []
    for region, c in counts.items():
        rest = sum(v for r, v in counts.items() if r != region)
        frac = c / max(c.sum(), 1)
        tv = 0.5 * np.abs(frac - rest / max(rest.sum(), 1)).sum() if len(counts) > 1 else np.nan
        rows.append(dict(region=region, chips=chips[region], valid_px=int(c.sum()),
                         masked_frac=masked[region] / max(masked[region] + c.sum(), 1),
                         chips_without_mangrove=empty[region], mix_distance_to_rest=tv,
                         **{name: frac[i] for i, name in enumerate(CLASS_NAMES)}))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", default=str(Path(__file__).parent / "config.yaml"))
    a = ap.parse_args()
    from mangrove_embed import config
    cfg = config.load(a.config)
    out = region_stats(f"{cfg.data_dir}/chips")
    Path(cfg.results_dir).mkdir(parents=True, exist_ok=True)
    out.to_csv(Path(cfg.results_dir) / "region_stats.csv", index=False)
    print(out.round(3).to_string(index=False))
