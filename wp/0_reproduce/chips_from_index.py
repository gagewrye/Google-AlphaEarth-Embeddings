"""Pull chips at the footprints of existing chip indexes (the recovered October indexes).

`mangrove chips` keeps an index that already has the configured number of chips and only
downloads what is missing, so placing an index.csv in <data_dir>/chips/<region>/ and running the
normal extraction pulls exactly those footprints. This script does that, with the limits the
restricted Earth Engine quota needs (few workers, a deadline on every call), and checks afterwards
that the extraction left the index untouched.

usage (from wp/0_reproduce/):
  python chips_from_index.py --indexes data/orig_idx --data-dir orig/data \
      --regions everglades jamaica mekong sundarbans [--workers 2] [--deadline-s 180]
"""
import argparse
import hashlib
import shutil
from pathlib import Path

import pandas as pd

COLUMNS = ["chip", "kind", "x0", "y1", "lon", "lat", "region", "crs"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def place_indexes(index_dir, data_dir, regions, n_mangrove=150, n_random=150):
    """Copy <index_dir>/<region>/index.csv to <data_dir>/chips/<region>/index.csv (byte for byte).
    Refuses an index the extraction would top up or that names another region. -> {region: sha256}"""
    out = {}
    for r in regions:
        src = Path(index_dir) / r / "index.csv"
        df = pd.read_csv(src)
        if list(df.columns) != COLUMNS:
            raise ValueError(f"{src}: columns {list(df.columns)}")
        kinds = df.kind.value_counts().to_dict()
        if kinds.get("mangrove", 0) < n_mangrove or kinds.get("random", 0) < n_random:
            raise ValueError(f"{src}: {kinds} is below the configured counts; chips would top it up")
        if set(df.region) != {r} or df.chip.duplicated().any():
            raise ValueError(f"{src}: wrong region or duplicate chip ids")
        dst = Path(data_dir) / "chips" / r / "index.csv"
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() and sha(dst) != sha(src):
            raise ValueError(f"{dst} exists and differs from {src}")
        shutil.copyfile(src, dst)
        out[r] = sha(dst)
    return out


def missing(data_dir, regions):
    """{region: chips in the index without an .npz}"""
    out = {}
    for r in regions:
        d = Path(data_dir) / "chips" / r
        out[r] = [c for c in pd.read_csv(d / "index.csv").chip if not (d / f"{c}.npz").exists()]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--indexes", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--regions", nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--deadline-s", type=int, default=180)
    a = ap.parse_args()

    import ee
    from mangrove_embed import config
    from mangrove_embed.chips import extract_chips

    cfg = config.load(workers=a.workers)
    cfg.data_dir = a.data_dir
    hashes = place_indexes(a.indexes, a.data_dir, a.regions, cfg.chip_n_mangrove, cfg.chip_n_random)
    init = ee.Initialize

    def initialize(*args, **kw):   # a deadline on every Earth Engine call
        init(*args, **kw)
        ee.data.setDeadline(a.deadline_s * 1000)
    ee.Initialize = initialize
    try:
        extract_chips(cfg, a.regions)
    finally:
        for r, h in hashes.items():
            assert sha(Path(a.data_dir) / "chips" / r / "index.csv") == h, f"{r}: index changed"
        left = missing(a.data_dir, a.regions)
        print({r: len(v) for r, v in left.items()}, "chips missing")


if __name__ == "__main__":
    main()
