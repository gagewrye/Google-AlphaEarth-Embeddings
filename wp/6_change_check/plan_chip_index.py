"""Chip footprints for WP6's own temporal extraction, without downloading the chips.

`mangrove temporal-chips` reads `<data_dir>/chips/<region>/index.csv` (the `mangrove chips`
footprints) and adds change-centred chips. The shared `mangrove chips` data is read-only and was
still being pulled when WP6 started, so this script reruns only the planning step of
`mangrove chips` (chips.plan_index: two seeded stratifiedSample calls per region) into this
package's own data dir. Same code, config and seed as `mangrove chips`, so the footprints are
the ones the shared extraction produces (compare with --check once that exists).

usage: python plan_chip_index.py [--config config.yaml] [--check A:/.../repo/data/chips]
"""
import argparse
from pathlib import Path

import ee
import pandas as pd

from mangrove_embed import config
from mangrove_embed.chips import plan_index
from mangrove_embed.extract import _with_retry, build_images

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(HERE / "config.yaml"))
    ap.add_argument("--check", help="another chips dir: report whether the footprints match")
    a = ap.parse_args()
    cfg = config.load(a.config)
    if a.check:
        for name in cfg.regions:
            mine = pd.read_csv(Path(cfg.data_dir) / "chips" / name / "index.csv")
            p = Path(a.check) / name / "index.csv"
            if not p.exists():
                print(f"{name}: no index at {p}")
                continue
            other = pd.read_csv(p)
            same = len(mine) == len(other) and (mine[["x0", "y1"]].values == other[["x0", "y1"]].values).all()
            print(f"{name}: {len(mine)} vs {len(other)} chips, identical footprints: {same}")
        return
    ee.Initialize(project=cfg.project)
    for name, bbox in cfg.regions.items():
        out = Path(cfg.data_dir) / "chips" / name / "index.csv"
        if out.exists():
            print(f"{name}: exists")
            continue
        proj, _, labels, coastal = build_images(bbox, cfg)
        pinfo = _with_retry(lambda: proj.getInfo())
        t = pinfo.get("transform", [10, 0, 0, 0, -10, 0])
        index, _ = plan_index(name, bbox, cfg, labels, coastal, proj, pinfo["crs"], t[2], t[5], None)
        out.parent.mkdir(parents=True, exist_ok=True)
        index.to_csv(out, index=False)
        print(f"{name}: {len(index)} chips {index.kind.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
