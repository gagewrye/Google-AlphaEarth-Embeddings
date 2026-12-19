"""Summaries of what was prepared, for the README. Reads only local files.

  results/flair_prepared.csv  one row per domain: chunks, tiles, patches dropped by reason, labelled
                              pixels per official class (from each chunk's meta.json)
  results/ee_fetch.csv        Earth Engine requests by input: count, seconds (median, p90, total),
                              MB written, displacement of the 10 m grid (from data_dir/ee_requests.csv)
  results/disk.csv            bytes on disk per folder under the WP10 data root

    python -m pubdrone.summary
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from .common import load_config, new_csv


def write(df, path):
    if Path(path).exists():
        print(f"{path} exists, not rewritten")
    else:
        df.to_csv(new_csv(path), index=False)


def dir_bytes(p):
    return sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config")
    a = ap.parse_args()
    cfg = load_config(a.config)
    data, res = Path(cfg["data_dir"]), Path(cfg["results_dir"])
    rows = {}
    for m in sorted((data / "tiles8").glob("*/meta.json")):
        meta = json.loads(m.read_text())
        r = rows.setdefault(meta["domain"], dict(domain=meta["domain"], dept=meta["dept"], year=meta["year"],
                                                  split_flairhub=meta["split_flairhub"], chunks=0, tiles=0, dropped=Counter(),
                                                  px=np.zeros(len(cfg["classes"]), np.int64), ignored_px=0))
        r["chunks"] += 1
        r["tiles"] += meta["n_tiles"]
        r["dropped"].update(meta["dropped"])
        r["px"] += np.array(meta["tile_class_px"], np.int64)
        r["ignored_px"] += meta["ignored_px"]
    sel = json.loads((data / "selection.json").read_text())
    drawn = Counter(s["domain"] for s in sel)
    out = []
    for d, r in sorted(rows.items()):
        out.append(dict(domain=d, dept=r["dept"], year=r["year"], split_flairhub=r["split_flairhub"], rois_drawn=drawn[d],
                        chunks=r["chunks"], tiles=r["tiles"], dropped=";".join(f"{k}:{v}" for k, v in sorted(r["dropped"].items())),
                        ignored_px=r["ignored_px"], **{f"px_{i}": int(v) for i, v in enumerate(r["px"])}))
    df = pd.DataFrame(out)
    write(df, res / "flair_prepared.csv")
    print(f"{len(df)} domains, {df.chunks.sum()} chunks, {df.tiles.sum()} tiles; ROIs drawn {len(sel)}")
    px = df[[f"px_{i}" for i in range(len(cfg["classes"]))]].sum()
    print("class shares:", {c: round(float(v / px.sum()), 4) for c, v in zip(cfg["classes"], px)})
    log = data / "ee_requests.csv"
    if log.exists():
        e = pd.read_csv(log)
        e["tag"] = e["file"].str.extract(r"_(ae\d{4}|s2_\w+)\.npz$")[0]
        g = []
        for kind, q in e.groupby("kind"):
            g.append(dict(input=kind, requests=len(q), median_s=round(q.seconds.median(), 2), p90_s=round(q.seconds.quantile(0.9), 2),
                          total_request_s=round(q.seconds.sum()), mb_written=round(q.bytes.sum() / 1e6, 1),
                          median_pixels=int(q.pixels.median()), disp_mean_median_m=round(q.disp_mean.median(), 2),
                          disp_max_max_m=round(q.disp_max.max(), 2),
                          wall_first_to_last_s=int((pd.to_datetime(q.time).max() - pd.to_datetime(q.time).min()).total_seconds())))
        write(pd.DataFrame(g), res / "ee_fetch.csv")
        print(pd.DataFrame(g).to_string(index=False))
    root = Path(cfg["raw_dir"]).parent
    d = [dict(folder=str(p.relative_to(root)), gb=round(dir_bytes(p) / 1e9, 2)) for p in sorted(root.iterdir()) if p.is_dir()]
    d += [dict(folder=f"{Path(cfg['data_dir']).name}/{s}", gb=round(dir_bytes(data / s) / 1e9, 2))
          for s in ("tiles8", "ee", "agg") if (data / s).exists()]
    write(pd.DataFrame(d), res / "disk.csv")
    print(pd.DataFrame(d).to_string(index=False))


if __name__ == "__main__":
    main()
