"""GPU-hour estimate for the WP9 arm set on the prepared FLAIR-HUB splits. Nothing is trained.

Per run = training + evaluation + start-up:
  training     5 epochs x 6,000 crops: the median summed epoch time of WP9's 36 8-class runs
               (wp/9_drone_fusion/results/runs8/*.json, read only; same model, crop, batch and loader;
               WP9 found the epoch time set by data loading, not the model);
  evaluation   measured here on CPU: seconds to build one test item (tile + every control variant's
               satellite map) for a sample of prepared tiles, times the split's test tiles, divided by
               the loader's worker count, plus GPU forward time from WP9's cost.csv (encoder once,
               decoder once per variant);
  start-up     measured here: loading the AuxStore rasters of every chunk (flight year and the date tags).
Runs per split: 4 arms (drone, + Sentinel-2, + AlphaEarth, + both) x 3 seeds, plus "both, shuffled in
training" x 3 seeds = 15. Missing-input, shuffled-input, shift and date controls are evaluation
variants of the same runs.

Writes results/gpu_estimate.csv.

    python -m pubdrone.gpu_estimate [--wp9 A:/Desktop/AlphaEarth/wt/wp9/wp/9_drone_fusion] [--sample 60]
"""
import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .common import load_config, new_csv
from .train_lc import DATE_TAGS, variants8
from .wp9_data import AuxStore, Tiles

RUNS_PER_SPLIT = 15


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config")
    ap.add_argument("--wp9", default="A:/Desktop/AlphaEarth/wt/wp9/wp/9_drone_fusion")
    ap.add_argument("--sample", type=int, default=60)
    a = ap.parse_args()
    cfg = load_config(a.config)
    data = Path(cfg["data_dir"])
    wp9 = Path(a.wp9)
    train_s = float(np.median([sum(json.loads(Path(f).read_text())["epoch_s"]) for f in glob.glob(str(wp9 / "results/runs8/*.json"))]))
    cost = pd.read_csv(wp9 / "results/cost.csv")
    enc_ms = float(cost.loc[(cost.arch == "resnet18") & (cost.arm == "drone"), "infer_ms_tile"].iloc[0])
    dec_ms = float(cost.loc[(cost.arch == "resnet18") & (cost.arm == "drone_both") & (cost.fusion == "bottleneck"), "infer_ms_tile"].iloc[0])
    chunks = json.loads((data / "chunks8.json").read_text())
    by = {c["name"]: c for c in chunks}
    inputs = ["s2", "ae"]
    t0 = time.time()
    store = AuxStore(data, chunks, cfg["sites"], inputs, ["flight"] + DATE_TAGS)
    load_s = time.time() - t0
    norm = {i: store.stats([c["name"] for c in chunks], i) for i in inputs}
    variants = variants8(inputs, cfg["shift_px"])
    rng = np.random.default_rng(0)
    names = sorted(rng.choice([c["name"] for c in chunks], min(20, len(chunks)), replace=False).tolist())
    ds = Tiles(data, names, inputs, store, norm, False, variants=[v for _, v in variants], sub="tiles8")
    idx = rng.choice(len(ds), min(a.sample, len(ds)), replace=False)
    t0 = time.time()
    for i in idx:
        ds[int(i)]
    item_s = (time.time() - t0) / len(idx)
    workers = cfg["workers"]
    rows = []
    for name, s in json.loads((data / "splits.json").read_text()).items():
        n_test = sum(by[n]["n_tiles"] for n in s["test"])
        eval_s = n_test * item_s / workers + n_test * (enc_ms + len(variants) * dec_ms) / 1000
        run_s = train_s + eval_s + load_s
        rows.append(dict(split=name, test_tiles=n_test, variants=len(variants), train_s=round(train_s), eval_s=round(eval_s),
                         startup_s=round(load_s), run_min=round(run_s / 60, 1), runs=RUNS_PER_SPLIT,
                         gpu_h=round(RUNS_PER_SPLIT * run_s / 3600, 2)))
    df = pd.DataFrame(rows)
    df.loc[len(df)] = dict(split="all", test_tiles=df.test_tiles.sum(), variants=len(variants), train_s="", eval_s="", startup_s="",
                           run_min="", runs=df.runs.sum(), gpu_h=round(df.gpu_h.sum(), 2))
    out = Path(cfg["results_dir"]) / "gpu_estimate.csv"
    if out.exists():
        print(f"{out} exists, not rewritten")
    else:
        df.to_csv(new_csv(out), index=False)
    print(f"item {item_s * 1000:.0f} ms (all {len(variants)} variants), store load {load_s:.0f} s, WP9 train {train_s:.0f} s")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
