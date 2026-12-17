"""
FCN on dense feature rasters, trained by the repo's own `mangrove_embed.seg.train` (dilated
TinyFCN, 630 m receptive field, same loss, schedule, validation split and scoring as the README's
`loro_fcn` runs). Only the input raster changes:

  aef    the shared chips, used in place
  s2s1   14 channels: Sentinel-2 median bands + NDVI + MNDWI + Sentinel-1 VV, VH
  s2     12 channels: the same without Sentinel-1
  ccdc   54 channels

    python -m baselines.fcn prepare --features s2s1 ccdc
    python -m baselines.fcn train --features aef s2s1 ccdc --seeds 0 1 2 \
        --holdouts everglades jamaica mekong sundarbans [--wandb]
    python -m baselines.fcn rows          # results/fcn/** -> results/runs/loro_chips_fcn__*.csv

Non-AlphaEarth rasters are z-scored per channel with label-free statistics over all chips
(data/fcn_chips/<feature>/stats.json) and missing values set to 0 (the mean); the repo's trainer
has no per-fold input scaler, and the FCN's first layer is a bias-free 1x1 conv + BatchNorm, so a
fixed affine rescaling does not change what it can fit. Token features (Prithvi, Clay) and
MOSAIKS are not run through the FCN: see the README.
"""
import argparse
import datetime
import json
import logging
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from . import DATA, RESULTS, SHARED_DATA, SUMMARY_COLUMNS
from . import features as F
from .ee_features import CCDC_BANDS, S2_MARGIN
from .harness import commit_hash

log = logging.getLogger(__name__)
README_HOLDOUTS = ["everglades", "jamaica", "mekong", "sundarbans"]
DESCRIPTION = ("WP1 baseline FCN: repo dilated TinyFCN (630 m) trained LORO on {features} "
               "rasters instead of AlphaEarth, held-out {holdout}, seed {seed}")


def dense(name, row, own=DATA):
    """[C, 128, 128] float32 with NaN for missing."""
    if name == "ccdc":
        return F.nan_nodata(np.load(Path(own) / "ccdc" / row.region / f"{row.chip}.npz")["x"])
    x = np.load(Path(own) / "s2" / row.region / f"{row.chip}.npz")["x"].astype(np.float32)
    m = S2_MARGIN
    x = F.nan_nodata(x[:, m:-m, m:-m])
    c, h, w = x.shape
    f = F.s2_features(x[:10].reshape(10, -1).T)
    if name == "s2s1":
        f = np.concatenate([f, x[10:12].reshape(2, -1).T], 1)
    return f.T.reshape(-1, h, w)


def prepare_concat(own=DATA, shared=SHARED_DATA, name="aef_s2s1", other="s2s1"):
    """78-channel chips: AlphaEarth as released (64) + the prepared, z-scored `other` raster (14).
    Needs prepare(other) first."""
    out = Path(own) / "fcn_chips" / name
    for f in sorted((Path(shared) / "chips").glob("*/index.csv")):
        region = f.parent.name
        (out / region).mkdir(parents=True, exist_ok=True)
        shutil.copy(f, out / region / "index.csv")
        for r in pd.read_csv(f).itertuples():
            dst = out / region / f"{r.chip}.npz"
            a, b = f.parent / f"{r.chip}.npz", Path(own) / "fcn_chips" / other / region / f"{r.chip}.npz"
            if dst.exists() or not a.exists() or not b.exists():
                continue
            za = np.load(a)
            x = np.concatenate([za["x"], np.load(b)["x"]]).astype(np.float16)
            tmp = dst.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, x=x, y=za["y"])
            tmp.replace(dst)
        log.info("fcn chips %s %s ready", name, region)


def prepare(name, own=DATA, shared=SHARED_DATA, every=5):
    out = Path(own) / "fcn_chips" / name
    idx_files = sorted((Path(shared) / "chips").glob("*/index.csv"))
    stats_path = out / "stats.json"
    out.mkdir(parents=True, exist_ok=True)
    if stats_path.exists():
        st = json.loads(stats_path.read_text())
        mean, std = np.array(st["mean"], np.float32), np.array(st["std"], np.float32)
    else:
        rows = pd.concat([pd.read_csv(f) for f in idx_files]).iloc[::every]
        s = s2 = n = 0
        for r in rows.itertuples():
            x = dense(name, r, own).astype(np.float64)
            x = x.reshape(x.shape[0], -1)
            ok = np.isfinite(x)
            s = s + np.where(ok, x, 0).sum(1); s2 = s2 + np.where(ok, x * x, 0).sum(1)
            n = n + ok.sum(1)
        mean = s / n
        std = np.sqrt(np.maximum(s2 / n - mean ** 2, 1e-12))
        stats_path.write_text(json.dumps(dict(mean=mean.tolist(), std=std.tolist(),
                                              chips=len(rows))))
        mean, std = mean.astype(np.float32), std.astype(np.float32)
    for f in idx_files:
        region = f.parent.name
        (out / region).mkdir(exist_ok=True)
        index = pd.read_csv(f)
        shutil.copy(f, out / region / "index.csv")
        for r in index.itertuples():
            dst = out / region / f"{r.chip}.npz"
            src = f.parent / f"{r.chip}.npz"
            if dst.exists() or not src.exists():
                continue
            x = (dense(name, r, own) - mean[:, None, None]) / std[:, None, None]
            x = np.clip(np.nan_to_num(x, nan=0.0), -30, 30).astype(np.float16)
            tmp = dst.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, x=x, y=np.load(src)["y"])
            tmp.replace(dst)
        log.info("fcn chips %s %s ready", name, region)


def train(name, seeds, holdouts, own=DATA, shared=SHARED_DATA, out=RESULTS, wandb=False,
          epochs=40, deadline=None, wandb_prefix="wp1/loro_chips_fcn"):
    """deadline: time.time() value after which no new fold is started (GPU budget guard).
    Wall seconds per fold are appended to <out>/fcn/timing.csv."""
    import time
    from mangrove_embed.seg.train import TrainConfig, run
    chips = Path(shared) / "chips" if name == "aef" else Path(own) / "fcn_chips" / name
    for seed in seeds:
        for h in holdouts:
            run_dir = Path(out) / "fcn" / name
            done = run_dir / f"loro_fcn_s{seed}" / f"holdout_{h}.json"
            if done.exists():
                continue
            if deadline is not None and time.time() > deadline:
                log.warning("budget reached: not starting %s s%d %s", name, seed, h)
                return False
            t0 = time.time()
            tc = TrainConfig(chips_dir=str(chips), out_dir=str(run_dir), model="fcn", seed=seed,
                             name_seed=True, epochs=epochs, wandb=wandb, workers=2,
                             wandb_project="alphaearth-mangrove-paper", wandb_group="wp1",
                             wandb_name=f"{wandb_prefix}/{name}/s{seed}",
                             wandb_tags=("wp1", name, "fcn"),
                             wandb_notes=DESCRIPTION.format(features=name, holdout=h, seed=seed))
            for attempt in range(3):         # a W&B or loader hiccup must not end the queue
                try:
                    run(tc, "loro", h)
                    break
                except Exception as e:
                    log.error("fcn %s s%d %s failed (attempt %d): %s", name, seed, h,
                              attempt + 1, str(e)[:300])
            if done.exists():
                with open(Path(out) / "fcn" / "timing.csv", "a", encoding="utf-8") as fh:
                    fh.write(f"{name},{seed},{h},{time.time() - t0:.0f}\n")
    return True


def rows(out=RESULTS):
    """Convert the trainer's per-fold json into summary.csv rows (written under <out>/runs)."""
    made = []
    (Path(out) / "runs").mkdir(parents=True, exist_ok=True)
    for d in sorted((Path(out) / "fcn").glob("*/loro_fcn_s*")):
        name, seed = d.parent.name, int(d.name.rsplit("_s", 1)[1])
        recs = []
        for j in sorted(d.glob("holdout_*.json")):
            res = json.loads(j.read_text())
            for region, m in res["test"].items():
                tp = m["mangrove_recall"] * m["mangrove_px"]
                fp = tp / m["mangrove_precision"] - tp if m["mangrove_precision"] > 0 else 0.0
                neg = m["valid_px"] - m["mangrove_px"]
                ba = 0.5 * (m["mangrove_recall"] + 1 - fp / max(neg, 1))
                for metric, v in (("mangrove_iou", m["mangrove_iou"]), ("balanced_accuracy", ba),
                                  ("mangrove_iou_tuned", m.get("mangrove_iou_tuned"))):
                    recs.append(dict(package="wp1", model="fcn", features=name,
                                     split="loro_chips", region=region, seed=seed,
                                     n_labels="max", metric=metric, value=v,
                                     commit=commit_hash(),
                                     date=datetime.date.today().isoformat(),
                                     notes="all chip pixels; dilated TinyFCN 630 m; best val epoch "
                                           f"{res['best_epoch']}"))
        if recs:
            path = Path(out) / "runs" / f"loro_chips_fcn__{name}__s{seed}.csv"
            pd.DataFrame(recs)[SUMMARY_COLUMNS].to_csv(path, index=False)
            made.append(path)
    return made


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prepare", "train", "rows"])
    ap.add_argument("--features", nargs="*", default=["aef", "s2s1", "ccdc"])
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--holdouts", nargs="*", default=README_HOLDOUTS)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--wandb", action="store_true")
    a = ap.parse_args()
    from .limits import apply
    apply()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")
    if a.stage == "prepare":
        for n in a.features:
            if n != "aef":
                prepare(n)
    elif a.stage == "train":
        for n in a.features:
            train(n, a.seeds, a.holdouts, wandb=a.wandb, epochs=a.epochs)
    else:
        print("\n".join(str(p) for p in rows()))
