"""Step 4: fit the per-pixel models that are scored against the drone labels.

Training data are the shared 2020 chips (64-band embeddings + 11-class labels built from the
global products), sampled exactly as `mangrove compare-pixel` does (mangrove_embed.pixel):
equal pixel counts per training region, validation on held-out ~10 km blocks of the training
regions, which also tunes the mangrove probability threshold.

Splits
  holdout_<region>  all regions except <region> (jamaica, mexico_pacific): the drone site's
                    region is unseen
  pooled            all regions, including the drone sites' regions

Each fit is saved to data/models/<split>_<model>_s<seed>.joblib (gitignored) with its tuned
threshold, and its score on the 2020 labels of the held-out region's chips (held-out splits) or
of the validation blocks (pooled) goes to results/train_metrics.csv and to W&B.

    python -m drone_val.train_models [--chips-dir DIR] [--no-wandb]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .common import HERE, load_config

sys.path.insert(0, str(HERE.parents[1] / "src"))


def fit_split(df, holdout, model_names, seed, cfg):
    """Fit every model on one split. df: chip index from mangrove_embed.pixel.load_index.
    Returns [(name, bundle, metrics)] where bundle = dict(model, classes, threshold, ...)."""
    from mangrove_embed import MANGROVE
    from mangrove_embed.pixel import make, metrics, n_params, sample_pixels, split_val_blocks
    from mangrove_embed.thresholds import tune_threshold
    tr = df[df.region != holdout] if holdout else df
    val = split_val_blocks(tr, cfg["val_frac"], seed)
    Xs, Ys = [], []
    for g in sorted(tr.region.unique()):
        X, Y = sample_pixels(list(tr.path[(tr.region == g).values & ~val]),
                             cfg["n_train_per_region"], seed)
        Xs.append(X); Ys.append(Y)
    Xtr, ytr = np.concatenate(Xs), np.concatenate(Ys)
    Xva, yva = sample_pixels(list(tr.path[val]), cfg["n_val"], seed + 1)
    if holdout:
        test_region = holdout
        Xte, yte = sample_pixels(list(df.path[df.region == holdout]), cfg["n_test"], seed + 2)
    else:
        test_region, Xte, yte = "validation_blocks", Xva, yva
    out = []
    for name in model_names:
        t0 = time.time()
        m = make(name, seed).fit(Xtr, ytr)
        cl = [int(c) for c in m.classes_]
        pv = m.predict_proba(Xva)
        vt = yva == MANGROVE
        vp = pv[:, cl.index(MANGROVE)]
        thr, _ = tune_threshold(vt, vp)
        res = metrics(yte, m.predict_proba(Xte), cl, vt, vp)
        res = {k: v for k, v in res.items() if not isinstance(v, dict)}
        bundle = dict(model=m, classes=cl, threshold=thr, name=name, seed=seed,
                      holdout=holdout, train_regions=sorted(tr.region.unique()),
                      train_px=int(len(ytr)), params=n_params(m))
        res.update(test_on=test_region, train_px=int(len(ytr)), val_px=int(len(yva)),
                   fit_seconds=round(time.time() - t0, 1))
        out.append((name, bundle, res))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config")
    ap.add_argument("--chips-dir")
    ap.add_argument("--data-dir")
    ap.add_argument("--no-wandb", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    import joblib
    from mangrove_embed.pixel import load_index
    from mangrove_embed.wb import log_run
    chips = a.chips_dir or str(Path(cfg["shared_data_dir"]) / "chips")
    out_dir = Path(a.data_dir or HERE / cfg["data_dir"]) / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_index(chips, cfg["block_deg"])
    print("chips per region:", df.region.value_counts().sort_index().to_dict())
    holdouts = sorted({s["holdout"] for s in cfg["sites"].values()})
    missing = [h for h in holdouts if h not in set(df.region)]
    if missing:
        raise SystemExit(f"no chips for {missing}: is the shared extraction finished?")
    rows = []
    for seed in cfg["seeds"]:
        for holdout in holdouts + [None]:
            split = f"holdout_{holdout}" if holdout else "pooled"
            for name, bundle, res in fit_split(df, holdout, cfg["models"], seed, cfg):
                joblib.dump(bundle, out_dir / f"{split}_{name}_s{seed}.joblib", compress=3)
                rows.append(dict(split=split, model=name, seed=seed, **res))
                print(f"[{split} {name} s{seed}] 2020-label IoU on {res['test_on']}: "
                      f"{res['mangrove_iou']:.3f} (tuned@{res['threshold']:.2f} "
                      f"{res['mangrove_iou_tuned']:.3f}) {res['fit_seconds']}s", flush=True)
                if not a.no_wandb:
                    desc = (f"WP3: per-pixel {name} on 2020 chips, split {split}, seed {seed}; "
                            "fitted to be scored against E4E drone labels")
                    log_run(cfg["wandb_project"], None, cfg["wandb_group"],
                            f"wp3_{split}_{name}_s{seed}", "train",
                            dict(model=name, seed=seed, split=split, holdout=holdout,
                                 description=desc, params=bundle["params"],
                                 train_regions=bundle["train_regions"],
                                 n_train_per_region=cfg["n_train_per_region"],
                                 block_deg=cfg["block_deg"], val_frac=cfg["val_frac"]),
                            {f"labels2020/{k}": v for k, v in res.items()}, tags=["wp3", name])
            pd.DataFrame(rows).to_csv(HERE / cfg["results_dir"] / "train_metrics.csv", index=False)
    print("->", HERE / cfg["results_dir"] / "train_metrics.csv")


if __name__ == "__main__":
    main()
