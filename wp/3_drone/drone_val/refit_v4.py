"""Refit the package's AlphaEarth logistic regression on labels built from GMW v4.0, to be scored
on the drone cells beside the v3-trained fits and GMW v4.0 itself.

Same recipe as train_models.py (mangrove_embed.pixel: equal pixel counts per training region,
validation on held-out blocks, scikit-learn LogisticRegression), same splits and seeds; only the
label changes. The v4.0 label of a chip pixel (leads/label_product/lp.py, built by its `fetch`):
1 where GMW v4.0 is mangrove, else the v3-based label's class if that is 2..11, else masked.
Pixels only v3.0 calls mangrove have no known class: variant `v4` leaves them out of training,
variant `v4n` keeps them as a twelfth class, "not mangrove, class unknown".

    python -m leads.label_product.lp fetch                 # GMW v4.0 on the shared chips (once)
    python -m drone_val.refit_v4 [--no-wandb]              # data/models_v4labels/, results/products_v4labels/train_metrics.csv
    python -m drone_val.refit_v4 --variant v4n             # the same with the v3-only pixels kept (logreg_v4nlabels)
    python -m drone_val.products score --model-dirs models models_v4labels --results-dir results/products_v4labels
    python -m drone_val.products report --results-dir results/products_v4labels > results/products_v4labels/tables.md
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .common import HERE, binary_metrics, load_config

sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE))                      # `leads.label_product`
IGNORE, MANGROVE = 255, 1
NAME = "logreg_v4labels"


def sample_with_labels(paths, labels, n_total, seed):
    """mangrove_embed.pixel.sample_pixels with the label of each chip supplied: ~n_total pixels
    that `labels[path]` defines, proportional to each chip's count. -> (X [n, 64], y [n])."""
    rng = np.random.default_rng(seed)
    valid = np.array([(labels[p] != IGNORE).sum() for p in paths], float)
    if valid.sum() == 0:
        return np.zeros((0, 64), np.float32), np.zeros(0, np.uint8)
    take = np.minimum(np.round(n_total * valid / valid.sum()).astype(int), valid.astype(int))
    X, Y = [], []
    for p, k in zip(paths, take):
        if k == 0:
            continue
        y = labels[p].reshape(-1)
        i = rng.choice(np.flatnonzero(y != IGNORE), k, replace=False)
        x = np.load(p)["x"]
        X.append(x.reshape(x.shape[0], -1)[:, i].T.astype(np.float32))
        Y.append(y[i])
    return np.concatenate(X), np.concatenate(Y)


def fit_split(df, labels, holdout, seed, cfg, name=NAME):
    """One logreg fit on `labels` ({chip path: uint8 [H, W]}). Mirrors train_models.fit_split."""
    from mangrove_embed.pixel import make, n_params, split_val_blocks
    from mangrove_embed.thresholds import tune_threshold
    tr = df[df.region != holdout] if holdout else df
    val = split_val_blocks(tr, cfg["val_frac"], seed)
    parts = [sample_with_labels(list(tr.path[(tr.region == g).values & ~val]), labels,
                                cfg["n_train_per_region"], seed) for g in sorted(tr.region.unique())]
    Xtr, ytr = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    Xva, yva = sample_with_labels(list(tr.path[val]), labels, cfg["n_val"], seed + 1)
    if holdout:
        test_on = holdout
        Xte, yte = sample_with_labels(list(df.path[df.region == holdout]), labels, cfg["n_test"], seed + 2)
    else:
        test_on, Xte, yte = "validation_blocks", Xva, yva
    t0 = time.time()
    m = make("logreg", seed).fit(Xtr, ytr)
    cl = [int(c) for c in m.classes_]
    thr, _ = tune_threshold(yva == MANGROVE, m.predict_proba(Xva)[:, cl.index(MANGROVE)])
    b = binary_metrics(yte == MANGROVE, m.predict(Xte) == MANGROVE)
    bundle = dict(model=m, classes=cl, threshold=thr, name=name, seed=seed, holdout=holdout,
                  train_regions=sorted(tr.region.unique()), train_px=int(len(ytr)), params=n_params(m))
    res = dict(test_on=test_on, test_labels="gmw_v4", mangrove_iou=b["iou"], mangrove_precision=b["precision"],
               mangrove_recall=b["recall"], balanced_accuracy=b["balanced_accuracy"], threshold=thr,
               train_px=int(len(ytr)), test_px=b["n"], fit_seconds=round(time.time() - t0, 1))
    return bundle, res


def chip_labels(df, data_dir, variant="v4"):
    """{chip path: v4.0 training label} for every chip of the index."""
    from leads.label_product import lp
    out = {}
    for region, g in df.groupby("region", sort=False):
        g4 = lp.load_v4(data_dir, region)
        if len(g4) != len(g):
            raise SystemExit(f"{region}: {len(g4)} v4.0 chips for {len(g)} chips; rerun lp fetch")
        for p, g_ in zip(g.path, g4):
            out[p] = lp.train_label(variant, np.load(p)["y"], g_)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config")
    ap.add_argument("--chips-dir")
    ap.add_argument("--data-dir")
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--variant", choices=["v4", "v4n"], default="v4")
    a = ap.parse_args()
    name = NAME if a.variant == "v4" else "logreg_v4nlabels"
    metrics_file = "train_metrics.csv" if a.variant == "v4" else f"train_metrics_{a.variant}.csv"
    cfg = load_config(a.config)
    import joblib
    from mangrove_embed.pixel import load_index
    from mangrove_embed.wb import log_run
    data = Path(a.data_dir or HERE / cfg["data_dir"])
    out_dir = data / "models_v4labels"
    out_dir.mkdir(parents=True, exist_ok=True)
    res_dir = HERE / cfg["results_dir"] / "products_v4labels"
    res_dir.mkdir(parents=True, exist_ok=True)
    df = load_index(a.chips_dir or str(Path(cfg["shared_data_dir"]) / "chips"), cfg["block_deg"])
    labels = chip_labels(df, data, a.variant)
    rows = []
    for seed in cfg["seeds"]:
        for holdout in sorted({s["holdout"] for s in cfg["sites"].values()}) + [None]:
            split = f"holdout_{holdout}" if holdout else "pooled"
            bundle, res = fit_split(df, labels, holdout, seed, cfg, name)
            joblib.dump(bundle, out_dir / f"{split}_{name}_s{seed}.joblib", compress=3)
            rows.append(dict(split=split, model=name, seed=seed, **res))
            print(f"[{split} s{seed}] v4-label IoU on {res['test_on']}: {res['mangrove_iou']:.3f} "
                  f"({res['fit_seconds']} s)", flush=True)
            if not a.no_wandb:
                desc = (f"WP3: per-pixel logreg on 2020 chips with labels rebuilt from GMW v4.0 ({a.variant}), split {split}, "
                        f"seed {seed}; fitted to be scored against E4E drone labels beside the v3-label fit")
                log_run(cfg["wandb_project"], None, cfg["wandb_group"], f"wp3_{split}_{name}_s{seed}", "train",
                        dict(model=name, seed=seed, split=split, holdout=holdout, description=desc,
                             labels="gmw_v4.0", train_regions=bundle["train_regions"],
                             n_train_per_region=cfg["n_train_per_region"]),
                        {f"labels_v4/{k}": v for k, v in res.items()}, tags=["wp3", name])
            pd.DataFrame(rows).to_csv(res_dir / metrics_file, index=False)


if __name__ == "__main__":
    main()
