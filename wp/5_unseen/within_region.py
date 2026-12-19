"""
Lead diagnostic (leads/2026-12-16-nz-temperate-mangrove.md): can the embeddings separate
mangrove INSIDE each unseen region? Logistic regression with spatial block cross-validation
within one region at a time. It trains on unseen-region labels, so these are NOT unseen-region
scores; they are the ceiling a per-pixel linear model reaches when the region is in training.

    python wp/5_unseen/within_region.py     # -> wp/5_unseen/results/within_region.csv
"""
import argparse
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _unseen():
    if "wp5_unseen" not in sys.modules:
        spec = importlib.util.spec_from_file_location("wp5_unseen", HERE / "unseen.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    return sys.modules["wp5_unseen"]


_unseen()   # first: it caps the thread count before numpy loads

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def block_folds(df, k, seed, block_deg=0.1):
    """Fold id per chip: whole spatial blocks of one region dealt into k folds."""
    from mangrove_embed.seg.train import add_blocks
    blocks = add_blocks(df, block_deg).block.values
    uniq = np.array(sorted(set(blocks)), dtype=object)
    np.random.default_rng(seed).shuffle(uniq)
    fold = {b: i % k for i, b in enumerate(uniq)}
    return np.array([fold[b] for b in blocks])


def run(chips_dir, out_csv, k=5, seeds=(0, 1, 2), n_train=30_000, n_test=200_000, model="logreg"):
    from mangrove_embed import pixel
    from mangrove_embed.seg.train import load_index
    u = _unseen()
    df = load_index(chips_dir)
    rows = []
    for region, g in df.groupby("region"):
        g = g.reset_index(drop=True)
        for seed in seeds:
            folds = block_folds(g, k, seed)
            cm = np.zeros((11, 11), np.int64)
            for f in range(k):
                if not (folds == f).any() or (folds == f).all():
                    continue
                Xtr, ytr = pixel.sample_pixels(list(g.path[folds != f]), n_train, seed)
                Xte, yte = pixel.sample_pixels(list(g.path[folds == f]), n_test // k, seed + 2)
                m = pixel.make(model, seed).fit(Xtr, ytr)
                cm += u.confusion(yte, m.predict(Xte))
            s = u.scores(cm)
            rows.append(dict(region=region, model=model, seed=seed, folds=k,
                             **{c: round(v, 4) if isinstance(v, float) else v for c, v in s.items()}))
            print(rows[-1], flush=True)
    out = pd.DataFrame(rows)
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False)
    print(out.groupby("region")[["mangrove_iou", "mangrove_precision", "mangrove_recall",
                                 "balanced_accuracy"]].agg(["mean", "std"]).round(3).to_string())
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--chips", default=str(HERE / "data" / "chips"))
    ap.add_argument("--out", default=str(HERE / "results" / "within_region.csv"))
    a = ap.parse_args()
    run(a.chips, a.out)
