"""Why do OlmoEarth v1.3's AlphaEarth scores differ from ours on Ethiopia crops and Africa crop mask?

OlmoEarth v1.3 (Tseng et al. 2026, arXiv 2610.32294, Table 1) reran 8 of Google's 15 evaluations on
the public annual embeddings. Their Ethiopia score (ridge lambda=0, balanced accuracy) is 68.5
against our 44.0 and Google's 42.5; on Africa crop mask they get 88.8 against our 91.4 and
Google's 89.0. Their released code (github.com/allenai/olmoearth_pretrain,
olmoearth_pretrain/evals/balanced_trial.py) does NOT use the released train/test split: it pools
every split, draws a class-balanced training set of AEF's Table-1 size per class, and scores on
every row not drawn, repeated k = round(1000 / (2 log10 n)) times.

This script reruns both evaluations from our cached embeddings under each protocol, and under
mixtures of the two, to say which part of the protocol moves the number:

  fixed_split          our published protocol: n/class drawn from the train split, scored on the
                       test split (Google's trial JSON; 310 draws for Ethiopia, 1 for Africa)
  olmoearth_pooled     OlmoEarth: n/class drawn from train+test, scored on everything not drawn
  train_draw_remainder n/class drawn from the train split, scored on everything not drawn
                       (the test split plus the unused train rows)
  pooled_draw_test     drawn from train+test, scored only on test-split rows not drawn
  pooled_buffered      OlmoEarth's draw, scored only on rows more than 1.28 km (Google's
                       spatial-separation distance) from every drawn training point

Probes on every draw: least squares with intercept (= Google's linear probe = OlmoEarth's
"Ridge, lambda=0"), kNN k=1 and k=3 (Google's, L2), and kNN k=5 and k=20 in OlmoEarth's form
(cosine similarity, votes weighted by exp(sim / 0.07)). Metrics: balanced accuracy (both papers'
metric), plain accuracy and macro F1.

    python -m aef_eval.olmoearth_check --root <evaluation dir> --embeddings <embeddings.parquet>

Writes results/olmoearth_check/{scores,per_class,leakage}.csv. Never overwrites an existing file
unless --force is given.
"""
from __future__ import annotations

import argparse
import logging
import math
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.neighbors import BallTree

from . import probes
from .datasets import attach_embeddings, load_points, max_trial
from .run_eval import draw_indices

log = logging.getLogger("wp2.olmoearth_check")
EARTH_RADIUS_M = 6_371_008.8
BUFFER_M = 1280.0                       # Google's spatial-separation distance (paper S17)
DATASETS = ("ethiopia_crops", "africa_crop_mask")
PROTOCOLS = ("fixed_split", "olmoearth_pooled", "train_draw_remainder", "pooled_draw_test",
             "pooled_buffered")
MODELS = ("linear", "knn1", "knn3", "knn5_olmo", "knn20_olmo")
# OlmoEarth v1.3 Table 1, AEF column (balanced accuracy, %), and Google (Figure S16, our reading).
OLMOEARTH = {"ethiopia_crops": {"linear": 68.5, "knn5_olmo": 66.4, "knn20_olmo": 64.3},
             "africa_crop_mask": {"linear": 88.8, "knn5_olmo": 87.6, "knn20_olmo": 86.9}}


def aef_num_folds(n_per_class):
    """OlmoEarth's reading of AEF S4.3: k = round(1000 / (2 log10 n)); 49 -> 296, 200 -> 217."""
    return 1 if n_per_class <= 1 else max(1, int(round(1000.0 / (2.0 * math.log10(n_per_class)))))


def knn_olmo(Xtr, ytr, Xev, k, n_classes, temp=0.07):
    """OlmoEarth's kNN (evals/knn.py): cosine top-k, votes weighted by exp(sim / 0.07)."""
    a = Xtr / np.maximum(np.linalg.norm(Xtr, axis=1, keepdims=True), 1e-8)
    b = Xev / np.maximum(np.linalg.norm(Xev, axis=1, keepdims=True), 1e-8)
    sim = b @ a.T
    k = min(k, len(ytr))
    top = np.argpartition(-sim, k - 1, axis=1)[:, :k]
    w = np.exp(np.take_along_axis(sim, top, 1) / temp)
    votes = np.zeros((len(Xev), n_classes))
    np.add.at(votes, (np.repeat(np.arange(len(Xev)), k), ytr[top].ravel()), w.ravel())
    return votes.argmax(1)


def predict_all(Xtr, ytr, Xev, n_classes):
    nbr = probes.knn_neighbors(Xtr, Xev, 3)
    return {"linear": probes.LeastSquares("classification").fit(Xtr, ytr).predict(Xev),
            "knn1": probes.knn_vote(ytr[nbr], 1, "classification"),
            "knn3": probes.knn_vote(ytr[nbr], 3, "classification"),
            "knn5_olmo": knn_olmo(Xtr, ytr, Xev, 5, n_classes),
            "knn20_olmo": knn_olmo(Xtr, ytr, Xev, 20, n_classes)}


def metrics(y, p):
    return {"balanced_accuracy": probes.balanced_accuracy(y, p), "accuracy": float((y == p).mean()),
            "macro_f1": float(f1_score(y, p, average="macro", labels=np.unique(y), zero_division=0))}


def per_class_recall(y, p, classes):
    return {int(c): float((p[y == c] == c).mean()) if (y == c).any() else np.nan for c in classes}


def nearest_train_distance_m(lonlat_tr, lonlat_ev):
    tree = BallTree(np.radians(lonlat_tr[:, ::-1]), metric="haversine")   # (lat, lon)
    d, _ = tree.query(np.radians(lonlat_ev[:, ::-1]), k=1)
    return d[:, 0] * EARTH_RADIUS_M


def draws_for(protocol, name, y, is_train, n, seed):
    """Training-row index sets for one protocol (indices into the full table)."""
    tr_idx = np.flatnonzero(is_train)
    if protocol == "fixed_split":
        # exactly run_eval's draws, so seed s reproduces the published per-seed value
        groups = {g["samples_n"]: g["repeats_n"] for g in _groups(name)}
        rng = np.random.default_rng([seed, zlib.crc32(name.encode()), n])
        return [tr_idx[draw_indices(y[tr_idx], n, rng)] for _ in range(groups[n])]
    k = aef_num_folds(n)
    rng = np.random.default_rng([seed, zlib.crc32(name.encode()), n, 7])
    if protocol == "train_draw_remainder":
        return [tr_idx[draw_indices(y[tr_idx], n, rng)] for _ in range(k)]
    return [draw_indices(y, n, rng) for _ in range(k)]     # pooled draw over train + test


def eval_mask(protocol, drawn, is_train, lonlat):
    m = np.ones(len(is_train), bool)
    m[drawn] = False
    if protocol == "fixed_split":
        return ~is_train
    if protocol == "pooled_draw_test":
        return m & ~is_train
    if protocol == "pooled_buffered":
        d = np.full(len(m), np.inf)
        d[m] = nearest_train_distance_m(lonlat[drawn], lonlat[m])
        return m & (d > BUFFER_M)
    return m                                              # olmoearth_pooled, train_draw_remainder


_ROOT = {"root": None}


def _groups(name):
    from .datasets import trial_groups
    return [g for g in trial_groups(_ROOT["root"], name) if g["model_type"].endswith("linear")]


def run(name, root, emb, seeds):
    _ROOT["root"] = root
    X, df = attach_embeddings(load_points(root, name), emb, "classification")
    y = df.label.to_numpy("int64")
    is_train = (df.split == "train").to_numpy()
    lonlat = df[["x", "y"]].to_numpy("float64")
    classes = np.unique(y)
    n, _ = max_trial(root, name)
    scores, pcr, leak = [], [], []
    for protocol in PROTOCOLS:
        for seed in seeds:
            draws = draws_for(protocol, name, y, is_train, n, seed)
            for i, d in enumerate(draws):
                ev = eval_mask(protocol, d, is_train, lonlat)
                preds = predict_all(X[d], y[d], X[ev], len(classes))
                for m, p in preds.items():
                    scores.append(dict(dataset=name, protocol=protocol, seed=seed, draw=i, model=m,
                                       n_per_class=n, n_train=len(d), n_eval=int(ev.sum()),
                                       **metrics(y[ev], p)))
                    if m == "linear":
                        pcr.append(dict(dataset=name, protocol=protocol, seed=seed, draw=i,
                                        **{f"recall_{c}": r for c, r in
                                           per_class_recall(y[ev], p, classes).items()},
                                        **{f"n_eval_{c}": int((y[ev] == c).sum()) for c in classes}))
                if i < 50:   # distance from eval rows to the nearest drawn training row
                    dist = nearest_train_distance_m(lonlat[d], lonlat[ev])
                    leak.append(dict(dataset=name, protocol=protocol, seed=seed, draw=i,
                                     median_m=float(np.median(dist)),
                                     share_within_100m=float((dist <= 100).mean()),
                                     share_within_1280m=float((dist <= BUFFER_M).mean())))
            log.info("%s %s seed %d: %d draws, linear BA %.4f", name, protocol, seed, len(draws),
                     np.mean([s["balanced_accuracy"] for s in scores[-len(draws) * len(MODELS):]
                              if s["model"] == "linear"]))
    return pd.DataFrame(scores), pd.DataFrame(pcr), pd.DataFrame(leak)


def summarise(scores):
    g = scores.groupby(["dataset", "protocol", "model"])
    out = g[["balanced_accuracy", "accuracy", "macro_f1"]].mean().add_prefix("mean_")
    out["sd_over_draws_ba"] = g.balanced_accuracy.std()
    out["n_draws"] = g.size()
    out["n_eval"] = g.n_eval.mean()
    out = out.reset_index()
    out["olmoearth_reported_ba"] = [OLMOEARTH.get(d, {}).get(m, np.nan) / 100
                                    if p == "olmoearth_pooled" else np.nan
                                    for d, p, m in zip(out.dataset, out.protocol, out.model)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/zenodo_16585402/extracted/evaluation")
    ap.add_argument("--embeddings", default="data/embeddings/embeddings.parquet")
    ap.add_argument("--out", default="results/olmoearth_check")
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    files = {k: out / f"{k}.csv" for k in ("draws", "summary", "per_class", "leakage")}
    if any(f.exists() for f in files.values()) and not a.force:
        raise SystemExit(f"{out} already has results; pass --force to replace them")
    emb = pd.read_parquet(a.embeddings)
    parts = [run(name, a.root, emb, a.seeds) for name in DATASETS]
    scores = pd.concat([p[0] for p in parts], ignore_index=True)
    scores.to_csv(files["draws"], index=False)
    summarise(scores).to_csv(files["summary"], index=False)
    pc = pd.concat([p[1] for p in parts], ignore_index=True)
    pc.groupby(["dataset", "protocol"]).mean(numeric_only=True).drop(columns=["seed", "draw"]) \
      .reset_index().to_csv(files["per_class"], index=False)
    lk = pd.concat([p[2] for p in parts], ignore_index=True)
    lk.groupby(["dataset", "protocol"]).mean(numeric_only=True).drop(columns=["seed", "draw"]) \
      .reset_index().to_csv(files["leakage"], index=False)
    log.info("wrote %s", ", ".join(str(f) for f in files.values()))


if __name__ == "__main__":
    main()
