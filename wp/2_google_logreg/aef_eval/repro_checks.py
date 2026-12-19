"""Checks on two protocol details the paper leaves open, run on the max trial of every evaluation.

    python -m aef_eval.repro_checks

1. Linear probe with and without an intercept. The paper calls its probe "pure-linear" and cites
   RidgeClassifier (which fits an intercept); the two readings differ.
2. kNN (k=3) tie-breaking: nearest neighbour (ours) vs lowest class index (what an argmax over
   class counts does).
Uses seed 0 and at most 20 training draws per evaluation. Writes results/repro_checks.csv.
"""
from __future__ import annotations

import argparse
import zlib

import numpy as np
import pandas as pd

from . import probes
from .datasets import SPECS, attach_embeddings, load_points, max_trial
from .run_eval import draw_indices


def linear_no_intercept(task, Xtr, ytr, Xte):
    Xtr, Xte = np.asarray(Xtr, dtype="float64"), np.asarray(Xte, dtype="float64")
    if task == "regression":
        return Xte @ np.linalg.lstsq(Xtr, np.asarray(ytr, dtype="float64"), rcond=None)[0]
    classes = np.unique(ytr)
    T = np.where(np.asarray(ytr)[:, None] == classes[None, :], 1.0, -1.0)
    return classes[(Xte @ np.linalg.lstsq(Xtr, T, rcond=None)[0]).argmax(1)]


def knn3_lowest_index(nbr_labels, n_classes):
    counts = np.zeros((len(nbr_labels), n_classes), dtype=np.int8)
    for j in range(3):
        np.add.at(counts, (np.arange(len(nbr_labels)), nbr_labels[:, j]), 1)
    return counts.argmax(1)


def run(root, emb, max_draws=20):
    rows = []
    for name, spec in SPECS.items():
        task = "regression" if spec.task == "regression" else "classification"
        X, df = attach_embeddings(load_points(root, name), emb, spec.task)
        tr, te = (df.split == "train").to_numpy(), (df.split == "test").to_numpy()
        y = df.label.to_numpy(dtype="float64" if task == "regression" else "int64")
        strata = df.partition.to_numpy() if task == "regression" else y
        n, reps = max_trial(root, name)
        rng = np.random.default_rng([0, zlib.crc32(name.encode()), n])   # same draws as run_eval
        res = []
        for _ in range(min(reps, max_draws)):
            d = draw_indices(strata[tr], n, rng)
            Xtr, ytr = X[tr][d], y[tr][d]
            r = {"linear_intercept": probes.score(task, y[te], probes.LeastSquares(task).fit(Xtr, ytr).predict(X[te])),
                 "linear_no_intercept": probes.score(task, y[te], linear_no_intercept(task, Xtr, ytr, X[te]))}
            if task == "classification":
                lab = ytr[probes.knn_neighbors(Xtr, X[te], 3)]
                r["knn3_tie_nearest"] = probes.score(task, y[te], probes.knn_vote(lab, 3, task))
                r["knn3_tie_lowest_index"] = probes.score(task, y[te], knn3_lowest_index(lab, int(y.max()) + 1))
            res.append(r)
        row = dict(dataset=name, n_per_class=n, draws=len(res), **pd.DataFrame(res).mean().round(4).to_dict())
        print(row)
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/zenodo_16585402/extracted/evaluation")
    ap.add_argument("--embeddings", default="data/embeddings/embeddings.parquet")
    ap.add_argument("--out", default="results/repro_checks.csv")
    a = ap.parse_args()
    run(a.root, pd.read_parquet(a.embeddings)).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
