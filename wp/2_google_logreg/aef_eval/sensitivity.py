"""How much does the fixed C matter when one label per class rules out cross-validation?

    python -m aef_eval.sensitivity --repeats 200

For every classification evaluation, fit the logistic probe at each C in the sweep grid on the
same one-label-per-class draws (seed 0) and score on the test split. This is a sensitivity check,
NOT a selection: the main results use C = probes.C_NO_CV, fixed before any of this was run.
Writes results/one_label_c_sensitivity.csv.
"""
from __future__ import annotations

import argparse
import zlib

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import probes
from .datasets import SPECS, attach_embeddings, load_points
from .run_eval import draw_indices

GRID = probes.C_GRID['raw']


def _one(Xtr, ytr, Xte, yte):
    return [probes.balanced_accuracy(yte, probes.ScaledLogReg('raw', C, None).fit(Xtr, ytr).predict(Xte))
            for C in GRID]


def run(root, emb, repeats, jobs, names=None):
    rows = []
    for name in names or SPECS:
        spec = SPECS[name]
        if spec.task == "regression":
            continue
        X, df = attach_embeddings(load_points(root, name), emb, spec.task)
        tr, te = (df.split == "train").to_numpy(), (df.split == "test").to_numpy()
        y = df.label.to_numpy()
        rng = np.random.default_rng([0, zlib.crc32(name.encode()), 1])   # same draws as run_eval
        draws = [draw_indices(y[tr], 1, rng) for _ in range(repeats)]
        out = np.array(Parallel(n_jobs=jobs)(
            delayed(_one)(X[tr][d].astype("float64"), y[tr][d], X[te], y[te]) for d in draws))
        for C, v in zip(GRID, out.mean(0)):
            rows.append(dict(dataset=name, C=C, balanced_accuracy=v, repeats=repeats,
                             is_main_setting=C == probes.C_NO_CV))
        print(name, dict(zip(GRID, out.mean(0).round(4))))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/zenodo_16585402/extracted/evaluation")
    ap.add_argument("--embeddings", default="data/embeddings/embeddings.parquet")
    ap.add_argument("--repeats", type=int, default=200)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--out", default="results/one_label_c_sensitivity.csv")
    a = ap.parse_args()
    run(a.root, pd.read_parquet(a.embeddings), a.repeats, a.jobs).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
