"""Run Google's trial groups plus the tuned probe on the released evaluations.

    python -m aef_eval.run_eval --seeds 0 1 2 --jobs 6 --wandb

For every evaluation and every (labels per class, repeats) pair in its `*_trial_groups.json`:
  knn1, knn3, linear  - Google's predictors (paper S18.1), the reproduction
  tuned               - logistic regression (ridge for the regression tasks) with the L2 strength
                        and class weight picked by cross-validation inside the drawn training labels
Each repeat draws `samples_n` training rows per class (per `partition` bin for regression) from
the fixed train split and scores on the whole fixed test split. Every model in a repeat sees the
same draw. One CSV per evaluation goes to results/per_dataset/; `make_tables` merges them.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import probes
from .datasets import SPECS, attach_embeddings, load_points, trial_groups

log = logging.getLogger("wp2.eval")
BOOT = 100   # bootstrap resamples of the test split for single-repeat trials (paper S18.4)


def draw_indices(strata, n, rng):
    """n rows per stratum without replacement (all rows of a stratum that has fewer)."""
    out = []
    for s in np.unique(strata):
        idx = np.flatnonzero(strata == s)
        out.append(idx if len(idx) <= n else rng.choice(idx, n, replace=False))
    return np.sort(np.concatenate(out))


def trial_plan(groups):
    """{(samples_n, repeats_n): set of Google model ids to run} from a trial_groups.json."""
    plan = {}
    for g in groups:
        mt = g["model_type"].replace("change_", "")
        if mt == "dot_product":
            continue
        model = f"knn{g['model_config']['k']}" if mt == "knn" else mt
        plan.setdefault((g["samples_n"], g["repeats_n"]), set()).add(model)
    return plan


def one_repeat(task, Xtr, ytr, Xte, yte, models, seed, keep_pred):
    """Scores of every model for one training draw. Test labels are used only for scoring."""
    res, pred = {}, {}
    ks = [int(m[3:]) for m in models if m.startswith("knn")]
    if ks:
        nbr = probes.knn_neighbors(Xtr, Xte, max(ks))
        for k in ks:
            pred[f"knn{k}"] = probes.knn_vote(ytr[nbr], k, task)
    if "linear" in models:
        pred["linear"] = probes.LeastSquares(task).fit(Xtr, ytr).predict(Xte)
    info = None
    if "tuned" in models:
        m, info = probes.fit_tuned(task, Xtr, ytr, seed)
        pred["tuned"] = m.predict(Xte)
    for k, p in pred.items():
        res[k] = probes.score(task, yte, p)
    return res, info, (pred if keep_pred else None)


def bootstrap_std(task, yte, pred, rng, b=BOOT):
    idx = rng.integers(0, len(yte), size=(b, len(yte)))
    return float(np.std([probes.score(task, yte[i], pred[i]) for i in idx], ddof=1))


def paired_bootstrap_std(task, yte, pred_a, pred_b, rng, b=BOOT):
    """Std of score(a) - score(b) over the same bootstrap resamples of the test split."""
    idx = rng.integers(0, len(yte), size=(b, len(yte)))
    return float(np.std([probes.score(task, yte[i], pred_a[i]) - probes.score(task, yte[i], pred_b[i])
                         for i in idx], ddof=1))


def run_dataset(name, root, emb, seeds, jobs=1, repeats_cap=None, full_split=True):
    spec = SPECS[name]
    task = "regression" if spec.task == "regression" else "classification"
    metric = "r2" if task == "regression" else "balanced_accuracy"
    raw = load_points(root, name)
    X, df = attach_embeddings(raw, emb, spec.task)
    tr, te = (df.split == "train").to_numpy(), (df.split == "test").to_numpy()
    y = df.label.to_numpy(dtype="float64" if task == "regression" else "int64")
    strata = df.partition.to_numpy() if task == "regression" else y
    Xtr, ytr, str_tr, Xte, yte = X[tr], y[tr], strata[tr], X[te], y[te]
    base = {"dataset": name, "task": spec.task, "metric": metric,
            "n_train_split": int(tr.sum()), "n_test": int(te.sum()),
            "n_rows_released": len(raw), "n_rows_dropped": len(raw) - len(df)}
    log.info("%s: %d train / %d test rows, %d dropped (no embedding)", name, tr.sum(), te.sum(),
             len(raw) - len(df))
    rows = []
    plan = trial_plan(trial_groups(root, name))
    n_max = max(n for n, _ in plan)
    for seed in seeds:
        for (n, reps), gmodels in sorted(plan.items()):
            t0 = time.time()
            reps_run = min(reps, repeats_cap) if repeats_cap else reps
            rng = np.random.default_rng([seed, zlib.crc32(name.encode()), n])
            draws = [draw_indices(str_tr, n, rng) for _ in range(reps_run)]
            models = sorted(gmodels | {"tuned"})
            keep = reps_run == 1
            out = Parallel(n_jobs=jobs if reps_run > 1 else 1)(
                delayed(one_repeat)(task, Xtr[d], ytr[d], Xte, yte, models, seed, keep)
                for d in draws)
            brng = np.random.default_rng([seed, 99])
            for m in models:
                vals = np.array([o[0][m] for o in out])
                row = dict(base, model=m, n_per_class=n, is_max=n == n_max, seed=seed,
                           repeats=reps_run, repeats_google=reps, n_train=int(len(draws[0])),
                           value=float(vals.mean()),
                           repeat_std=float(vals.std(ddof=1)) if len(vals) > 1 else np.nan,
                           boot_std=bootstrap_std(task, yte, out[0][2][m], brng) if keep else np.nan,
                           chosen="")
                if m == "tuned":
                    c = Counter(f"{o[1]['scale']}|{o[1]['C']:g}|{o[1]['class_weight']}" for o in out)
                    row["chosen"] = json.dumps(dict(sorted(c.items())))
                    row["cv_folds"] = out[0][1]["cv_folds"]
                    # paired difference tuned - Google's model: over the same training draws,
                    # or over the same bootstrap resamples of the test split for one-repeat trials
                    for g in sorted(gmodels):
                        d = vals - np.array([o[0][g] for o in out])
                        row[f"d_{g}"] = float(d.mean())
                        row[f"d_{g}_sd"] = (float(d.std(ddof=1)) if len(d) > 1 else
                                            paired_bootstrap_std(task, yte, out[0][2]["tuned"],
                                                                 out[0][2][g], brng))
                rows.append(row)
            log.info("%s seed %d n=%d x%d: %s (%.0fs)", name, seed, n, reps_run,
                     {m: round(float(np.mean([o[0][m] for o in out])), 4) for m in models},
                     time.time() - t0)
        # Tuned probe on the whole train split, where the split is not class-balanced: the only
        # setting in which the class-weight sweep is not degenerate.
        counts = np.unique(str_tr, return_counts=True)[1]
        if full_split and task == "classification" and counts.min() != counts.max():
            m, info = probes.fit_logreg_cv(Xtr, ytr, seed)
            pred = m.predict(Xte)
            rows.append(dict(base, model="tuned_full_split", n_per_class=int(counts.min()),
                             is_max=True, seed=seed, repeats=1, repeats_google=0, n_train=len(ytr),
                             value=probes.score(task, yte, pred), repeat_std=np.nan,
                             boot_std=bootstrap_std(task, yte, pred, np.random.default_rng([seed, 99])),
                             chosen=json.dumps({f"{info['scale']}|{info['C']:g}|{info['class_weight']}": 1}),
                             cv_folds=info["cv_folds"]))
            log.info("%s seed %d full split (%d rows): %.4f %s", name, seed, len(ytr),
                     rows[-1]["value"], rows[-1]["chosen"])
    if spec.task == "change":   # Google's unsupervised trial; threshold picked on test by design
        s, thr, _ = probes.change_dot_product(Xte, yte)
        rows.append(dict(base, model="dot_product", n_per_class=0, is_max=True, seed=0, repeats=1,
                         repeats_google=1, n_train=0, value=s, repeat_std=np.nan,
                         boot_std=np.nan, chosen=json.dumps({"threshold": thr})))
    return pd.DataFrame(rows)


def log_wandb(df, name, seed, commit):
    import wandb
    d = df[(df.seed == seed) & (df.model != "dot_product")]
    run = wandb.init(project="alphaearth-mangrove-paper", group="wp2", job_type="probe-eval",
                     name=f"wp2-{name}-seed{seed}", reinit="finish_previous",
                     settings=wandb.Settings(init_timeout=180),
                     config={"dataset": name, "seed": seed, "commit": commit,
                             "C_grid": {k: list(v) for k, v in probes.C_GRID.items()},
                             "ridge_grid": probes.RIDGE_GRID},
                     notes=(f"WP2: does a CV-tuned linear probe beat Google's kNN and least-squares "
                            f"probes on the released {name} evaluation (AlphaEarth annual embeddings)?"))
    run.summary.update({f"{r.metric}/{r.model}/n{r.n_per_class}": r.value for r in d.itertuples()})
    run.finish()


def sync_wandb(out):
    """Log one W&B run per (evaluation, seed) from the per-dataset CSVs, skipping runs that
    already exist. Kept apart from the evaluation so a W&B outage cannot lose results."""
    import wandb
    api = wandb.Api(timeout=60)
    path = f"{api.default_entity}/alphaearth-mangrove-paper"
    try:
        have = {r.name for r in api.runs(path, filters={"group": "wp2"}) if r.state == "finished"}
    except Exception:  # noqa: BLE001 - project may not exist yet
        have = set()
    for f in sorted(Path(out).glob("*.csv")):
        df = pd.read_csv(f)
        for seed in sorted(df.seed.unique()):
            if f"wp2-{f.stem}-seed{seed}" in have:
                continue
            for attempt in range(4):
                try:
                    log_wandb(df, f.stem, int(seed), str(df.commit.iloc[0]))
                    break
                except Exception as e:  # noqa: BLE001
                    log.warning("W&B %s seed %s failed (%s), attempt %d", f.stem, seed, str(e)[:80], attempt)
                    time.sleep(20 * (attempt + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/zenodo_16585402/extracted/evaluation")
    ap.add_argument("--embeddings", default="data/embeddings/embeddings.parquet")
    ap.add_argument("--out", default="results/per_dataset")
    ap.add_argument("--datasets", nargs="*", choices=list(SPECS), default=list(SPECS))
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--repeats-cap", type=int, help="cap repeats per trial (smoke tests only)")
    ap.add_argument("--commit", default="")
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    emb = pd.read_parquet(a.embeddings)
    for name in a.datasets:
        f = out / f"{name}.csv"
        if f.exists() and not a.force:
            log.info("%s: exists, skipping", name)
            continue
        df = run_dataset(name, a.root, emb, a.seeds, a.jobs, a.repeats_cap)
        df["commit"] = a.commit
        df["date"] = time.strftime("%Y-%m-%d")
        df.to_csv(f, index=False)
    if a.wandb:
        sync_wandb(out)


if __name__ == "__main__":
    main()
