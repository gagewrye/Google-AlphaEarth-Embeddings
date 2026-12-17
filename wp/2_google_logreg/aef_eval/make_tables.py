"""Merge per-dataset results into the package's summary.csv and the comparison tables.

    python -m aef_eval.make_tables

Writes results/trials.csv (one row per dataset, model, labels per class and seed, with all
diagnostics), results/summary.csv (the shared team format), results/table_max.csv/.md (Google
reported vs our reproduction vs tuned probe, max trial) and results/table_lowshot.csv/.md.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .datasets import SPECS

SUMMARY_COLS = ["package", "model", "features", "split", "region", "seed", "n_labels", "metric",
                "value", "commit", "date", "notes"]
MODEL_NAMES = {"knn1": "knn_k1", "knn3": "knn_k3", "linear": "linear_lstsq",
               "tuned": "logreg_cv", "tuned_full_split": "logreg_cv_full_train_split",
               "dot_product": "change_dot_product_threshold"}
GAP_FLAG = 0.02


def load_trials(per_dataset):
    files = sorted(Path(per_dataset).glob("*.csv"))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def summary(trials):
    reg = trials.task == "regression"
    name = trials.model.map(MODEL_NAMES).where(~(reg & (trials.model == "tuned")), "ridge_cv")
    notes = ("labels_per_class=" + trials.n_per_class.astype(str)
             + np.where(trials.is_max, " (max trial)", "")
             + "; repeats=" + trials.repeats.astype(str)
             + "; n_train=" + trials.n_train.astype(str) + "; n_test=" + trials.n_test.astype(str)
             + np.where(trials.repeat_std.notna(), "; repeat_sd=" + trials.repeat_std.round(4).astype(str), "")
             + np.where(trials.boot_std.notna(), "; test_bootstrap_sd=" + trials.boot_std.round(4).astype(str), "")
             + np.where(trials.model == "dot_product", "; threshold chosen on test labels (Google's protocol)", ""))
    return pd.DataFrame({
        "package": "wp2", "model": name, "features": "alphaearth_annual_v1_64d",
        "split": "google_eval_fixed_train_test", "region": trials.dataset, "seed": trials.seed,
        "n_labels": trials.n_train, "metric": trials.metric, "value": trials.value.round(6),
        "commit": trials.commit, "date": trials.date, "notes": notes})[SUMMARY_COLS]


def over_seeds(trials):
    """Mean and spread over seeds for each dataset, model and label count."""
    g = trials.groupby(["dataset", "task", "metric", "model", "n_per_class", "is_max"], sort=False)
    out = g.agg(mean=("value", "mean"), seed_sd=("value", lambda v: v.std(ddof=1) if len(v) > 1 else np.nan),
                n_seeds=("seed", "nunique"), repeat_sd=("repeat_std", "mean"),
                boot_sd=("boot_std", "mean"), repeats=("repeats", "first"),
                n_train=("n_train", "first"), n_test=("n_test", "first"),
                n_dropped=("n_rows_dropped", "first")).reset_index()
    for m in ("linear", "knn1", "knn3"):
        if f"d_{m}" in trials:
            d = g.agg(**{f"d_{m}": (f"d_{m}", "mean"), f"d_{m}_sd": (f"d_{m}_sd", "mean")}).reset_index()
            out = out.merge(d, how="left")
    return out


def table_max(agg, fig, printed):
    rows = []
    figv = fig.set_index(["dataset", "model"]).value
    best_printed = printed[printed.model == "best"].set_index("dataset").value
    for name in SPECS:
        a = agg[(agg.dataset == name) & agg.is_max].set_index("model")
        if a.empty:
            continue
        r = {"dataset": name, "metric": a.metric.iloc[0], "n_per_class": int(a.n_per_class.max()),
             "n_test": int(a.n_test.iloc[0]), "google_best_printed": best_printed.get(name, np.nan)}
        for m in ("knn1", "knn3", "linear"):
            r[f"google_{m}"] = figv.get((name, m), np.nan)
            r[f"ours_{m}"] = a["mean"].get(m, np.nan)
            sd = a.repeat_sd.get(m, np.nan)
            r[f"ours_{m}_sd"] = sd if np.isfinite(sd) else a.boot_sd.get(m, np.nan)
            r[f"gap_{m}"] = r[f"ours_{m}"] - r[f"google_{m}"]
        gb = max(r[f"google_{m}"] for m in ("knn1", "knn3", "linear"))
        ours = {m: r[f"ours_{m}"] for m in ("knn1", "knn3", "linear")}
        ob = max(ours, key=ours.get)
        r.update(google_best_fig=gb, ours_best=ours[ob], ours_best_model=ob,
                 gap_best=ours[ob] - gb,
                 repro_within_2pt=bool(max(abs(r[f"gap_{m}"]) for m in ours) <= GAP_FLAG),
                 tuned=a["mean"]["tuned"], tuned_seed_sd=a.seed_sd["tuned"],
                 tuned_boot_sd=a.boot_sd["tuned"], tuned_repeat_sd=a.repeat_sd["tuned"],
                 tuned_minus_ours_best=a["mean"]["tuned"] - ours[ob],
                 tuned_minus_ours_best_sd=a[f"d_{ob}_sd"]["tuned"],
                 tuned_minus_ours_linear=a["d_linear"]["tuned"],
                 tuned_minus_ours_linear_sd=a["d_linear_sd"]["tuned"],
                 tuned_minus_google_best=a["mean"]["tuned"] - gb)
        if "tuned_full_split" in a.index:
            r.update(tuned_full_split=a["mean"]["tuned_full_split"],
                     tuned_full_split_seed_sd=a.seed_sd["tuned_full_split"],
                     tuned_full_split_n_train=int(a.n_train["tuned_full_split"]))
        if "dot_product" in a.index:
            r.update(google_dot_product=figv.get((name, "dot_product"), np.nan),
                     ours_dot_product=a["mean"]["dot_product"])
        rows.append(r)
    return pd.DataFrame(rows)


def table_lowshot(agg):
    rows = []
    for name in SPECS:
        for n in (1, 10):
            a = agg[(agg.dataset == name) & (agg.n_per_class == n) & ~agg.is_max].set_index("model")
            if a.empty:
                continue
            ours = {m: a["mean"][m] for m in ("knn1", "knn3", "linear") if m in a.index}
            ob = max(ours, key=ours.get)
            r = {"dataset": name, "metric": a.metric.iloc[0], "n_per_class": n,
                 "repeats": int(a.repeats.iloc[0]), "n_train": int(a.n_train.iloc[0])}
            for m in ("knn1", "knn3", "linear", "tuned"):
                r[m] = a["mean"].get(m, np.nan)
                r[f"{m}_seed_sd"] = a.seed_sd.get(m, np.nan)
                r[f"{m}_repeat_sd"] = a.repeat_sd.get(m, np.nan)
            r.update(best_google_method=ob, tuned_minus_best=r["tuned"] - ours[ob],
                     tuned_minus_best_paired_sd=a[f"d_{ob}_sd"]["tuned"],
                     tuned_minus_linear=a["d_linear"]["tuned"],
                     tuned_minus_linear_paired_sd=a["d_linear_sd"]["tuned"])
            rows.append(r)
    return pd.DataFrame(rows)


def _f(v, sd=None, signed=False):
    if v is None or not np.isfinite(v):
        return ""
    s = f"{v:+.3f}" if signed else f"{v:.3f}"
    return s + (f" ± {sd:.3f}" if sd is not None and np.isfinite(sd) else "")


def md_max(t):
    head = ("| Evaluation | Metric | n/class | Google kNN1 / kNN3 / linear (read from figure) | "
            "Ours kNN1 / kNN3 / linear | Largest gap | Tuned probe (± seed sd) | "
            "Tuned − our best Google method (± paired sd) | Tuned − Google best |")
    lines = [head, "|" + "---|" * 9]
    for r in t.itertuples():
        gaps = {m: getattr(r, f"gap_{m}") for m in ("knn1", "knn3", "linear")}
        worst = max(gaps, key=lambda m: abs(gaps[m]))
        flag = "" if r.repro_within_2pt else " **>2 pt**"
        lines.append(
            f"| {r.dataset} | {'R²' if r.metric == 'r2' else 'BA'} | {r.n_per_class} | "
            f"{_f(r.google_knn1)} / {_f(r.google_knn3)} / {_f(r.google_linear)} | "
            f"{_f(r.ours_knn1)} / {_f(r.ours_knn3)} / {_f(r.ours_linear)} | "
            f"{_f(gaps[worst], signed=True)} ({worst}){flag} | {_f(r.tuned, r.tuned_seed_sd)} | "
            f"{_f(r.tuned_minus_ours_best, r.tuned_minus_ours_best_sd, signed=True)} (vs {r.ours_best_model}) | "
            f"{_f(r.tuned_minus_google_best, signed=True)} |")
    return "\n".join(lines)


def md_lowshot(t):
    head = ("| Evaluation | Metric | n/class | Repeats | kNN1 | kNN3 | Linear (least squares) | "
            "Tuned probe | Tuned − best Google method (paired sd over draws) |")
    lines = [head, "|" + "---|" * 9]
    for r in t.itertuples():
        lines.append(
            f"| {r.dataset} | {'R²' if r.metric == 'r2' else 'BA'} | {r.n_per_class} | {r.repeats} | "
            f"{_f(r.knn1, r.knn1_seed_sd)} | {_f(r.knn3, r.knn3_seed_sd)} | "
            f"{_f(r.linear, r.linear_seed_sd)} | {_f(r.tuned, r.tuned_seed_sd)} | "
            f"{_f(r.tuned_minus_best, r.tuned_minus_best_paired_sd, signed=True)} (vs {r.best_google_method}) |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-dataset", default="results/per_dataset")
    ap.add_argument("--out", default="results")
    ap.add_argument("--figures", default="google_reported_figures.csv")
    ap.add_argument("--printed", default="google_reported_printed.csv")
    a = ap.parse_args()
    out = Path(a.out)
    trials = load_trials(a.per_dataset)
    trials.to_csv(out / "trials.csv", index=False)
    summary(trials).to_csv(out / "summary.csv", index=False)
    agg = over_seeds(trials)
    agg.to_csv(out / "by_model.csv", index=False)
    tm = table_max(agg, pd.read_csv(a.figures), pd.read_csv(a.printed))
    tm.to_csv(out / "table_max.csv", index=False)
    tl = table_lowshot(agg)
    tl.to_csv(out / "table_lowshot.csv", index=False)
    (out / "table_max.md").write_text(md_max(tm) + "\n", encoding="utf8")
    (out / "table_lowshot.md").write_text(md_lowshot(tl) + "\n", encoding="utf8")
    print(f"wrote {len(trials)} trial rows and the tables to {out}")


if __name__ == "__main__":
    main()
