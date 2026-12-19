"""
WP4 tables from the fold files written by run_loro.py.

  python wp/4_loro/aggregate.py [--results wp/4_loro/results] [--readme-results results]

Writes into <results>:
  summary.csv        shared WP schema, one row per model, seed, split, region and metric
  per_region.csv     mean, std and seed count per model and held-out region (IoU, balanced acc.)
  overall.csv        per model: mean over regions for each seed, then mean and std over seeds
  ranking.csv        per region: model ranks, seed agreement, agreement with the overall ranking
  readme_check.csv   our folds against the 4-region LORO numbers checked in under results/
  tables.md          the same tables as markdown

Balanced accuracy is binary (mangrove vs everything else): (recall + specificity) / 2, rebuilt
from each fold's stored mangrove precision, recall, mangrove pixel count and valid pixel count.
"""
import argparse
import itertools
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ["package", "model", "features", "split", "region", "seed", "n_labels", "metric", "value",
           "commit", "date", "notes"]
METRICS = ["mangrove_iou", "balanced_accuracy", "mangrove_ap", "mangrove_f1"]
SPLIT = {"all11": "loro", "orig4": "loro_orig4"}
# results folder (seed suffix stripped) -> model label; shared with results/model_comparison
FOLDER_MODEL = {
    "pixel_knn": "knn", "pixel_logreg": "logreg", "pixel_mlp": "pixel_mlp",
    "loro_mlp_h128-64": "mlp_h128-64", "loro_mlp_h128-64_bn_do0.1": "mlp_h128-64_bn_do0.1",
    "loro_fcn_rf1": "fcn_rf1", "loro_fcn": "fcn_rf63", "loro": "segformer",
}
ORDER = ["knn", "logreg", "pixel_mlp", "mlp_h128-64", "mlp_h128-64_bn_do0.1", "fcn_rf1", "fcn_rf63",
         "segformer"]
ORIG4 = ["everglades", "jamaica", "mekong", "sundarbans"]


def balanced_accuracy(m):
    """Binary mangrove balanced accuracy from a fold's stored metrics (nan if not recoverable)."""
    pos, n = m["mangrove_px"], m["valid_px"]
    neg = n - pos
    if pos == 0 or neg == 0:
        return float("nan")
    tp = m["mangrove_recall"] * pos
    if tp == 0:   # precision is 0 whether or not there are false positives, so they are unknown
        return float("nan")
    fp = tp / m["mangrove_precision"] - tp
    return float((tp / pos + (neg - fp) / neg) / 2)


def parse_folder(name):
    """'loro_fcn_rf1_s2' -> ('fcn_rf1', 2). Unsuffixed folders are seed 0 (compare-pixel) or the
    config seed (train-seg without --seed), which the fold json overrides."""
    m = re.fullmatch(r"(.*?)(?:_s(\d+))?", name)
    base, seed = m.group(1), int(m.group(2)) if m.group(2) else 0
    return FOLDER_MODEL.get(base), seed


def load_folds(runs_dir):
    """Every holdout_<region>.json under runs_dir/<folder>/ -> long frame of fold metrics."""
    rows = []
    for js in sorted(Path(runs_dir).glob("*/holdout_*.json")):
        model, seed = parse_folder(js.parent.name)
        if model is None:
            continue
        d = json.loads(js.read_text())
        if "config" in d and d["config"].get("seed") is not None:
            seed = d["config"]["seed"]
        info = d.get("model_info", {})
        for region, m in d["test"].items():
            rows.append(dict(model=model, seed=seed, region=region, folder=js.parent.name,
                             train_px=info.get("train_px"), train_chips=d.get("train_chips"),
                             params=info.get("params"), mangrove_frac=m["mangrove_px"] / max(m["valid_px"], 1),
                             balanced_accuracy=balanced_accuracy(m),
                             **{k: m[k] for k in ("mangrove_iou", "mangrove_ap", "mangrove_f1",
                                                  "mangrove_precision", "mangrove_recall", "miou")}))
    return pd.DataFrame(rows)


def to_summary(folds, split, timing=None):
    """Fold frame -> rows in the shared summary.csv schema."""
    meta = {}
    if timing is not None and len(timing):
        for t in timing.itertuples():
            meta[(t.folder, t.region)] = (t.commit, t.date)
    rows = []
    for f in folds.itertuples():
        commit, date = meta.get((f.folder, f.region), ("", ""))
        if pd.notna(f.train_px):
            n_labels, notes = int(f.train_px), "n_labels = training pixels"
        else:
            n_labels, notes = "", f"dense labels on {int(f.train_chips)} training chips"
        for metric in METRICS:
            v = getattr(f, metric)
            note = notes + ("; mangrove vs rest" if metric == "balanced_accuracy" else "")
            rows.append(dict(package="wp4", model=f.model, features="alphaearth_64", split=split,
                             region=f.region, seed=f.seed, n_labels=n_labels, metric=metric,
                             value=v, commit=commit, date=date, notes=note))
    return pd.DataFrame(rows, columns=COLUMNS)


def _models(df):
    return [m for m in ORDER if m in set(df.model)]


def per_region(folds):
    g = folds.groupby(["model", "region"])
    out = g.agg(iou_mean=("mangrove_iou", "mean"), iou_std=("mangrove_iou", "std"),
                bacc_mean=("balanced_accuracy", "mean"), bacc_std=("balanced_accuracy", "std"),
                seeds=("seed", "nunique")).reset_index()
    out["model"] = pd.Categorical(out.model, _models(folds))
    return out.sort_values(["model", "region"]).reset_index(drop=True)


def overall(folds, regions=None):
    """Per model: mean over regions within each seed, then mean and std over seeds (what
    compare-seg reports). Only seeds with every region present count. Also the spread across
    regions and the weakest region, from seed-mean scores."""
    if regions is not None:
        folds = folds[folds.region.isin(regions)]
    n_regions = folds.region.nunique()
    rows = []
    for model in _models(folds):
        f = folds[folds.model == model]
        full = f.groupby("seed").filter(lambda s: s.region.nunique() == n_regions)
        if full.empty:
            continue
        by_seed = full.groupby("seed")[["mangrove_iou", "balanced_accuracy"]].mean()
        by_region = full.groupby("region").mangrove_iou.mean()
        rows.append(dict(model=model, iou_mean=by_seed.mangrove_iou.mean(),
                         iou_std_seeds=by_seed.mangrove_iou.std(),
                         bacc_mean=by_seed.balanced_accuracy.mean(),
                         bacc_std_seeds=by_seed.balanced_accuracy.std(),
                         iou_std_regions=by_region.std(), iou_min=by_region.min(),
                         worst_region=by_region.idxmin(), seeds=len(by_seed), regions=n_regions))
    return pd.DataFrame(rows)


def _spearman(a, b):
    a, b = pd.Series(a).rank(), pd.Series(b).rank()
    if len(a) < 2 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def ranking(folds):
    """Per held-out region: models ordered by seed-mean IoU, the lead of the best over the second
    and whether it exceeds twice the median seed std, agreement of the region's ordering with the
    all-region ordering (Spearman), and, among the models that have every seed, the best model
    in each seed and the mean pairwise Spearman of the per-seed orderings."""
    models = _models(folds)
    piv_all = folds.groupby(["model", "region"]).mangrove_iou.mean().unstack("region").reindex(models)
    global_score = piv_all.mean(axis=1)
    all_seeds = sorted(folds.seed.unique())
    rows = []
    for region in sorted(folds.region.unique()):
        f = folds[folds.region == region]
        seeds = f.pivot_table(index="model", columns="seed", values="mangrove_iou").reindex(models)
        seeds = seeds.reindex(columns=all_seeds).dropna(axis=0, how="any")
        mean = piv_all[region].dropna().sort_values(ascending=False)
        pairs = [_spearman(seeds[a], seeds[b]) for a, b in itertools.combinations(seeds.columns, 2)]
        std = f.groupby("model").mangrove_iou.std().reindex(mean.index)
        med = float(std.median()) if std.notna().any() else float("nan")
        lead = float(mean.iloc[0] - mean.iloc[1]) if len(mean) > 1 else float("nan")
        rows.append(dict(
            region=region, order=" > ".join(mean.index), best=mean.index[0], worst=mean.index[-1],
            best_iou=mean.iloc[0], worst_iou=mean.iloc[-1], spread=mean.iloc[0] - mean.iloc[-1],
            lead_over_second=lead, median_seed_std=med,
            lead_exceeds_2std=bool(lead > 2 * med) if med == med else False,
            agreement_with_overall=_spearman(mean, global_score.reindex(mean.index)),
            multi_seed_models=" ".join(seeds.index),
            best_by_seed=" ".join(seeds[s].idxmax() for s in seeds.columns) if len(seeds) else "",
            seed_rank_agreement=float(np.nanmean(pairs)) if pairs and len(seeds) > 1 else float("nan")))
    return pd.DataFrame(rows)


def readme_check(ours_by_set, readme_runs):
    """Compare with the checked-in 4-region LORO folds (results/model_comparison). Mean over the
    seeds each side has; `matched` compares only seeds present on both sides."""
    ref = load_folds(readme_runs)
    if ref.empty:
        return pd.DataFrame()
    rows = []
    for name, ours in ours_by_set.items():
        if ours.empty:
            continue
        for model in _models(ours):
            for region in ORIG4 + ["mean4"]:
                def pick(df):
                    d = df[df.model == model]
                    if region != "mean4":
                        return d[d.region == region]
                    return d[d.region.isin(ORIG4)]
                o, r = pick(ours), pick(ref)
                if o.empty or r.empty:
                    continue
                if region == "mean4":   # mean of per-region seed means, regions weighted equally
                    ov, rv = (x.groupby("region").mangrove_iou.mean() for x in (o, r))
                    if len(ov) < 4 or len(rv) < 4:
                        continue
                    ov, rv = ov.mean(), rv.mean()
                else:
                    ov, rv = o.mangrove_iou.mean(), r.mangrove_iou.mean()
                both = sorted(set(o.seed) & set(r.seed))
                md = (o[o.seed.isin(both)].mangrove_iou.mean() - r[r.seed.isin(both)].mangrove_iou.mean()
                      if both and region != "mean4" else float("nan"))
                rows.append(dict(train_set=name, model=model, region=region, ours=ov, readme=rv,
                                 diff=ov - rv, abs_gt_0_03=bool(abs(ov - rv) > 0.03),
                                 our_seeds=" ".join(map(str, sorted(set(o.seed)))),
                                 readme_seeds=" ".join(map(str, sorted(set(r.seed)))),
                                 matched_seed_diff=md))
    return pd.DataFrame(rows)


def jamaica_logreg(sets, readme_results=None):
    """Logistic regression with Jamaica held out, by training set: settles the README's 0.575."""
    rows = []
    label = {"orig4": "the 3 other original regions (README protocol), today's chips",
             "all11": "the 10 other regions, today's chips"}
    if readme_results:
        ref = load_folds(Path(readme_results) / "model_comparison")
        if len(ref):
            sets = {"readme": ref, **sets}
            label["readme"] = "the 3 other original regions, checked-in README folds"
    for k in ("readme", "orig4", "all11"):
        if k not in sets:
            continue
        f = sets[k][(sets[k].model == "logreg") & (sets[k].region == "jamaica")]
        if len(f):
            rows.append(dict(trained_on=label[k], train_px=int(f.train_px.mean()),
                             jamaica_iou=f.mangrove_iou.mean(), std=f.mangrove_iou.std(),
                             precision=f.mangrove_precision.mean(), recall=f.mangrove_recall.mean(),
                             seeds=f.seed.nunique()))
    if not rows:
        return []
    return ["## Logistic regression, Jamaica held out: trained on 3 regions vs trained on 10\n",
            "The README's Jamaica weakness for logistic regression (0.575) belongs to the 3-region "
            "training set. With 10 training regions it disappears.\n", _md(pd.DataFrame(rows)), ""]


def _md(df, floatfmt="{:.3f}"):
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else floatfmt.format(v))
    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns)
    body = "\n".join("| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False))
    return head + "\n" + body


def region_table(pr, value="iou"):
    """model x region cells 'mean ± std'."""
    pr = pr.copy()
    pr["cell"] = [f"{m:.3f} ± {s:.3f}" if pd.notna(s) else f"{m:.3f}"
                  for m, s in zip(pr[f"{value}_mean"], pr[f"{value}_std"])]
    t = pr.pivot(index="model", columns="region", values="cell")
    return t.reindex([m for m in ORDER if m in t.index]).reset_index()


def run(results_dir, readme_results=None):
    results_dir = Path(results_dir)
    timing = (pd.read_csv(results_dir / "timing.csv") if (results_dir / "timing.csv").exists()
              else None)
    sets = {k: load_folds(results_dir / "runs" / k) for k in SPLIT}
    sets = {k: v for k, v in sets.items() if not v.empty}
    if not sets:
        raise SystemExit(f"No folds under {results_dir / 'runs'}.")
    summary = pd.concat([to_summary(f, SPLIT[k], None if timing is None else
                                    timing[timing.train_set == k]) for k, f in sets.items()])
    summary.to_csv(results_dir / "summary.csv", index=False)
    md = ["# WP4 tables (generated by aggregate.py; do not edit)\n"]
    md += jamaica_logreg(sets, readme_results)
    for k, folds in sets.items():
        sfx = "" if k == "all11" else f"_{k}"
        pr = per_region(folds)
        pr.to_csv(results_dir / f"per_region{sfx}.csv", index=False)
        ov = overall(folds)
        ov.to_csv(results_dir / f"overall{sfx}.csv", index=False)
        rk = ranking(folds)
        rk.to_csv(results_dir / f"ranking{sfx}.csv", index=False)
        md += [f"## {SPLIT[k]}: overall (mean over regions per seed, then mean and std over seeds)\n",
               _md(ov), f"\n## {SPLIT[k]}: mangrove IoU per held-out region (mean ± std over seeds)\n",
               _md(region_table(pr)),
               f"\n## {SPLIT[k]}: balanced accuracy, mangrove vs rest (mean ± std over seeds)\n",
               _md(region_table(pr, "bacc")), f"\n## {SPLIT[k]}: model ranking per region\n",
               _md(rk[["region", "order", "spread", "lead_over_second", "median_seed_std",
                       "lead_exceeds_2std", "agreement_with_overall", "best_by_seed",
                       "seed_rank_agreement"]]), ""]
        if k == "all11":
            o4 = overall(folds, ORIG4)
            o4.to_csv(results_dir / "overall_all11_on_orig4.csv", index=False)
            md += ["## loro (train on 10): overall over the README's 4 held-out regions only\n",
                   _md(o4), ""]
    if readme_results:
        rc = readme_check(sets, Path(readme_results) / "model_comparison")
        if len(rc):
            rc.to_csv(results_dir / "readme_check.csv", index=False)
            md += ["## Check against the checked-in 4-region LORO numbers\n", _md(rc), ""]
    (results_dir / "tables.md").write_text("\n".join(md), encoding="utf-8")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--results", default=str(Path(__file__).parent / "results"))
    ap.add_argument("--readme-results", default=str(Path(__file__).resolve().parents[2] / "results"))
    a = ap.parse_args()
    s = run(a.results, a.readme_results)
    print(f"{len(s)} rows -> {Path(a.results) / 'summary.csv'}")
    print((Path(a.results) / "tables.md").read_text(encoding="utf-8"))
