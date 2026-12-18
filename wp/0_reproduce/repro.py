"""WP0 helpers: read a results tree (the repo's committed `results/` or this package's regenerated
`wp/0_reproduce/results/`) and turn it into

  claims(results_dir)        every number quoted in README.md / results/README.md, recomputed
                             from the CSVs with one function per number, so the committed and the
                             regenerated trees are aggregated by exactly the same code
  summary_rows(results_dir)  the team-wide summary.csv rows (one per model, seed, split, metric)
  rf_table(model_dir)        receptive-field runs in the schema of the W&B export
                             (results/receptive_field/rf_runs.csv), built from local run folders

Nothing here trains or touches Earth Engine.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

R4 = ["everglades", "jamaica", "mekong", "sundarbans"]
SUMMARY_COLUMNS = ["package", "model", "features", "split", "region", "seed", "n_labels", "metric",
                   "value", "commit", "date", "notes"]
NAN = float("nan")


# ------------------------------------------------------------------ small readers
def _csv(path):
    path = Path(path)
    return pd.read_csv(path) if path.exists() else None


def run_summary(res, run):
    return _csv(Path(res) / "model_comparison" / run / "summary.csv")


def run_mean(res, run, col="mangrove_iou", region=None):
    """Mean of `col` over a run's test regions (or one region). NaN if the run is missing."""
    s = run_summary(res, run)
    if s is None or col not in s:
        return NAN
    if region:
        s = s[s.region == region]
    return float(s[col].mean()) if len(s) else NAN


def seeds(res, runs, col="mangrove_iou", region=None):
    """Per-run means for a list of run folders (one per seed)."""
    return np.array([run_mean(res, r, col, region) for r in runs], float)


def _mean(v):
    v = np.asarray(v, float)
    return float(v.mean()) if len(v) and not np.isnan(v).any() else NAN


def _sd(v):
    v = np.asarray(v, float)
    return float(v.std(ddof=1)) if len(v) > 1 and not np.isnan(v).any() else NAN


def balanced_accuracy(precision, recall, mangrove_px, valid_px):
    """Binary (mangrove vs rest) balanced accuracy from the columns train-seg / compare-pixel
    write. TP = recall * P, FP = TP / precision - TP, specificity = 1 - FP / N."""
    pos, neg = float(mangrove_px), float(valid_px) - float(mangrove_px)
    if pos <= 0 or neg <= 0:
        return NAN
    tp = recall * pos
    fp = tp / precision - tp if precision > 0 else 0.0
    return 0.5 * (recall + 1.0 - fp / neg)


# ------------------------------------------------------------------ run groups
FCN630 = [f"loro_fcn_s{s}" for s in (0, 1, 2)]
FCN10 = [f"loro_fcn_rf1_s{s}" for s in (0, 1, 2)]
PIXMLP = ["pixel_mlp", "pixel_mlp_s1", "pixel_mlp_s2"]
P_FCN = [f"pooled_fcn_rf1_no_mexpac_s{s}" for s in (0, 1, 2)]
P_MLP = [f"pooled_mlp_h128-64_bn_do0.1_no_mexpac_s{s}" for s in (0, 1, 2)]
P_MLP_NOREG = [f"pooled_mlp_h128-64_no_mexpac_s{s}" for s in (0, 1, 2)]
P_LOGREG = [f"pooled_pixel_logreg_no_mexpac_s{s}" for s in (0, 1, 2)]


def _baja(res, runs, col):
    g = _csv(Path(res) / "generalization" / "baja_north.csv")
    if g is None:
        return NAN
    v = [g[g.run == r][col].mean() for r in runs]
    return _mean(v)


def _baja_pixel(res, model, col, split="all_10"):
    g = _csv(Path(res) / "generalization" / "baja_north_pixel.csv")
    if g is None:
        return NAN
    g = g[(g.run == f"pixel_{model}") & (g.split == split) & g.seed.isin([0, 1, 2])]
    return float(g[col].mean()) if len(g) == 3 else NAN


def _rf(res, group, rf_m=None):
    rf = _csv(Path(res) / "receptive_field" / "rf_runs.csv")
    if rf is None:
        return NAN
    g = rf[rf.group == group]
    if rf_m is not None:
        g = g[g.rf_m == rf_m]
    return float(g.mangrove_iou.mean()) if len(g) else NAN


def _context(res, col, how):
    """Largest / smallest mean-over-seeds difference to the per-pixel baseline, over contexts."""
    c = _csv(Path(res) / "context" / "mlp_context.csv")
    if c is None or col not in c:
        return NAN
    m = c.groupby(c.context.astype(str))[col].mean()
    if "none" not in m or len(m) < 2:
        return NAN
    d = m.drop("none") - m["none"]
    return float(d.max() if how == "max" else d.min())


def change_dir(res, *names):
    for n in names:
        d = Path(res) / "change" / n
        if (d / "summary.csv").exists():
            return d
    return None


def _chg(res, names, method, col):
    """One cell of a change run's summary (region == all). method "best" = best learned
    forecaster on that column."""
    d = change_dir(res, *([names] if isinstance(names, str) else names))
    if d is None:
        return NAN
    s = pd.read_csv(d / "summary.csv")
    s = s[s.region == "all"]
    if col not in s:
        return NAN
    if method == "best":
        s = s[s.method.str.startswith("next_")]
        return float(s[col].max()) if len(s) else NAN
    s = s[s.method == method]
    return float(s[col].iloc[0]) if len(s) else NAN


def _chg_gmw_max(res):
    """Highest mangrove gain / loss AP of any embedding-only forecaster on GMW labels (forecast
    2020). Runs written before the gain / loss columns existed are skipped."""
    keep = ["classify_current", "extrapolate_embedding", "next_class", "next_class_emb_aux",
            "next_embedding", "next_class_given_probs"]
    out = []
    for n in ("change_k1_s0", "change_k2_s0", "change_k1_gmwonly_s0", "change_k2_gmwonly_s0"):
        d = change_dir(res, n)
        if d is None:
            continue
        s = pd.read_csv(d / "summary.csv")
        if "gain_ap" not in s or "loss_ap" not in s:
            continue
        s = s[(s.region == "all") & s.method.isin(keep)]
        out.append(np.nanmax(s[["gain_ap", "loss_ap"]].values))
    return float(max(out)) if out else NAN


def _transition_share(res, src, dst):
    d = change_dir(res, "change_model_k2_y2025_s0", "change_model_k2_s0")
    if d is None or not (d / "transitions.csv").exists():
        return NAN
    t = pd.read_csv(d / "transitions.csv")
    t = t[t.method == t.method.iloc[0]]
    tot = t.true_px.sum()
    return float(t[(t.src == src) & (t.dst == dst)].true_px.sum() / tot) if tot else NAN


def _robust(res, method, year, col):
    v = [_chg(res, f"change_logreg_k2_y{year}_s{s}", method, col) for s in (0, 1, 2)]
    return _mean(v)


def _variants(res):
    return _csv(Path(res) / "change" / "variants.csv")


def _var_mean(res, variant, method, col):
    v = _variants(res)
    if v is None:
        return NAN
    g = v[(v.variant == variant) & (v.method == method)][col].dropna()
    return float(g.mean()) if len(g) else NAN


def _var_delta(res, variant, method, col):
    v = _variants(res)
    if v is None:
        return NAN
    key = ["test_year", "seed"]
    a = v[(v.variant == variant) & (v.method == method)].set_index(key)[col]
    b = v[(v.variant == "base") & (v.method == method)].set_index(key)[col]
    d = (a - b.reindex(a.index)).dropna()
    return float(d.mean()) if len(d) else NAN


def _report(res, name, folder="change_report"):
    return _csv(Path(res) / folder / name)


def _skill(res, target, method, pct=10, folder="change_report"):
    s = _report(res, "skill.csv", folder)
    if s is None:
        return NAN
    g = s[(s.target == target) & (s.method == method) & (s.flagged_pct == pct)]
    return float(g.caught_pct.iloc[0]) if len(g) else NAN


def _cell(res, name, key_col, key, col, folder="change_report"):
    t = _report(res, name, folder)
    if t is None or col not in t:
        return NAN
    g = t[t[key_col] == key]
    return float(g[col].iloc[0]) if len(g) else NAN


def _calib_ratio(res, how, folder="change_report"):
    t = _report(res, "calibration.csv", folder)
    if t is None:
        return NAN
    r = t[t.region != "all"].loss_ratio
    return float(r.min() if how == "min" else r.max())


def _conf(res, case_prefix, conf_bin, col):
    t = _report(res, "storm_damage_by_confidence.csv")
    if t is None:
        return NAN
    g = t[t.case.str.startswith(case_prefix) & (t.conf_bin == conf_bin)]
    return float(g[col].iloc[0]) if len(g) else NAN


def _knn(res, how):
    t = _csv(Path(res) / "calibration" / "knn_k_sweep.csv")
    if t is None:
        return NAN
    m = t[(t.weight == "uniform") & (t.k >= 5)].groupby("k").iou.mean()
    return float(m.min() if how == "min" else m.max())


def _calibration(res, model, variant, holdout=None):
    t = _csv(Path(res) / "calibration" / "calibration.csv")
    if t is None:
        return NAN
    g = t[(t.model == model) & (t.variant == variant)]
    if holdout:
        g = g[g.holdout == holdout]
    return float(g.iou.mean()) if len(g) else NAN


# ------------------------------------------------------------------ the README numbers
# (id, where it is quoted, what it is, README value, scale, function of the results dir)
# scale: "unit" = IoU / AP / share on 0-1 (tolerances 0.01 and 0.03 apply directly);
#        "pct"  = percent, compared after dividing by 100; "rel" = hectares etc., relative gap;
#        "max"  = the README gives an upper bound, only an excess counts as a gap.
def _claims():
    c = []
    add = lambda *a: c.append(a)
    M, RM = "README 2.1", "results/README 1"
    add("loro.fcn630", f"{M}, {RM}", "dilated FCN 630 m, LORO mean IoU, seeds 0-2", 0.845, "unit",
        lambda r: _mean(seeds(r, FCN630)))
    add("loro.fcn10", f"{M}, {RM}", "per-pixel FCN 10 m, LORO mean IoU, seeds 0-2", 0.834, "unit",
        lambda r: _mean(seeds(r, FCN10)))
    add("loro.segformer", f"{M}, {RM}", "SegFormer-B0, LORO mean IoU, seed 42", 0.832, "unit",
        lambda r: run_mean(r, "loro"))
    add("loro.logreg", f"{M}, {RM}", "logistic regression, LORO mean IoU, seed 0", 0.825, "unit",
        lambda r: run_mean(r, "pixel_logreg"))
    add("loro.pixel_mlp", f"{M}, {RM}", "pixel MLP 128-64 (sklearn), LORO mean IoU, seeds 0-2", 0.824,
        "unit", lambda r: _mean(seeds(r, PIXMLP)))
    for i, (run, v) in enumerate(zip(PIXMLP, (0.845, 0.775, 0.852))):
        add(f"loro.pixel_mlp.s{i}", "SPEC context (0.775-0.852 by seed)",
            f"pixel MLP, LORO mean IoU, seed {i}", v, "unit", lambda r, run=run: run_mean(r, run))
    add("loro.knn", f"{M}, {RM}", "kNN k=5, LORO mean IoU, seed 0", 0.758, "unit",
        lambda r: run_mean(r, "pixel_knn"))
    add("loro.logreg.jamaica", f"{M} text, {RM}", "logistic regression, Jamaica held out", 0.575, "unit",
        lambda r: run_mean(r, "pixel_logreg", region="jamaica"))
    add("loro.fcn630.jamaica", RM, "dilated FCN, Jamaica held out (README: 0.77-0.79)", 0.78, "unit",
        lambda r: _mean(seeds(r, FCN630, region="jamaica")))
    add("loro.fcn10.jamaica", RM, "per-pixel FCN, Jamaica held out (README: 0.77-0.79)", 0.78, "unit",
        lambda r: _mean(seeds(r, FCN10, region="jamaica")))
    add("loro.pixel_mlp.jamaica", RM, "pixel MLP, Jamaica held out (README: 0.77-0.79)", 0.78, "unit",
        lambda r: _mean(seeds(r, PIXMLP, region="jamaica")))
    add("loro.seed_sd.min", RM, "smallest seed sd of the LORO mean (README: 0.015)", 0.015, "unit",
        lambda r: float(np.nanmin([_sd(seeds(r, g)) for g in (FCN630, FCN10, PIXMLP)])))
    add("loro.seed_sd.max", RM, "largest seed sd of the LORO mean (README: 0.043)", 0.043, "unit",
        lambda r: float(np.nanmax([_sd(seeds(r, g)) for g in (FCN630, FCN10, PIXMLP)])))

    P = "README 2.1 pooled, results/README 4"
    for key, runs, v, vj, vr in (("logreg", P_LOGREG, 0.898, 0.849, 0.756),
                                 ("mlp_bn", P_MLP, 0.898, 0.855, 0.732),
                                 ("fcn10", P_FCN, 0.910, 0.853, 0.762)):
        add(f"pooled10.{key}", P, f"{key}, pooled 10 regions, mean IoU, seeds 0-2", v, "unit",
            lambda r, runs=runs: _mean(seeds(r, runs)))
        add(f"pooled10.{key}.jamaica", "results/README 4", f"{key}, pooled, Jamaica", vj, "unit",
            lambda r, runs=runs: _mean(seeds(r, runs, region="jamaica")))
        add(f"pooled10.{key}.rufiji", "results/README 4", f"{key}, pooled, Rufiji", vr, "unit",
            lambda r, runs=runs: _mean(seeds(r, runs, region="rufiji")))
    add("pooled10.fcn10.rufiji.min", "results/README 4", "per-pixel FCN, Rufiji, worst seed", 0.61,
        "unit", lambda r: float(np.min(seeds(r, P_FCN, region="rufiji"))))
    add("pooled10.fcn10.rufiji.max", "results/README 4", "per-pixel FCN, Rufiji, best seed", 0.98,
        "unit", lambda r: float(np.max(seeds(r, P_FCN, region="rufiji"))))

    U = "README 2.3, results/README 3"
    add("baja.fcn10.iou", U, "per-pixel FCN, Baja north IoU, seeds 0-2", 0.850, "unit",
        lambda r: _baja(r, P_FCN, "mangrove_iou"))
    add("baja.fcn10.ap", U, "per-pixel FCN, Baja north AP", 0.968, "unit",
        lambda r: _baja(r, P_FCN, "mangrove_ap"))
    add("baja.mlp_bn.iou", U, "MLP + BN + dropout, Baja north IoU, seeds 0-2", 0.849, "unit",
        lambda r: _baja(r, P_MLP, "mangrove_iou"))
    add("baja.mlp_bn.ap", U, "MLP + BN + dropout, Baja north AP", 0.969, "unit",
        lambda r: _baja(r, P_MLP, "mangrove_ap"))
    add("baja.logreg.iou", U, "logistic regression, Baja north IoU, seeds 0-2", 0.846, "unit",
        lambda r: _baja_pixel(r, "logreg", "mangrove_iou"))
    add("baja.logreg.ap", U, "logistic regression, Baja north AP", 0.966, "unit",
        lambda r: _baja_pixel(r, "logreg", "mangrove_ap"))
    add("baja.mlp_noreg_torch.iou", U, "MLP no regularization (train-seg), Baja IoU (range top)",
        0.747, "unit", lambda r: _baja(r, P_MLP_NOREG, "mangrove_iou"))
    add("baja.mlp_noreg_torch.ap", U, "MLP no regularization (train-seg), Baja AP", 0.946, "unit",
        lambda r: _baja(r, P_MLP_NOREG, "mangrove_ap"))
    add("baja.mlp_noreg_sklearn.iou", U, "MLP no regularization (sklearn), Baja IoU (range bottom)",
        0.636, "unit", lambda r: _baja_pixel(r, "mlp", "mangrove_iou"))

    F = "README 2.2, results/README 2"
    for s, v in ((0, 0.025), (1, -0.005), (2, 0.014)):
        add(f"rf.matched.s{s}", F, f"630 m minus 10 m FCN, LORO mean, seed {s}", v, "unit",
            lambda r, s=s: run_mean(r, f"loro_fcn_s{s}") - run_mean(r, f"loro_fcn_rf1_s{s}"))
    add("rf.matched.s42", F, "630 m minus 10 m FCN, LORO mean, seed 42", -0.031, "unit",
        lambda r: _rf(r, "loro_fcn") - _rf(r, "loro_fcn_rf1_all"))
    for m, v in ((10, 0.806), (110, 0.767), (310, 0.789), (630, 0.793), (1270, 0.808)):
        add(f"rf.mekong.{m}m", F + " (figure 2 left)", f"Mekong held out, FCN receptive field {m} m",
            v, "unit", lambda r, m=m: _rf(r, "rf-sweep", m))
    add("rf.mekong630.seedmin", "README figure 2 caption", "630 m FCN on Mekong, lowest run", 0.73,
        "unit", lambda r: float(np.nanmin([run_mean(r, x, region="mekong")
                                           for x in FCN630 + ["loro_fcn_pc"]] +
                                          [_rf_mekong630(r)])))
    add("rf.mekong630.seedmax", "README figure 2 caption", "630 m FCN on Mekong, highest run", 0.82,
        "unit", lambda r: float(np.nanmax([run_mean(r, x, region="mekong")
                                           for x in FCN630 + ["loro_fcn_pc"]] +
                                          [_rf_mekong630(r)])))
    C = "results/README 2 (context sweep)"
    add("context.pooled.min", C, "MLP + context minus per-pixel, pooled IoU, smallest", 0.001, "unit",
        lambda r: _context(r, "pooled_iou", "min"))
    add("context.pooled.max", C, "MLP + context minus per-pixel, pooled IoU, largest", 0.006, "unit",
        lambda r: _context(r, "pooled_iou", "max"))
    add("context.baja.min", C, "MLP + context minus per-pixel, Baja IoU, smallest", -0.017, "unit",
        lambda r: _context(r, "baja_iou", "min"))
    add("context.baja.max", C, "MLP + context minus per-pixel, Baja IoU, largest", 0.000, "unit",
        lambda r: _context(r, "baja_iou", "max"))

    S = "results/README 5"
    add("probe.logreg_raw", S, "calibration probe: logreg raw, LORO mean IoU", 0.813, "unit",
        lambda r: _calibration(r, "logreg", "raw"))
    add("probe.em_jamaica.before", S, "logreg raw, Jamaica", 0.54, "unit",
        lambda r: _calibration(r, "logreg", "raw", "jamaica"))
    add("probe.em_jamaica.after", S, "logreg + EM prior, Jamaica", 0.76, "unit",
        lambda r: _calibration(r, "logreg", "em_prior", "jamaica"))
    add("probe.knn_k.min", S, "kNN k sweep, k = 5-200, lowest mean IoU", 0.755, "unit",
        lambda r: _knn(r, "min"))
    add("probe.knn_k.max", S, "kNN k sweep, k = 5-200, highest mean IoU", 0.763, "unit",
        lambda r: _knn(r, "max"))

    G = "results/README 6 (classifier targets, 2025)"
    K2 = "change_clf_k2_s0"
    add("change.clf.changed_frac", G, "share of pixels changing class", 6.3, "pct",
        lambda r: 100 * _chg(r, K2, "classify_current", "changed_frac"))
    add("change.clf.gain_rate", G, "share gaining mangrove", 1.6, "pct",
        lambda r: 100 * _chg(r, K2, "classify_current", "gain_rate"))
    add("change.clf.loss_rate", G, "share losing mangrove", 2.4, "pct",
        lambda r: 100 * _chg(r, K2, "classify_current", "loss_rate"))
    add("change.clf.best.change_ap", G, "best learned forecaster, change AP", 0.495, "unit",
        lambda r: _chg(r, K2, "best", "change_ap"))
    add("change.clf.best.gain_ap", G, "best learned forecaster, gain AP", 0.370, "unit",
        lambda r: _chg(r, K2, "best", "gain_ap"))
    add("change.clf.best.loss_ap", G, "best learned forecaster, loss AP", 0.518, "unit",
        lambda r: _chg(r, K2, "best", "loss_ap"))
    add("change.clf.persist.change_ap", G, "uncertainty-ranked persistence, change AP", 0.41, "unit",
        lambda r: _chg(r, K2, "classify_current", "change_ap"))
    add("change.clf.persist.gain_ap", G, "uncertainty-ranked persistence, gain AP", 0.28, "unit",
        lambda r: _chg(r, K2, "classify_current", "gain_ap"))
    add("change.clf.persist.loss_ap", G, "uncertainty-ranked persistence, loss AP", 0.38, "unit",
        lambda r: _chg(r, K2, "classify_current", "loss_ap"))
    add("change.clf.acc", G, "overall accuracy, next_class", 0.94, "unit",
        lambda r: _chg(r, K2, "next_class", "acc"))
    add("change.clf.best.changed_acc", G, "best learned forecaster, accuracy on changed pixels", 0.35,
        "unit", lambda r: _chg(r, K2, "best", "changed_acc"))
    for k in (1, 2, 3):
        add(f"change.clf.k{k}.change_ap", "results/README 6 (history figure)",
            f"next_class change AP with {k} prior year(s)", None, "unit",
            lambda r, k=k: _chg(r, f"change_clf_k{k}_s0", "next_class", "change_ap"))
    MD = ("change_model_k2_y2025_s0", "change_model_k2_s0")
    H = "README figure 4, results/README 6 (regularized-MLP targets)"
    add("change.model.changed_frac", H, "share of pixels changing class", 7.3, "pct",
        lambda r: 100 * _chg(r, MD, "classify_current", "changed_frac"))
    add("change.model.best.change_ap", H, "best learned forecaster, change AP", 0.494, "unit",
        lambda r: _chg(r, MD, "best", "change_ap"))
    add("change.model.persist.change_ap", H, "uncertainty-ranked persistence, change AP", 0.399,
        "unit", lambda r: _chg(r, MD, "classify_current", "change_ap"))
    add("change.model.flat_to_water", H, "tidal flat -> water, share of all change", 21.0, "pct",
        lambda r: 100 * _transition_share(r, "tidal_flat", "water"))
    add("change.model.water_to_flat", H, "water -> tidal flat, share of all change", 6.0, "pct",
        lambda r: 100 * _transition_share(r, "water", "tidal_flat"))
    add("change.gmw.max_gain_loss_ap", "README 2.4, results/README 6",
        "GMW labels (forecast 2020): highest gain / loss AP of any embedding-only method "
        "(README: <= 0.05)", 0.05, "max", _chg_gmw_max)

    T = "README 2.4 / abstract, results/README 6 robustness table"
    rob = {("classify_current", "change_ap"): {2023: 0.41, 2024: 0.43, 2025: 0.42},
           ("next_class", "change_ap"): {2023: 0.46, 2024: 0.50, 2025: 0.49},
           ("next_embedding", "change_ap"): {2023: 0.42, 2024: 0.45, 2025: 0.43},
           ("classify_current", "durable_ap"): {2023: 0.29, 2024: 0.30},
           ("next_class", "durable_ap"): {2023: 0.38, 2024: 0.42},
           ("next_embedding", "durable_ap"): {2023: 0.33, 2024: 0.34},
           ("classify_current", "durable_gain_ap"): {2023: 0.36, 2024: 0.27},
           ("next_class", "durable_gain_ap"): {2023: 0.39, 2024: 0.34},
           ("next_embedding", "durable_gain_ap"): {2023: 0.34, 2024: 0.31},
           ("classify_current", "durable_loss_ap"): {2023: 0.21, 2024: 0.37},
           ("next_class", "durable_loss_ap"): {2023: 0.31, 2024: 0.42},
           ("next_embedding", "durable_loss_ap"): {2023: 0.23, 2024: 0.42}}
    for (m, col), ys in rob.items():
        for y, v in ys.items():
            add(f"robust.{m}.{col}.{y}", T, f"{m}, {col}, forecast {y}, mean of seeds 0-2", v, "unit",
                lambda r, m=m, col=col, y=y: _robust(r, m, y, col))
    add("robust.changed_frac", T, "pixels changing class per year (logreg maps)", 4.8, "pct",
        lambda r: 100 * _mean([_robust(r, "classify_current", y, "changed_frac")
                               for y in (2023, 2024, 2025)]))
    add("robust.durable_rate", T, "pixels with durable change", 2.9, "pct",
        lambda r: 100 * _mean([_robust(r, "classify_current", y, "durable_rate")
                               for y in (2023, 2024)]))
    add("bundle.change_ap", "README 6", "shipped model run (2025, seed 0): next_class change AP", 0.49,
        "unit", lambda r: _chg(r, "change_logreg_k2_y2025_s0", "next_class", "change_ap"))
    add("bundle.mangrove_iou", "README 6", "shipped model run: next_class mangrove IoU", 0.95, "unit",
        lambda r: _chg(r, "change_logreg_k2_y2025_s0", "next_class", "mangrove_iou"))

    V = "results/README 6 training variants"
    add("variants.base.next_class.change_ap", V, "base next_class change AP", 0.482, "unit",
        lambda r: _var_mean(r, "base", "next_class", "change_ap"))
    add("variants.base.next_class.durable_ap", V, "base next_class durable AP", 0.399, "unit",
        lambda r: _var_mean(r, "base", "next_class", "durable_ap"))
    add("variants.base.hazard.change_ap", V, "base hazard change AP", 0.416, "unit",
        lambda r: _var_mean(r, "base", "next_class_hazard", "change_ap"))
    add("variants.base.hazard.durable_ap", V, "base hazard durable AP", 0.318, "unit",
        lambda r: _var_mean(r, "base", "next_class_hazard", "durable_ap"))
    add("variants.persist.change_ap", V, "persistence change AP", 0.417, "unit",
        lambda r: _var_mean(r, "base", "classify_current", "change_ap"))
    add("variants.persist.durable_ap", V, "persistence durable AP", 0.297, "unit",
        lambda r: _var_mean(r, "base", "classify_current", "durable_ap"))
    deltas = {"noflicker": (0.003, -0.005, 0.005, 0.001), "conf": (-0.007, -0.009, -0.075, -0.054),
              "clean": (-0.004, -0.005, -0.070, -0.050), "jaccard": (-0.017, -0.017, -0.004, 0.000),
              "jaccard_clean": (-0.020, -0.017, -0.089, -0.072), "cw5": (-0.046, -0.052, -0.008, -0.010)}
    for name, (a, b, h1, h2) in deltas.items():
        for meth, col, v in (("next_class", "change_ap", a), ("next_class", "durable_ap", b),
                             ("next_class_hazard", "change_ap", h1),
                             ("next_class_hazard", "durable_ap", h2)):
            add(f"variants.{name}.{meth}.{col}.delta", V, f"{name} minus base, {meth} {col}", v, "unit",
                lambda r, name=name, meth=meth, col=col: _var_delta(r, name, meth, col))

    for folder, sfx in (("change_report", ""), ("change_report_shipped", ".shipped")):
        Q = "README 2.5, results/change_report/README" + (" [shipped bundle]" if sfx else "")
        f = folder
        add(f"report{sfx}.any.forecast@10", Q, "share of 2025 change caught at 10% flagged, forecast",
            75.0, "pct", lambda r, f=f: _skill(r, "any change", "forecast", folder=f))
        add(f"report{sfx}.any.map@10", Q, "same, today's map only", 71.0, "pct",
            lambda r, f=f: _skill(r, "any change", "today's map only", folder=f))
        add(f"report{sfx}.loss.forecast@10", Q, "mangrove loss caught at 10% flagged, forecast", 85.0,
            "pct", lambda r, f=f: _skill(r, "mangrove loss", "forecast", folder=f))
        add(f"report{sfx}.loss.map@10", Q, "same, today's map only", 86.0, "pct",
            lambda r, f=f: _skill(r, "mangrove loss", "today's map only", folder=f))
        add(f"report{sfx}.loss_forecast_ha", Q, "forecast 2025 loss, all regions (ha)", 1720.0, "rel",
            lambda r, f=f: _cell(r, "calibration.csv", "region", "all", "loss_forecast_ha", f))
        add(f"report{sfx}.loss_observed_ha", Q, "observed 2025 loss, all regions (ha)", 2111.0, "rel",
            lambda r, f=f: _cell(r, "calibration.csv", "region", "all", "loss_observed_ha", f))
        add(f"report{sfx}.loss_ratio.min", Q, "forecast / observed loss, lowest region", 0.2, "rel",
            lambda r, f=f: _calib_ratio(r, "min", f))
        add(f"report{sfx}.loss_ratio.max", Q, "forecast / observed loss, highest region", 3.1, "rel",
            lambda r, f=f: _calib_ratio(r, "max", f))
        for reg, v in (("mexico_pacific", 0.10), ("rufiji", 5.4), ("mahakam", 4.2), ("mekong", 4.0),
                       ("all", 1.7)):
            add(f"report{sfx}.confirmed_loss_pct.{reg}", Q, f"confirmed loss 2017-18 to 2024-25, {reg}",
                v, "pct", lambda r, reg=reg, f=f: _cell(r, "change.csv", "region", reg,
                                                        "loss_confirmed_pct", f))
        add(f"report{sfx}.baja.before_ha", Q, "Baja California Sur mangrove 2017-18 (ha)", 10733.0, "rel",
            lambda r, f=f: _cell(r, "change.csv", "region", "mexico_pacific", "before_ha", f))
        add(f"report{sfx}.baja.loss_ha", Q, "Baja confirmed loss (ha)", 11.0, "rel",
            lambda r, f=f: _cell(r, "change.csv", "region", "mexico_pacific", "loss_confirmed_ha", f))
        add(f"report{sfx}.baja.gain_ha", Q, "Baja confirmed gain (ha)", 14.0, "rel",
            lambda r, f=f: _cell(r, "change.csv", "region", "mexico_pacific", "gain_confirmed_ha", f))

    W = "README 2.5 storm check"
    for storm, post, later, lost in (("melissa", 91.0, 32.0, 12.0), ("irma", 59.0, 17.0, 1.0),
                                     ("beryl", 27.0, 5.0, 3.0)):
        add(f"storm.{storm}.damaged", W, f"{storm}: canopy damaged 0-4 months after", post, "pct",
            lambda r, s=storm: _cell(r, "storm_check.csv", "storm", s, "post_damaged_pct"))
        add(f"storm.{storm}.still_damaged", W, f"{storm}: still damaged ~1 year on", later, "pct",
            lambda r, s=storm: _cell(r, "storm_check.csv", "storm", s, "later_damaged_pct"))
        add(f"storm.{storm}.map_lost", W, f"{storm}: annual map flags as lost", lost, "pct",
            lambda r, s=storm: _cell(r, "storm_check.csv", "storm", s, "detector_lost_pct"))
    for s, v in (("control: Jamaica east (Beryl date)", 6.0), ("control: Baja (no storm)", 1.0)):
        add(f"storm.{s.split('(')[0].strip().replace(' ', '_').replace(':', '')}.damaged", W,
            f"{s}: damaged (README: controls 1-6%)", v, "pct",
            lambda r, s=s: _cell(r, "storm_check.csv", "storm", s, "post_damaged_pct"))
    add("storm.conf.low.dndvi", W, "Melissa, P(mangrove) < 0.80: median NDVI change", -0.18, "unit",
        lambda r: _conf(r, "Melissa", "<0.80", "dndvi_median"))
    add("storm.conf.high.dndvi", W, "Melissa, P(mangrove) > 0.999: median NDVI change", -0.49, "unit",
        lambda r: _conf(r, "Melissa", ">0.999", "dndvi_median"))
    add("storm.conf.low.flips", W, "Melissa, P < 0.80: mapped non-mangrove after", 48.0, "pct",
        lambda r: _conf(r, "Melissa", "<0.80", "detector_lost_pct"))
    add("storm.conf.high.flips", W, "Melissa, P > 0.999: mapped non-mangrove after", 0.0, "pct",
        lambda r: _conf(r, "Melissa", ">0.999", "detector_lost_pct"))
    return c


def _rf_mekong630(res):
    rf = _csv(Path(res) / "receptive_field" / "rf_runs.csv")
    if rf is None:
        return NAN
    g = rf[(rf.group == "loro_fcn") & (rf.holdout == "mekong")]
    return float(g.mangrove_iou.mean()) if len(g) else NAN


def claims(results_dir):
    """DataFrame: id, where, what, readme, scale, value (NaN where the tree lacks the files)."""
    rows = []
    for cid, where, what, readme, scale, fn in _claims():
        try:
            v = fn(results_dir)
        except Exception:  # a missing or half-written file must not hide the other numbers
            v = NAN
        rows.append(dict(id=cid, where=where, what=what, readme=readme, scale=scale,
                         value=float(v) if v is not None else NAN))
    return pd.DataFrame(rows)


def gap(a, b, scale):
    """Difference a - b on the 0-1 scale the tolerances are written for."""
    if a is None or b is None or np.isnan(a) or np.isnan(b):
        return NAN
    if scale == "pct":
        return (a - b) / 100.0
    if scale == "rel":
        return (a - b) / abs(b) if b else NAN
    if scale == "max":   # the README states an upper bound
        return max(a - b, 0.0)
    return a - b


def status(g, ok=0.01, stop=0.03, slack=0.0):
    """slack: half a unit of the README's last printed digit, so 0.846 vs "0.85" is not a gap."""
    if g is None or np.isnan(g):
        return "not run"
    g = max(abs(g) - slack, 0.0)
    return "match" if g <= ok + 1e-9 else "gap" if g <= stop + 1e-9 else "LARGE"


def rounding_slack(readme, scale):
    """Half of the last digit the README prints (0.84 -> 0.005, 0.845 -> 0.0005, 75 % -> 0.005)."""
    if readme is None or (isinstance(readme, float) and np.isnan(readme)):
        return 0.0
    s = f"{readme:.6f}".rstrip("0")
    dec = len(s.split(".")[1]) if "." in s else 0
    half = 0.5 * 10 ** (-dec)
    if scale == "pct":
        return half / 100.0
    if scale == "rel":
        return half / abs(readme) if readme else 0.0
    return half


def compare(committed_dir, regenerated_dir, original_dir=None):
    """One row per README number: README text, committed CSVs, regenerated (fresh pull), gaps and
    status. original_dir adds the rerun on the recovered original chip indexes."""
    a, b = claims(committed_dir), claims(regenerated_dir)
    out = a.rename(columns={"value": "committed"})
    out["regenerated"] = b.value.values
    slack = [rounding_slack(r, s) for r, s in zip(out.readme, out.scale)]
    out["committed_minus_readme"] = [gap(v, r, s) for v, r, s in zip(out.committed, out.readme, out.scale)]
    out["regenerated_minus_readme"] = [gap(v, r, s) for v, r, s in zip(out.regenerated, out.readme, out.scale)]
    out["regenerated_minus_committed"] = [gap(v, c, s) for v, c, s in
                                          zip(out.regenerated, out.committed, out.scale)]
    out["readme_vs_committed"] = [status(g, slack=k) for g, k in zip(out.committed_minus_readme, slack)]
    out["reproduces"] = [status(g, slack=k) for g, k in zip(out.regenerated_minus_readme, slack)]
    no_readme = out.readme.isna()
    out.loc[no_readme, "reproduces"] = [status(g) for g in out.regenerated_minus_committed[no_readme]]
    out.loc[no_readme, "readme_vs_committed"] = ""
    if original_dir is not None:
        out["original_chips"] = claims(original_dir).value.values
        out["original_minus_readme"] = [gap(v, r, s) for v, r, s in
                                        zip(out.original_chips, out.readme, out.scale)]
        out["reproduces_original"] = [status(g, slack=k) for g, k in zip(out.original_minus_readme, slack)]
    return out


# ------------------------------------------------------------------ summary.csv
def _model_name(run):
    """Run folder -> (model, split, seed, features)."""
    seed = re.search(r"_s(\d+)$", run)
    base = re.sub(r"_s\d+$", "", run)
    sd = int(seed.group(1)) if seed else (0 if base.startswith("pixel_") else 42)
    if base.startswith("rf_sweep"):
        return f"fcn_{base.split('_')[-1]}", "loro_9train", 42
    if base.startswith("pooled"):
        split = "pooled_10regions" if "no_mexpac" in base else "pooled_11regions"
        return base.replace("pooled_", "").replace("_no_mexpac", ""), split, sd
    names = {"loro": "segformer_b0", "loro_fcn": "fcn_630m", "loro_fcn_pc": "fcn_630m",
             "loro_fcn_rf1": "fcn_10m", "loro_fcn_rf1_all": "fcn_10m", "loro_mlp": "mlp_h64"}
    return names.get(base, base), "loro_4regions", sd


def summary_rows(results_dir, commit, date, package="wp0"):
    res = Path(results_dir)
    rows = []

    def row(model, split, region, seed, metric, value, notes, features="alphaearth_64"):
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return
        rows.append(dict(package=package, model=model, features=features, split=split, region=region,
                         seed=seed, n_labels="", metric=metric, value=float(value), commit=commit,
                         date=date, notes=notes))

    def seg_metrics(r, model, split, region, seed, notes):
        row(model, split, region, seed, "mangrove_iou", r.get("mangrove_iou"), notes)
        row(model, split, region, seed, "mangrove_ap", r.get("mangrove_ap"), notes)
        if all(k in r for k in ("mangrove_precision", "mangrove_recall", "mangrove_px", "valid_px")):
            row(model, split, region, seed, "balanced_accuracy",
                balanced_accuracy(r["mangrove_precision"], r["mangrove_recall"], r["mangrove_px"],
                                  r["valid_px"]), notes)

    for f in sorted((res / "model_comparison").glob("*/summary.csv")):
        model, split, seed = _model_name(f.parent.name)
        for r in pd.read_csv(f).to_dict("records"):
            seg_metrics(r, model, split, r["region"], seed, f.parent.name)
    g = _csv(res / "generalization" / "baja_north.csv")
    if g is not None:
        for r in g.to_dict("records"):
            if r["split"] != "pooled":
                continue
            model, _, seed = _model_name(r["run"])
            seg_metrics(r, model, "unseen_baja_north", r["test_region"], seed, r["run"])
    g = _csv(res / "generalization" / "baja_north_pixel.csv")
    if g is not None:
        for r in g.to_dict("records"):
            seg_metrics(r, r["run"].replace("pixel_", "pixel_"), f"unseen_baja_north_{r['split']}",
                        r["test_region"], int(r["seed"]), r["run"])
    for d in sorted((res / "change").glob("change_*")):
        s = _csv(d / "summary.csv")
        js = d / "change.json"
        if s is None or not js.exists():
            continue
        j = json.loads(js.read_text())
        cfg = j.get("config", {})
        labels = cfg.get("labels", "gmw")
        split = f"change_{labels}_k{cfg.get('history', 1)}_y{j.get('test_year') or cfg.get('test_year')}"
        for r in s[s.region == "all"].to_dict("records"):
            for metric in ("change_ap", "durable_ap", "mangrove_iou"):
                row(r["method"], split, "all", cfg.get("seed", 0), metric, r.get(metric), d.name)
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


# ------------------------------------------------------------------ receptive-field table
RF_GROUPS = {"loro_fcn_pc": "loro_fcn", "loro_fcn_rf1_all": "loro_fcn_rf1_all"}


def rf_table(model_dir):
    """Receptive-field runs from local run folders, in the schema of scripts/export_rf_wandb.py
    (the committed rf_runs.csv is a W&B export), so `mangrove plots` draws figure 2 from it."""
    rows = []
    for d in sorted(Path(model_dir).iterdir()):
        group = RF_GROUPS.get(d.name) or ("rf-sweep" if d.name.startswith("rf_sweep_") else None)
        if group is None:
            continue
        for js in sorted(d.glob("holdout_*.json")):
            j = json.loads(js.read_text())
            info, cfg = j["model_info"], j["config"]
            for region, m in j["test"].items():
                rows.append(dict(
                    group=group, run=f"{d.name}/{j['tag']}", run_id="", holdout=region,
                    rf_m=info["receptive_field_m"],
                    fcn_dilations="-".join(str(x) for x in info["fcn_dilations"]),
                    fcn_width=cfg["fcn_width"], params=info["params"], seed=cfg["seed"],
                    train_chips=j["train_chips"], val_chips=j["val_chips"],
                    mangrove_iou=m["mangrove_iou"], mangrove_f1=m["mangrove_f1"],
                    mangrove_ap=m["mangrove_ap"], miou=m["miou"], created=""))
    cols = ["group", "run", "run_id", "holdout", "rf_m", "fcn_dilations", "fcn_width", "params", "seed",
            "train_chips", "val_chips", "mangrove_iou", "mangrove_f1", "mangrove_ap", "miou", "created"]
    df = pd.DataFrame(rows, columns=cols)
    return df.sort_values(["group", "rf_m", "holdout"]).reset_index(drop=True)
