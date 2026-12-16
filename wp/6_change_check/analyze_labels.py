"""Step 4 of the blind check: join the blind labels to the key and score the predictions.

This is the first script that reads both the key (predictions) and the labels.

Truth: `real` = the labeller's `changed == yes` (a lasting change of physical cover between the
two years, not explained by tide stage). `unclear` labels are left out of the main numbers and
counted in a sensitivity row. Every estimate is design-weighted: a sampled pixel stands for
`weight` pixels of its region x stratum cell in the population (all valid pixels of the held-out
test chips), so recall and population shares are not distorted by oversampling predicted change.
95% intervals: stratified bootstrap over the sampling cells (2,000 resamples); Wilson intervals
for unweighted per-stratum proportions.

Writes to results/labels/:
  joined.csv            key + labels, one row per pixel (the audit table)
  pr.csv                precision / recall of detected change and of the forecast, with intervals
                        and sensitivity rows
  by_stratum.csv        per stratum: what the labeller found (real change, tide artefact, causes)
  by_region.csv         precision of detected change per region
  by_cause.csv          per labelled cause: population share and recall (the lead: change types)
  mangrove.csv          mangrove loss / gain precision and recall against woody-cover labels
  ap.csv                change AP of every score against the labels (and against the model's own
                        target on the same pixels), forecast vs persistence, with tide controls
                        when tide_forecast.py --key has run
  agreement.csv         first vs second labeller on the repeated ids
  summary_rows.csv      rows for results/summary.csv

usage: python analyze_labels.py [--key results/sample/key.csv] [--labels results/labels]
"""
import argparse
import subprocess
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from wp6lib import DETECTED, STRATA, boot_ap_diff, cohen_kappa, pr_point, summary_rows, weighted_ap, weighted_pr, wilson

HERE = Path(__file__).resolve().parent
VEG = ("woody", "herbaceous")


def join(key, labels):
    d = key.merge(labels, on="id", how="left", validate="one_to_one")
    if d.changed.isna().any():
        raise SystemExit(f"{int(d.changed.isna().sum())} sampled pixels have no label")
    d["usable"] = d.changed.isin(["yes", "no"])
    d["real"] = d.changed == "yes"
    d["tide_artifact"] = d.tide_stage_artifact == "yes"
    d["woody_loss"] = d.real & (d.from_class == "woody") & (d.to_class != "woody")
    d["woody_gain"] = d.real & (d.to_class == "woody") & (d.from_class != "woody")
    d["pred_mangrove_loss"] = (d.class_before == "mangrove") & (d.class_after != "mangrove")
    d["pred_mangrove_gain"] = (d.class_before != "mangrove") & (d.class_after == "mangrove")
    return d


def pr_rows(d, n_boot):
    rows = []
    variants = [("main (unclear left out)", d[d.usable]),
                ("high or medium confidence only", d[d.usable & d.confidence.isin(["high", "medium"])]),
                ("unclear counted as no change", d.assign(real=d.real & d.usable)),
                ("unclear counted as change", d.assign(real=d.real | ~d.usable))]
    for pred, name in (("detected_change", "detected change (map 2024 != map 2025)"),
                       ("forecast_change", "forecast change (forecast class != current class)")):
        for vname, g in variants:
            r = weighted_pr(g, pred, "real", n_boot=n_boot)
            rows.append(dict(prediction=name, labels=vname, **r))
    return pd.DataFrame(rows)


def stratum_rows(d):
    rows = []
    for s in STRATA:
        g = d[(d.stratum == s) & d.usable]
        if not len(g):
            continue
        w = g.weight
        lo, hi = wilson(int(g.real.sum()), len(g))
        row = dict(stratum=s, detected=s in DETECTED, n=len(g), n_unclear=int(((d.stratum == s) & ~d.usable).sum()),
                   population_px=float(d[d.stratum == s].weight.sum()), n_real=int(g.real.sum()),
                   real_share_unweighted=g.real.mean(), wilson_lo=lo, wilson_hi=hi,
                   real_share_weighted=float((w * g.real).sum() / w.sum()),
                   tide_artifact_share_weighted=float((w * g.tide_artifact).sum() / w.sum()),
                   n_tide_artifact=int(g.tide_artifact.sum()))
        for c in ("none", "tide_stage", "phenology_or_noise", "storm_damage", "clearing_conversion", "erosion",
                  "accretion_colonisation", "flooding_drying", "other"):
            row[f"cause_{c}"] = int((g.cause == c).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def cause_rows(d, n_boot):
    """Per labelled cause among real changes: how common, and how much the detector / forecast catch."""
    u = d[d.usable]
    tot = u.weight.sum()
    rows = []
    for c, g in u[u.real].groupby("cause"):
        sub = u.assign(real_c=u.real & (u.cause == c))
        r = weighted_pr(sub, "detected_change", "real_c", n_boot=n_boot)
        f = pr_point(sub.forecast_change, sub.real_c, sub.weight)
        rows.append(dict(cause=c, n_labelled=len(g), n_detected=int(g.detected_change.sum()),
                         population_share=float(g.weight.sum() / tot), detector_recall=r["recall"],
                         recall_lo=r["recall_lo"], recall_hi=r["recall_hi"], forecast_recall=f["recall"],
                         mean_forecast_p_change=float(np.average(g.forecast_p_change, weights=g.weight)),
                         mean_persist_p_change=float(np.average(g.persist_p_change, weights=g.weight))))
    # what detected change turns out to be
    det = u[u.detected_change]
    mix = (det.assign(kind=np.where(det.real, "real: " + det.cause, "not real: " + det.cause))
           .groupby("kind").weight.agg(["sum", "size"]))
    mix["share_of_detected_change"] = mix["sum"] / det.weight.sum()
    return pd.DataFrame(rows), mix.rename(columns={"size": "n"}).drop(columns="sum").reset_index()


def mangrove_rows(d, n_boot):
    u = d[d.usable]
    rows = []
    for pred, truth, name, pop in (("pred_mangrove_loss", "woody_loss", "mangrove loss", u.class_before == "mangrove"),
                                   ("pred_mangrove_gain", "woody_gain", "mangrove gain", u.class_before != "mangrove")):
        g = u[pop]
        r = weighted_pr(g, pred, truth, n_boot=n_boot)
        lo, hi = wilson(int((g[pred] & g[truth]).sum()), int(g[pred].sum()))
        rows.append(dict(prediction=name, truth=f"labelled {truth.replace('_', ' ')} (lasting)", n=r["n"], n_pred=r["n_pred"],
                         n_true=r["n_true"], precision=r["precision"], precision_lo=r["precision_lo"],
                         precision_hi=r["precision_hi"], precision_unweighted=(g[pred] & g[truth]).sum() / max(g[pred].sum(), 1),
                         wilson_lo=lo, wilson_hi=hi, recall=r["recall"], recall_lo=r["recall_lo"], recall_hi=r["recall_hi"]))
    loss = u[u.pred_mangrove_loss]
    extra = dict(n=len(loss), still_woody=int((loss.to_class == "woody").sum()),
                 canopy_damage_partial_or_severe=int(loss.canopy_damage.isin(["partial", "severe"]).sum()),
                 tide_artifact=int(loss.tide_artifact.sum()),
                 never_woody=int((loss.from_class != "woody").sum()))
    return pd.DataFrame(rows), extra


def ap_rows(d, scores, n_boot):
    u = d[d.usable].copy()
    rows = []
    for truth, tname in (("real", "blind labels (real change)"), ("detected_change", "model's own target (map change)")):
        for s in scores:
            if s == "persist_p_change" or s not in u or u[s].isna().any():
                continue
            if truth == "detected_change" and s in ("detect_p_change", "one_minus_cosine"):
                continue                      # these read the after year: not a forecast of map change
            r = boot_ap_diff(u, s, "persist_p_change", truth, n_boot=n_boot)
            rows.append(dict(truth=tname, score=s, n=len(u), base_rate=r["base_rate"], ap=r["a"], ap_lo=r["a_ci"][0],
                             ap_hi=r["a_ci"][1], persistence_ap=r["b"], persistence_lo=r["b_ci"][0],
                             persistence_hi=r["b_ci"][1], diff=r["a"] - r["b"], diff_lo=r["diff_ci"][0], diff_hi=r["diff_ci"][1]))
    return pd.DataFrame(rows)


def agreement(d1, d2):
    m = d1.merge(d2, on="id", suffixes=("_1", "_2"))
    if not len(m):
        return pd.DataFrame()
    both = m[m.changed_1.isin(["yes", "no"]) & m.changed_2.isin(["yes", "no"])]
    rows = [dict(item="changed (yes / no / unclear)", n=len(m), agreement=(m.changed_1 == m.changed_2).mean(),
                 kappa=cohen_kappa(m.changed_1, m.changed_2)),
            dict(item="changed (yes / no, both usable)", n=len(both), agreement=(both.changed_1 == both.changed_2).mean(),
                 kappa=cohen_kappa(both.changed_1, both.changed_2)),
            dict(item="tide_stage_artifact", n=len(m), agreement=(m.tide_stage_artifact_1 == m.tide_stage_artifact_2).mean(),
                 kappa=cohen_kappa(m.tide_stage_artifact_1, m.tide_stage_artifact_2)),
            dict(item="from_class", n=len(m), agreement=(m.from_class_1 == m.from_class_2).mean(),
                 kappa=cohen_kappa(m.from_class_1, m.from_class_2)),
            dict(item="to_class", n=len(m), agreement=(m.to_class_1 == m.to_class_2).mean(),
                 kappa=cohen_kappa(m.to_class_1, m.to_class_2)),
            dict(item="cause", n=len(m), agreement=(m.cause_1 == m.cause_2).mean(), kappa=cohen_kappa(m.cause_1, m.cause_2))]
    for a in ("yes", "no", "unclear"):
        for b in ("yes", "no", "unclear"):
            rows.append(dict(item=f"count: first {a} / second {b}", n=int(((m.changed_1 == a) & (m.changed_2 == b)).sum())))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", default=str(HERE / "results/sample/key.csv"))
    ap.add_argument("--labels", default=str(HERE / "results/labels"))
    ap.add_argument("--key-scores", default=str(HERE / "results/tide_forecast/key_scores.csv"))
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    out = Path(a.labels)
    key = pd.read_csv(a.key)
    l1 = pd.read_csv(out / "labels_round1.csv", keep_default_na=False)
    d = join(key, l1)
    d["one_minus_cosine"] = 1 - d.cosine
    scores = ["forecast_p_change", "detect_p_change", "one_minus_cosine"]
    if Path(a.key_scores).exists():
        ks = pd.read_csv(a.key_scores).add_prefix("tf_").rename(columns={"tf_id": "id"})
        d = d.merge(ks, on="id", how="left")
        scores += [c for c in ks.columns if c != "id" and c != "tf_persistence"]
    d.to_csv(out / "joined.csv", index=False)

    pr = pr_rows(d, a.boot)
    pr.round(4).to_csv(out / "pr.csv", index=False)
    st = stratum_rows(d)
    st.round(4).to_csv(out / "by_stratum.csv", index=False)
    u = d[d.usable]
    reg = []
    for r, g in u[u.detected_change].groupby("region"):
        lo, hi = wilson(int(g.real.sum()), len(g))
        reg.append(dict(region=r, n_detected=len(g), n_real=int(g.real.sum()),
                        precision_weighted=float((g.weight * g.real).sum() / g.weight.sum()),
                        precision_unweighted=g.real.mean(), wilson_lo=lo, wilson_hi=hi,
                        tide_artifact_share_weighted=float((g.weight * g.tide_artifact).sum() / g.weight.sum())))
    pd.DataFrame(reg).round(4).to_csv(out / "by_region.csv", index=False)
    causes, mix = cause_rows(d, a.boot)
    causes.round(4).to_csv(out / "by_cause.csv", index=False)
    mix.round(4).to_csv(out / "detected_change_mix.csv", index=False)
    mg, extra = mangrove_rows(d, a.boot)
    mg.round(4).to_csv(out / "mangrove.csv", index=False)
    pd.DataFrame([extra]).to_csv(out / "mangrove_loss_detail.csv", index=False)
    aps = ap_rows(d, scores, a.boot)
    aps.round(4).to_csv(out / "ap.csv", index=False)
    r2 = out / "labels_round2.csv"
    ag = agreement(l1, pd.read_csv(r2, keep_default_na=False)) if r2.exists() else pd.DataFrame()
    ag.round(4).to_csv(out / "agreement.csv", index=False)

    det = u[u.detected_change]
    tide_share = float((det.weight * det.tide_artifact).sum() / det.weight.sum())
    print(f"{len(d)} pixels, {int(d.usable.sum())} usable, {int((~d.usable).sum())} unclear")
    print(pr[["prediction", "labels", "n", "n_pred", "n_true", "precision", "precision_lo", "precision_hi", "recall",
              "recall_lo", "recall_hi", "true_share"]].round(3).to_string(index=False))
    print(f"share of detected change the labeller calls a tide-stage artefact (weighted): {tide_share:.3f}")
    print(st[["stratum", "n", "n_real", "real_share_weighted", "wilson_lo", "wilson_hi", "n_tide_artifact"]].round(3).to_string(index=False))
    print(causes.round(3).to_string(index=False))
    print(mg.round(3).to_string(index=False)); print(extra)
    print(aps.round(3).to_string(index=False))
    print(ag.round(3).to_string(index=False))

    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=HERE).stdout.strip()
    rows = []
    main_rows = pr[pr["labels"] == "main (unclear left out)"]
    for r in main_rows.to_dict("records"):
        model = ("logreg map differencing 2024->2025" if r["prediction"].startswith("detected")
                 else "next_class forecast of 2025 from 2023-2024")
        for m in ("precision", "recall"):
            rows.append(dict(model=model, features="alphaearth", split="blind sample, held-out test blocks", region="all",
                             seed=0, n_labels=r["n"], metric=f"change_{m}", value=round(r[m], 4),
                             notes=f"vs blind agent labels from Sentinel-2; 95% CI {r[m + '_lo']:.3f}-{r[m + '_hi']:.3f}"))
    for r in mg.to_dict("records"):
        for m in ("precision", "recall"):
            rows.append(dict(model="logreg map differencing 2024->2025", features="alphaearth",
                             split="blind sample, held-out test blocks", region="all", seed=0, n_labels=r["n"],
                             metric=f"{r['prediction'].replace(' ', '_')}_{m}", value=round(r[m], 4),
                             notes=f"vs labelled lasting woody cover change; 95% CI {r[m + '_lo']:.3f}-{r[m + '_hi']:.3f}"))
    for r in aps[aps.truth.str.startswith("blind")].to_dict("records"):
        rows.append(dict(model=f"score {r['score']}", features="alphaearth", split="blind sample, held-out test blocks",
                         region="all", seed=0, n_labels=r["n"], metric="change_ap", value=round(r["ap"], 4),
                         notes=f"vs blind labels; 95% CI {r['ap_lo']:.3f}-{r['ap_hi']:.3f}; persistence {r['persistence_ap']:.3f}; "
                               f"difference CI {r['diff_lo']:.3f} to {r['diff_hi']:.3f}"))
    summary_rows(rows, commit, date.today().isoformat()).to_csv(out / "summary_rows.csv", index=False)


if __name__ == "__main__":
    main()
