"""Step 5: turn results/runs/*.json (and noref.csv, cost_models.csv) into the tables.

  summary.csv      shared columns; one row per model, seed, split, site and metric (base inputs)
  arms.csv         mean and sd over seeds per arm, and paired differences against drone only
  controls.csv     every evaluation-time variant: IoU and the drop from base, per seed-mean and sd
  sensitivity.csv  the date / alignment question: IoU lost per input for a 1 px and 2 px shift
                   (mean of four directions), other years, the off season and a shuffled input;
                   for the fused drone models and for the satellite-only logistic regression
  strata.csv       edge / interior pixels and tiles by canopy cover; class_fp.csv: share of each
                   hand-labelled non-mangrove class called mangrove
  cost.csv         cost_models.csv with measured epoch time and the IoU gain beside it
  tables.md        the same, readable

A difference is marked `clear` when all three seeds agree in sign and its mean is larger than the
seed sd of both the arm and the baseline.

    python -m fusion.report
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import COLUMNS, git_commit, load_config

METRICS = ["mangrove_iou", "precision", "recall", "balanced_accuracy"]
CLASS_NAMES = {2: "other tree", 3: "low vegetation", 4: "water", 5: "bare soil / mud", 6: "building", 7: "road / impervious", 8: "car"}
MODEL = {"resnet18": "resnet18_unet", "segformer": "segformer_b2"}


def features_name(r):
    return (r["arm"] + (f":{r['fusion']}" if r["fusion"] != "none" else "") + (":shuffled_training" if r["shuffle_train"] else "")
            + (f":fusion_lr_x{r['fusion_lr_mult']:g}" if r.get("fusion_lr_mult", 1) != 1 else "")
            + (f":input_dropout_{r['aux_dropout']:g}" if r.get("aux_dropout") else "")
            + (f":epochs_{r['config']['epochs']}" if r.get("config", {}).get("epochs", 5) != 5 and r.get("arch") == "resnet18" else ""))


def load_runs(folder):
    base, var, strata, cls, timing = [], [], [], [], []
    for f in sorted(Path(folder).glob("*.json")):
        r = json.loads(f.read_text())
        key = dict(arch=r["arch"], features=features_name(r), split=r["split"], seed=r["seed"])
        timing.append(dict(**key, arm=r["arm"], fusion=r["fusion"], shuffle_train=r["shuffle_train"],
                           epoch_s=float(np.mean(r["epoch_s"][1:])) if len(r["epoch_s"]) > 1 else r["epoch_s"][0],
                           eval_s=r["eval_s"], train_peak_gb=r["train_peak_gb"], commit=r["commit"], date=r["date"]))
        for site, s in r["sites"].items():
            if site == "overall" and len(r["sites"]) == 2:
                continue                          # one test site: overall repeats it
            for v, d in s["variants"].items():
                if site != "overall" and not r["available"].get(site, {}).get(v, True):
                    continue                      # a year this site has no raster for
                row = dict(**key, site=site, variant=v, **{m: d[m] for m in METRICS})
                var.append(row)
                if v == "base":
                    base.append(dict(row, commit=r["commit"], date=r["date"]))
            for k, d in s.get("strata", {}).items():
                if sum(d["counts"]):
                    strata.append(dict(**key, site=site, stratum=k, **{m: d[m] for m in METRICS}))
            for k, (fp, n) in s.get("class_fp", {}).items():
                if int(k) in CLASS_NAMES:
                    cls.append(dict(**key, site=site, cls=CLASS_NAMES[int(k)], called_mangrove=fp / max(n, 1), px=n))
    return [pd.DataFrame(x) for x in (base, var, strata, cls, timing)]


def paired(df, value, keys, baseline="drone"):
    """Mean, sd and paired difference against the baseline arm for `value`, grouped by keys + features."""
    b = df[df.features == baseline].set_index(keys + ["seed"])[value].rename("base")
    d = df.join(b, on=keys + ["seed"])
    d["diff"] = d[value] - d["base"]
    g = d.groupby(keys + ["features"])
    out = g.agg(n=(value, "size"), mean=(value, "mean"), sd=(value, "std"), base_mean=("base", "mean"), base_sd=("base", "std"),
                diff_mean=("diff", "mean"), diff_sd=("diff", "std"), diff_min=("diff", "min"), diff_max=("diff", "max")).reset_index()
    same_sign = (np.sign(out.diff_min) == np.sign(out.diff_max)) & (out.diff_min != 0)
    out["clear"] = same_sign & (out.diff_mean.abs() > out[["sd", "base_sd"]].max(axis=1)) & (out.features != baseline) & (out.n >= 3)
    return out


def kind_of(variant):
    """variant name -> (input, kind) for the sensitivity table."""
    p = variant.split(":")
    if p[0] == "shift":
        inp, (dx, dy) = (p[1], p[2].split(",")) if len(p) == 3 else ("all", p[1].split(","))
        return inp, f"shift {max(abs(int(dx)), abs(int(dy)))} px"
    if p[0] == "date":
        inp, tag = (p[1], p[2]) if len(p) == 3 else ("all", p[1])
        return inp, "off season" if tag == "off" else f"year {int(tag):+d}"
    if p[0] == "shuffle":
        return (p[1] if len(p) == 2 else "all"), "shuffled"
    return None, None


def sensitivity(var, noref):
    """IoU drop from base per model, split, site, input and kind; directions averaged within a seed first."""
    rows = []
    v = var.copy()
    v["model"] = v.arch.map(MODEL) + " " + v.features
    if noref is not None and len(noref):
        n = noref.rename(columns={"features": "f"}).copy()
        n["model"], n["seed"] = "logreg (no drone) " + n.f, 0
        v = pd.concat([v, n[["model", "split", "site", "seed", "variant", "mangrove_iou"]]], ignore_index=True)
    keys = ["model", "split", "site", "seed"]
    base = v[v.variant == "base"].set_index(keys).mangrove_iou.rename("base")
    v = v[v.variant != "base"].join(base, on=keys)
    v["drop"] = v.base - v.mangrove_iou
    v[["input", "kind"]] = [kind_of(x) for x in v.variant]
    per_seed = v.groupby(keys + ["input", "kind"]).agg(drop=("drop", "mean"), base=("base", "mean")).reset_index()
    out = per_seed.groupby(["model", "split", "site", "input", "kind"]).agg(
        seeds=("drop", "size"), base_iou=("base", "mean"), drop_mean=("drop", "mean"), drop_sd=("drop", "std")).reset_index()
    return out


def md(df, digits=3):
    d = df.copy()
    for c in d:
        if d[c].dtype.kind == "f":
            d[c] = d[c].map(lambda x: "" if pd.isna(x) else f"{x:.{digits}f}")
    return "\n".join(["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)]
                     + ["| " + " | ".join(map(str, r)) + " |" for r in d.values])


def pm(mean, sd):
    return f"{mean:.3f} ± {0 if pd.isna(sd) else sd:.3f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config")
    a = ap.parse_args()
    cfg = load_config(a.config)
    res = Path(cfg["results_dir"])
    base, var, strata, cls, timing = load_runs(res / "runs")
    noref = pd.read_csv(res / "noref.csv") if (res / "noref.csv").exists() else None
    keys = ["arch", "split", "site"]

    # summary.csv, shared columns
    rows = []
    for r in base.itertuples():
        for m in METRICS:
            rows.append(dict(package="wp9", model=MODEL[r.arch], features=r.features, split=r.split, region=r.site, seed=r.seed,
                             n_labels="", metric=m, value=round(getattr(r, m), 5), commit=r.commit, date=r.date,
                             notes="0.1 m drone tiles; base inputs"))
    if noref is not None:
        # results/ CSVs are never rewritten: a no-drone row whose value is unchanged keeps the commit and date it was first written with
        stamp = {}
        if (res / "summary.csv").exists():
            old = pd.read_csv(res / "summary.csv", dtype=str, keep_default_na=False)
            for o in old[old.model == "logreg"].itertuples():
                stamp[(o.features, o.split, o.region, o.metric, float(o.value))] = (o.commit, o.date)
        for r in noref[noref.variant == "base"].itertuples():
            for m in METRICS:
                v = round(getattr(r, m), 5)
                commit, date = stamp.get((r.features, r.split, r.site, m, v), (git_commit(), pd.Timestamp.now().strftime("%Y-%m-%d")))
                rows.append(dict(package="wp9", model="logreg", features=r.features, split=r.split, region=r.site, seed=0, n_labels="",
                                 metric=m, value=v, commit=commit, date=date,
                                 notes="no drone image: 10 m inputs only, scored at 0.1 m; deterministic fit"))
    pd.DataFrame(rows)[COLUMNS].to_csv(res / "summary.csv", index=False)

    arms = pd.concat([paired(base, m, keys).assign(metric=m) for m in METRICS], ignore_index=True)
    arms.round(4).to_csv(res / "arms.csv", index=False)

    ctl = var.join(var[var.variant == "base"].set_index(keys + ["features", "seed"]).mangrove_iou.rename("base"), on=keys + ["features", "seed"])
    ctl["drop"] = ctl.base - ctl.mangrove_iou
    ctl = ctl.groupby(keys + ["features", "variant"]).agg(seeds=("drop", "size"), iou_mean=("mangrove_iou", "mean"), iou_sd=("mangrove_iou", "std"),
                                                         drop_mean=("drop", "mean"), drop_sd=("drop", "std")).reset_index()
    ctl.round(4).to_csv(res / "controls.csv", index=False)

    sens = sensitivity(var, noref)
    sens.round(4).to_csv(res / "sensitivity.csv", index=False)

    st = paired(strata.rename(columns={"stratum": "stratum_"}).assign(site=lambda d: d.site + "|" + d.stratum_), "mangrove_iou", keys) if len(strata) else pd.DataFrame()
    if len(st):
        st[["site", "stratum"]] = st.site.str.split("|", expand=True)
        st.round(4).to_csv(res / "strata.csv", index=False)
    if len(cls):
        cf = paired(cls.assign(site=lambda d: d.site + "|" + d.cls), "called_mangrove", keys)
        cf[["site", "class"]] = cf.site.str.split("|", expand=True)
        cf = cf.merge(cls.groupby(["split", "site", "cls"]).px.first().reset_index().rename(columns={"cls": "class"}),
                      on=["split", "site", "class"], how="left")
        cf.round(4).to_csv(res / "class_fp.csv", index=False)

    # cost beside gain: mean over the three leave-one-site-out sites of the paired IoU difference
    out = ["# WP9 tables (generated by `python -m fusion.report`; all numbers measured)\n"]
    if (res / "cost_models.csv").exists():
        cost = pd.read_csv(res / "cost_models.csv")
        cost["features"] = [features_name(dict(arm=r.arm, fusion=r.fusion, shuffle_train=False)) for r in cost.itertuples()]
        t = timing[~timing.shuffle_train].groupby(["arch", "features"]).agg(epoch_s=("epoch_s", "mean")).reset_index()
        iou = arms[(arms.metric == "mangrove_iou") & arms.split.str.startswith("loso")]
        g = iou.groupby(["arch", "features"]).agg(loso_iou=("mean", "mean"), loso_gain=("diff_mean", "mean"), sites_clear=("clear", "sum")).reset_index()
        cost = cost.merge(t, on=["arch", "features"], how="left").merge(g, on=["arch", "features"], how="left")
        cost.round(4).to_csv(res / "cost.csv", index=False)
        out += ["## Cost and gain per design\n", md(cost.drop(columns=["arm", "fusion"])), ""]

    iou = arms[arms.metric == "mangrove_iou"]
    out.append("## Mangrove IoU by arm (mean ± sd over seeds 0-2; diff = paired difference against drone only)\n")
    for (arch, split), d in iou.groupby(["arch", "split"]):
        t = d.assign(iou=[pm(m, s) for m, s in zip(d["mean"], d.sd)], diff=[pm(m, s) for m, s in zip(d.diff_mean, d.diff_sd)],
                     range=[f"{lo:+.3f} to {hi:+.3f}" for lo, hi in zip(d.diff_min, d.diff_max)])
        t.loc[t.features == "drone", ["diff", "range"]] = ""
        out += [f"### {MODEL[arch]}, split `{split}`\n", md(t[["site", "features", "n", "iou", "diff", "range", "clear"]]), ""]
    out.append("## Precision, recall and balanced accuracy (mean over seeds)\n")
    wide = arms.pivot_table(index=["arch", "split", "site", "features"], columns="metric", values="mean").reset_index()
    out += [md(wide[["arch", "split", "site", "features"] + METRICS]), ""]
    if noref is not None:
        out += ["## No-drone reference: logistic regression on the 10 m inputs, scored at 0.1 m\n",
                md(noref[noref.variant == "base"][["split", "features", "site"] + METRICS]), ""]
    out += ["## Sensitivity to alignment and date (IoU lost; mean ± sd over seeds)\n"]
    s = sens.assign(drop=[pm(m, sd) for m, sd in zip(sens.drop_mean, sens.drop_sd)])
    wide = s.pivot_table(index=["model", "split", "site", "input"], columns="kind", values="drop", aggfunc="first").reset_index()
    order = [c for c in ["shift 1 px", "shift 2 px", "year -2", "year -1", "year +1", "year +2", "off season", "shuffled"] if c in wide]
    out += [md(wide[["model", "split", "site", "input"] + order].fillna("")), ""]
    if len(st):
        out += ["## Where the difference falls: edge (within 1 m of the canopy boundary) and interior pixels, tiles by canopy cover\n",
                md(st[st.features != "drone"][["arch", "split", "site", "stratum", "features", "base_mean", "mean", "diff_mean", "diff_sd", "clear"]]), ""]
    if len(cls):
        out += ["## Share of each hand-labelled non-mangrove class called mangrove\n",
                md(cf[["arch", "split", "site", "class", "px", "features", "mean", "diff_mean", "diff_sd", "clear"]], 4), ""]
    for name, title in (("registration.csv", "Registration: best-fitting drone offset per site (m; + = east / north)"),
                        ("registration_spread.csv", "Registration per chunk: median and quartiles"),
                        ("autocorrelation.csv", "Autocorrelation of each input at 10, 20 and 30 m")):
        if (res / name).exists():
            out += [f"## {title}\n", md(pd.read_csv(res / name)), ""]
    (res / "tables.md").write_text("\n".join(out), encoding="utf-8")
    print(f"{len(base.groupby(['arch', 'features', 'split', 'seed']))} runs -> {res / 'tables.md'}")


if __name__ == "__main__":
    main()
