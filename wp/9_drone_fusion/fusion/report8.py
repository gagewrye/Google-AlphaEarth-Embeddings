"""Tables for the 8-class runs (results/runs8/*.json -> results/eight_*.csv and tables8.md).

  eight_inventory.csv   hand-labelled chunks per site and labelled pixels per class; which classes are scored
  eight_arms.csv        mIoU, per-class IoU and mangrove IoU: mean and sd over seeds, paired difference against drone only
  eight_confusion.csv   for every (true class, predicted class) pair: share of the true class's pixels, per arm,
                        and the change against drone only
  eight_controls.csv    mIoU and mangrove IoU lost under each evaluation-time variant
  summary8.csv          shared columns (metric = miou, mangrove_iou, iou_<class>)

A class is scored at a site when the site's test tiles hold at least min_class_px hand-labelled
pixels of it; mIoU is the mean over the scored classes, the same classes for every arm.

    python -m fusion.report8
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import COLUMNS, load_config
from .report import features_name, kind_of, md, paired, pm
from .train8 import CLASSES, iou_from


def kind8(v):
    if v.startswith("mean"):
        return (v.split(":")[1] if ":" in v else "all"), "mean input"
    return kind_of(v)


def inventory(cfg):
    data = Path(cfg["data_dir"])
    rows = []
    for c in json.loads((data / "chunks8.json").read_text()):
        m = json.loads((data / "tiles8" / c["name"] / "meta.json").read_text())
        rows.append(dict(site=c["site"], chunk=c["name"], label_file=Path(c["mask"]).name, tiles=m["n_tiles"],
                         **{n: v for n, v in zip(CLASSES, m["class_px"])}))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config")
    a = ap.parse_args()
    cfg = load_config(a.config)
    res = Path(cfg["results_dir"])
    min_px = cfg.get("min_class_px", 100000)
    inv = inventory(cfg)
    site_tot = inv.groupby("site").agg(chunks=("chunk", "size"), **{n: (n, "sum") for n in CLASSES}).reset_index()
    inv.to_csv(res / "eight_inventory.csv", index=False)

    rows, conf, ctl = [], [], []
    for f in sorted((res / "runs8").glob("*.json")):
        r = json.loads(f.read_text())
        key = dict(arch="resnet18", features=features_name(r), split=r["split"], seed=r["seed"])
        for site, cms in r["confusion"].items():
            cms = np.array(cms, float)
            scored = cms[0].sum(1) >= min_px
            for v, name in enumerate(r["variants"]):
                if not r["available"].get(site, {}).get(name, True):
                    continue
                iou = iou_from(cms[v], min_px)
                d = dict(**key, site=site, miou=float(np.nanmean(iou)), mangrove_iou=float(iou[0]))
                if v == 0:
                    rows.append(dict(d, commit=r["commit"], date=r["date"], scored=", ".join(n for n, s in zip(CLASSES, scored) if s),
                                     **{f"iou_{n}": iou[k] for k, n in enumerate(CLASSES)}))
                    share = cms[0] / np.maximum(cms[0].sum(1, keepdims=True), 1)
                    for i in np.flatnonzero(scored):
                        for j in range(len(CLASSES)):
                            conf.append(dict(**key, site=site, true=CLASSES[i], predicted=CLASSES[j], share=share[i, j]))
                ctl.append(dict(d, variant=name))
    base, conf, ctl = pd.DataFrame(rows), pd.DataFrame(conf), pd.DataFrame(ctl)
    keys = ["arch", "split", "site"]
    metrics = ["miou", "mangrove_iou"] + [f"iou_{n}" for n in CLASSES]
    arms = pd.concat([paired(base.dropna(subset=[m]), m, keys).assign(metric=m) for m in metrics if base[m].notna().any()], ignore_index=True)
    arms.round(4).to_csv(res / "eight_arms.csv", index=False)

    cf = paired(conf.assign(site=lambda d: d.site + "|" + d.true + "|" + d.predicted), "share", keys)
    cf[["site", "true", "predicted"]] = cf.site.str.split("|", expand=True)
    cf.round(4).to_csv(res / "eight_confusion.csv", index=False)

    k2 = keys + ["features", "seed"]
    b = ctl[ctl.variant == "base"].set_index(k2)[["miou", "mangrove_iou"]].add_prefix("base_")
    c = ctl[ctl.variant != "base"].join(b, on=k2)
    c["miou_drop"], c["mangrove_drop"] = c.base_miou - c.miou, c.base_mangrove_iou - c.mangrove_iou
    c[["input", "kind"]] = [kind8(v) for v in c.variant]
    per_seed = c.groupby(k2 + ["input", "kind"])[["miou_drop", "mangrove_drop"]].mean().reset_index()
    controls = per_seed.groupby(keys + ["features", "input", "kind"]).agg(
        seeds=("miou_drop", "size"), miou_drop=("miou_drop", "mean"), miou_drop_sd=("miou_drop", "std"),
        mangrove_drop=("mangrove_drop", "mean"), mangrove_drop_sd=("mangrove_drop", "std")).reset_index()
    controls.round(4).to_csv(res / "eight_controls.csv", index=False)

    out = []
    for r in base.itertuples():
        for m in metrics:
            v = base.loc[r.Index, m]
            if pd.notna(v):
                out.append(dict(package="wp9", model="resnet18_unet_8class", features=r.features, split=r.split, region=r.site, seed=r.seed,
                                n_labels="", metric=m.replace(" / ", "_").replace(" ", "_"), value=round(float(v), 5), commit=r.commit,
                                date=r.date, notes="hand 8-class relabels, 0.1 m; miou over classes with enough test pixels"))
    pd.DataFrame(out)[COLUMNS].to_csv(res / "summary8.csv", index=False)

    t = ["# WP9 8-class tables (generated by `python -m fusion.report8`; all numbers measured)\n",
         "## Hand-labelled pixels per class and site (millions of 0.1 m pixels, whole chunks)\n",
         md(site_tot.assign(**{n: site_tot[n] / 1e6 for n in CLASSES}), 2), "",
         "## Classes scored per split and site (at least %d labelled pixels in the test tiles)\n" % min_px,
         md(base.groupby(["split", "site"]).scored.first().reset_index()), ""]
    for m, title in (("miou", "mIoU over the scored classes"), ("mangrove_iou", "Mangrove IoU")):
        d = arms[arms.metric == m]
        d = d.assign(value=[pm(x, s) for x, s in zip(d["mean"], d.sd)], diff=[pm(x, s) for x, s in zip(d.diff_mean, d.diff_sd)],
                     range=[f"{lo:+.3f} to {hi:+.3f}" for lo, hi in zip(d.diff_min, d.diff_max)])
        d.loc[d.features == "drone", ["diff", "range"]] = ""
        t += [f"## {title} (mean ± sd over seeds; diff = paired difference against drone only)\n",
              md(d[["split", "site", "features", "n", "value", "diff", "range", "clear"]]), ""]
    pc = arms[arms.metric.str.startswith("iou_")].assign(cls=lambda d: d.metric.str[4:])
    wide = pc.assign(cell=[f"{m:.3f} ({d:+.3f}{'*' if c else ''})" if f != "drone" else f"{m:.3f}"
                           for m, d, c, f in zip(pc["mean"], pc.diff_mean, pc.clear, pc.features)])
    wide = wide.pivot_table(index=["split", "site", "features"], columns="cls", values="cell", aggfunc="first").reset_index()
    t += ["## Per-class IoU: mean over seeds (paired difference against drone only; * = clear of seed noise)\n",
          md(wide[["split", "site", "features"] + [n for n in CLASSES if n in wide]].fillna("")), ""]
    big = cf[(cf.features != "drone") & (cf.true != cf.predicted) & ((cf.base_mean > 0.02) | (cf["mean"] > 0.02))]
    big = big.reindex(big.diff_mean.abs().sort_values(ascending=False).index)
    t += ["## Confusion pairs that move most (share of the true class's pixels given the predicted class)\n",
          md(big[big.diff_mean.abs() > 0.02][["split", "site", "true", "predicted", "features", "base_mean", "mean", "diff_mean", "diff_sd", "clear"]].head(60)), ""]
    s = controls.assign(drop=[pm(m, sd) for m, sd in zip(controls.miou_drop, controls.miou_drop_sd)])
    w = s.pivot_table(index=["split", "site", "features", "input"], columns="kind", values="drop", aggfunc="first").reset_index()
    order = [c for c in ["shuffled", "mean input", "shift 1 px", "shift 2 px", "year -2", "year -1", "year +1", "year +2", "off season"] if c in w]
    t += ["## Controls: mIoU lost (mean ± sd over seeds)\n", md(w[["split", "site", "features", "input"] + order].fillna("")), ""]
    (res / "tables8.md").write_text("\n".join(t), encoding="utf-8")
    print(f"{len(base.groupby(['features', 'split', 'seed']))} runs -> {res / 'tables8.md'}")


if __name__ == "__main__":
    main()
