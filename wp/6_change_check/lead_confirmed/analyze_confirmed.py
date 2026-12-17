"""Lead: is confirmed multi-year mangrove loss real? Step 3: join blind labels to the key.

Truth per pixel, from the blind labels (2017-18 vs 2024-25):
  real        changed == yes (lasting change of physical cover)
  veg_loss    real, and woody or herbaceous before, neither after
  woody_loss  real, woody before, not woody after
Canopy proxy: Sentinel-2 NDVI of the pixel in the 2017-18 median (the image the labeller saw,
read from the render cache); "green at the start" = NDVI >= 0.5.

Writes lead_confirmed/results/labels/:
  joined.csv        key + labels + NDVI
  controls.csv      labeller sensitivity on the positive controls (large sustained NDVI drop,
                    chosen without any map) and specificity on stable-mangrove controls
  precision.csv     confirmed loss and edge loss: share that is real / vegetation loss / woody
                    loss; weighted by each region's number of such pixels (stratified bootstrap
                    interval) and unweighted (Wilson)
  by_region.csv     the same per region (Wilson)
  by_green.csv      the same split by starting greenness
  round1_bound.csv  what the measured sensitivity implies for round 1's precision of 0.028
  summary_rows.csv  rows in the team's summary.csv format

usage: python lead_confirmed/analyze_confirmed.py   (from wp/6_change_check)
"""
import argparse
import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from wp6lib import summary_rows, wilson  # noqa: E402

VEG = ("woody", "herbaceous")
TRUTHS = ("real", "veg_loss", "woody_loss")


def pixel_ndvi(cache, pid, year, c=54):
    """NDVI of the target pixel in the period median the labeller saw (nan if no clear look)."""
    f = Path(cache) / f"{pid}_{year}.npz"
    if not f.exists():
        return np.nan
    z = np.load(f)
    if "median" not in z:
        return np.nan
    b4, b8 = z["median"][2, c, c], z["median"][3, c, c]
    return float((b8 - b4) / (b8 + b4)) if np.isfinite(b4 + b8) and b8 + b4 > 0 else np.nan


def add_truth(d):
    d = d.copy()
    d["real"] = d.changed == "yes"
    d["veg_loss"] = d.real & d.from_class.isin(VEG) & ~d.to_class.isin(VEG)
    d["woody_loss"] = d.real & (d.from_class == "woody") & (d.to_class != "woody")
    return d


def share(g, col, weighted=False, n_boot=2000, seed=0):
    """Share of rows with `col` true. Unweighted with a Wilson interval, or weighted by `weight`
    with a bootstrap interval resampled inside regions."""
    if not len(g):
        return dict(n=0, k=0, share=np.nan, lo=np.nan, hi=np.nan)
    k = int(g[col].sum())
    if not weighted:
        lo, hi = wilson(k, len(g))
        return dict(n=len(g), k=k, share=k / len(g), lo=lo, hi=hi)
    v, w = g[col].values.astype(float), g.weight.values.astype(float)
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(g.region.values == r) for r in g.region.unique()]
    boots = []
    for _ in range(n_boot):
        p = np.concatenate([rng.choice(i, len(i)) for i in groups])
        boots.append((v[p] * w[p]).sum() / w[p].sum())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return dict(n=len(g), k=k, share=float((v * w).sum() / w.sum()), lo=float(lo), hi=float(hi))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", default=str(HERE / "results/sample/key.csv"))
    ap.add_argument("--labels", default=str(HERE / "results/labels"))
    ap.add_argument("--cache", default=str(HERE.parent / "data/lead_confirmed/label_chips_cache"))
    ap.add_argument("--round1-precision", type=float, default=0.028)
    ap.add_argument("--green", type=float, default=0.5)
    a = ap.parse_args()
    out = Path(a.labels)
    key = pd.read_csv(a.key)
    lab = pd.read_csv(out / "labels_round1.csv", keep_default_na=False)
    d = add_truth(key.merge(lab, on="id", validate="one_to_one"))
    assert len(d) == len(key), "every sampled pixel needs a label"
    d["ndvi_before"] = [pixel_ndvi(a.cache, i, y) for i, y in zip(d.id, d.year_before)]
    d["ndvi_after"] = [pixel_ndvi(a.cache, i, y) for i, y in zip(d.id, d.year_after)]
    d["green_start"] = np.where(d.ndvi_before.isna(), "unknown", np.where(d.ndvi_before >= a.green, "green", "not green"))
    d.round(4).to_csv(out / "joined.csv", index=False)

    pos, stab = d[d.stratum == "positive_control"], d[d.stratum == "stable_mangrove"]
    ctrl = [dict(control="positive (NDVI drop): labelled changed", **share(pos, "real")),
            dict(control="positive (NDVI drop): labelled vegetation loss", **share(pos, "veg_loss")),
            dict(control="positive, not also flagged by the map: labelled changed", **share(pos[~pos.map_loss], "real")),
            dict(control="stable mangrove: labelled not changed", **share(stab.assign(no=~stab.real), "no")),
            dict(control="stable mangrove with |NDVI change| < 0.1: labelled not changed",
                 **share(stab[(stab.ndvi_before - stab.ndvi_after).abs() < 0.1].assign(no=lambda g: ~g.real), "no"))]
    ctrl = pd.DataFrame(ctrl)
    ctrl.round(4).to_csv(out / "controls.csv", index=False)

    prec, reg, green = [], [], []
    for s in ("confirmed_loss", "edge_loss"):
        g = d[d.stratum == s]
        for t in TRUTHS:
            prec.append(dict(stratum=s, truth=t, estimate="weighted by region", **share(g, t, weighted=True)))
            prec.append(dict(stratum=s, truth=t, estimate="unweighted", **share(g, t)))
            for r, gg in g.groupby("region"):
                reg.append(dict(stratum=s, truth=t, region=r, **share(gg, t)))
            for k, gg in g.groupby("green_start"):
                green.append(dict(stratum=s, truth=t, split="NDVI 2017-18", group=k, **share(gg, t)))
            for k, gg in g.groupby(np.where(g.from_class == "woody", "labelled woody before", "labelled not woody before")):
                green.append(dict(stratum=s, truth=t, split="labeller's before class", group=k, **share(gg, t)))
    prec, reg, green = pd.DataFrame(prec), pd.DataFrame(reg), pd.DataFrame(green)
    prec.round(4).to_csv(out / "precision.csv", index=False)
    reg.round(4).to_csv(out / "by_region.csv", index=False)
    green.round(4).to_csv(out / "by_green.csv", index=False)
    mix = (d[d.stratum.isin(["confirmed_loss", "edge_loss"])]
           .assign(kind=lambda g: g.from_class + " -> " + g.to_class + " (" + g.cause + ")")
           .groupby(["stratum", "kind"]).size().rename("n").reset_index().sort_values(["stratum", "n"], ascending=[True, False]))
    mix.to_csv(out / "what_loss_is.csv", index=False)

    sens = ctrl.iloc[0]
    p1 = a.round1_precision
    bound = pd.DataFrame([dict(
        round1_precision=p1, sensitivity=sens.share, sensitivity_lo=sens.lo, sensitivity_hi=sens.hi, n_positive=sens.n,
        precision_if_labels_miss_at_this_rate=min(1.0, p1 / sens.share) if sens.share > 0 else np.nan,
        precision_at_sensitivity_lower_bound=min(1.0, p1 / sens.lo) if sens.lo > 0 else np.nan)])
    bound.round(4).to_csv(out / "round1_bound.csv", index=False)

    pd.set_option("display.width", 220)
    print(ctrl.round(3).to_string(index=False))
    print(prec.round(3).to_string(index=False))
    print(reg[reg.truth == "veg_loss"].round(3).to_string(index=False))
    print(green.round(3).to_string(index=False))
    print(mix.groupby("stratum").head(8).to_string(index=False))
    print(bound.round(3).to_string(index=False))
    print(d.groupby("stratum").confidence.value_counts().unstack(fill_value=0).to_string())

    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=HERE).stdout.strip()
    rows = []
    for r in prec[prec.estimate == "weighted by region"].to_dict("records"):
        rows.append(dict(model="shipped logreg maps, report rule", features="alphaearth", split="blind sample, all temporal chips",
                         region="all", seed=0, n_labels=r["n"], metric=f"{r['stratum']}_precision_{r['truth']}",
                         value=round(r["share"], 4), notes=f"2017-18 vs 2024-25, blind agent labels; 95% CI {r['lo']:.3f}-{r['hi']:.3f}"))
    for r in reg[reg.truth == "veg_loss"].to_dict("records"):
        rows.append(dict(model="shipped logreg maps, report rule", features="alphaearth", split="blind sample, all temporal chips",
                         region=r["region"], seed=0, n_labels=r["n"], metric=f"{r['stratum']}_precision_veg_loss",
                         value=round(r["share"], 4), notes=f"Wilson 95% CI {r['lo']:.3f}-{r['hi']:.3f}"))
    for r in ctrl.to_dict("records")[:1] + ctrl.to_dict("records")[3:4]:
        rows.append(dict(model="blind agent labeller", features="sentinel-2 chips", split="control pixels", region="all", seed=0,
                         n_labels=r["n"], metric="labeller_sensitivity" if r["control"].startswith("positive") else "labeller_specificity",
                         value=round(r["share"], 4), notes=f"{r['control']}; Wilson 95% CI {r['lo']:.3f}-{r['hi']:.3f}"))
    summary_rows(rows, commit, date.today().isoformat()).to_csv(out / "summary_rows.csv", index=False)


if __name__ == "__main__":
    main()
