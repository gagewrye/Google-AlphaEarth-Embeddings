"""Round seven tables (new files only): whole-input dropout on the 8-class fusion designs.

  fusion8_dropout.csv          per split, site, design, dropout (0, 0.3, 0.5) and variant (present / missing), mIoU and
                               per-class IoU: mean, sd over seeds, paired difference against drone only, clear flag
  fusion8_dropout_vs_nodrop.csv  per split, site, design, dropout > 0 and variant: dropout run minus the same design
                               without dropout, paired by seed, with its clear flag
  fusion8_dropout_summary.csv  mean over the five split/site rows: gain against drone only, worst row, clear gains / losses
  tables_r7.md

Drone + AlphaEarth (one year). Reads results/runs8 (drone only and bottleneck without dropout), results/runs8_r6
(FiLM and late without dropout) and results/runs8_r7 (round seven, with dropout). Nothing is retrained here.
"Clear" and the 100k-pixel class rule are those of report_r6.

    python -m fusion.report_r7
    python -m fusion.report_r7 --designs early bottleneck film late --suffix _r7b   # with the early-fusion addition
"""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .common import load_config
from .report import md, pm
from .report_r6 import clear, fmt, metrics8, versus

DESIGNS = ["bottleneck", "film", "late"]
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
SUBS = ("runs8", "runs8_r6", "runs8_r7")


def rows_of(r, min_px):
    out = []
    for site, cm in r["confusion"].items():
        cm = np.array(cm, float)
        scored = cm[0].sum(1) >= min_px
        for vn, lab in (("base", "present"), ("mean", "missing")):
            if vn not in r["variants"]:
                continue
            for m, val in metrics8(cm[r["variants"].index(vn)], scored).items():
                out.append(dict(split=r["split"], site=site, design=r["fusion"] if r["inputs"] else "drone only",
                                dropout=float(r.get("aux_dropout") or 0.0), seed=r["seed"], variant=lab, metric=m, value=val))
    return out


def load(res, min_px):
    """Drone only and drone + AlphaEarth (one year, flight-year training) with bottleneck, FiLM or late fusion."""
    rows = []
    for sub in SUBS:
        for f in sorted((res / sub).glob("*.json")) if (res / sub).exists() else []:
            r = json.loads(f.read_text())
            if r.get("shuffle_train") or r["arm"] not in ("drone", "drone_ae") or r.get("train_tags", ["flight"]) != ["flight"]:
                continue
            if r["arm"] == "drone_ae" and r["fusion"] not in DESIGNS:
                continue
            rows += rows_of(r, min_px)
    df = pd.DataFrame(rows)
    return df.drop_duplicates(["split", "site", "design", "dropout", "seed", "variant", "metric"]) if len(df) else df


def against_nodrop(df):
    """Each dropout model minus the same design without dropout, paired by seed."""
    out = []
    fused = df[df.design != "drone only"]
    for (sp, st, des, var, m), g in fused.groupby(["split", "site", "design", "variant", "metric"]):
        p0 = g[g.dropout == 0].set_index("seed").value
        for p, h in g[g.dropout > 0].groupby("dropout"):
            v = h.set_index("seed").value
            diff = (v - p0).dropna()
            out.append(dict(split=sp, site=st, design=des, dropout=p, variant=var, metric=m, seeds=len(diff),
                            minus_nodrop=diff.mean() if len(diff) else np.nan, minus_nodrop_sd=diff.std() if len(diff) > 1 else np.nan,
                            minus_nodrop_clear=clear(diff, v.std(), p0.std()) if len(diff) else False))
    return pd.DataFrame(out)


def summary(t):
    mi = t[t.metric == "miou"]
    rows = []
    for (des, p, var), g in mi.groupby(["design", "dropout", "variant"]):
        rows.append(dict(design=des, dropout=p, variant=var, rows=len(g), min_seeds=int(g.seeds.min()), mean_vs_drone=g.vs_drone.mean(),
                         worst=g.vs_drone.min(), clear_gains=int((g.vs_drone_clear & (g.vs_drone > 0)).sum()),
                         clear_losses=int((g.vs_drone_clear & (g.vs_drone < 0)).sum())))
    s = pd.DataFrame(rows)
    if len(s):   # share of the no-dropout gain (input present) that each dropout model keeps, mean over rows
        g0 = s[(s.dropout == 0) & (s.variant == "present")].set_index("design").mean_vs_drone
        s["gain_kept_share"] = [v / g0[d] if var == "present" and p > 0 and d in g0 and g0[d] > 0 else np.nan
                                for d, p, var, v in zip(s.design, s.dropout, s.variant, s.mean_vs_drone)]
    return s


def class_table(t, variant):
    cl = t[(t.metric != "miou") & (t.variant == variant)]
    cols = [(d, p) for d in DESIGNS for p in sorted(cl.dropout.unique()) if ((cl.design == d) & (cl.dropout == p)).any()]
    rows = []
    for (sp, st, m), g in cl.groupby(["split", "site", "metric"]):
        rec = dict(split=sp, site=st, cls=m[4:], drone=f"{g.drone.iloc[0]:.3f}")
        for d, p in cols:
            h = g[(g.design == d) & (g.dropout == p)]
            rec[f"{d} {p:g}"] = "" if h.empty else fmt(h.vs_drone.iloc[0], h.vs_drone_clear.iloc[0])
        rows.append(rec)
    return md(pd.DataFrame(rows))


def main(argv=None):
    global DESIGNS
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--designs", nargs="+", default=DESIGNS)
    ap.add_argument("--suffix", default="", help="added to every output file name")
    a = ap.parse_args(argv)
    DESIGNS = a.designs
    sfx = a.suffix
    cfg = load_config()
    res = Path(cfg["results_dir"])
    min_px = cfg.get("min_class_px", 100000)
    df = load(res, min_px)
    base = df.design.eq("drone only") & df.variant.eq("present")
    t = versus(df[~df.design.eq("drone only") | base], ["split", "site", "design", "dropout", "variant", "metric"], base)
    t.round(4).to_csv(res / f"fusion8_dropout{sfx}.csv", index=False)
    nd = against_nodrop(df)
    nd.round(4).to_csv(res / f"fusion8_dropout_vs_nodrop{sfx}.csv", index=False)
    s = summary(t)
    s.round(4).to_csv(res / f"fusion8_dropout_summary{sfx}.csv", index=False)

    lines = ["# Round seven (generated by `python -m fusion.report_r7`)\n",
             "8 classes, drone + AlphaEarth (one year). Mean over seeds 0-2; differences paired against drone only by seed; `*` = clear "
             "of seed noise (all seeds agree in sign, mean larger than both seed sds). `missing` = the embedding set to its training mean. "
             "Dropout 0 rows are the existing round-six / 8-class runs.\n"]
    mi = t[t.metric == "miou"]
    rows = []
    for (sp, st), g in mi.groupby(["split", "site"]):
        rec = dict(split=sp, site=st, drone=pm(g.drone.iloc[0], g.drone_sd.iloc[0]))
        for d in DESIGNS:
            for p in sorted(g.dropout.unique()):
                h = g[(g.design == d) & (g.dropout == p)]
                if h.empty:
                    continue
                cell = []
                for var in ("present", "missing"):
                    x = h[h.variant == var]
                    cell.append("" if x.empty else f"{x['mean'].iloc[0]:.3f} ({fmt(x.vs_drone.iloc[0], x.vs_drone_clear.iloc[0])})")
                rec[f"{d} {p:g}: present / missing"] = " / ".join(cell)
        rows.append(rec)
    lines += ["## mIoU by design and dropout (difference against drone only)\n", md(pd.DataFrame(rows)), ""]
    lines += ["## Mean over the five split/site rows (mIoU)\n",
              "`gain_kept_share` = mean gain with the input present as a share of the same design's gain without dropout.\n",
              md(s), ""]
    x = nd[nd.metric == "miou"] if len(nd) else nd
    if len(x):
        w = x.assign(v=[fmt(a, c) for a, c in zip(x.minus_nodrop, x.minus_nodrop_clear)]).pivot_table(
            index=["split", "site"], columns=["design", "dropout", "variant"], values="v", aggfunc="first").reset_index()
        w.columns = [" ".join(f"{c:g}" if isinstance(c, float) else str(c) for c in col if str(c)) for col in w.columns]
        lines += ["## Dropout model minus the same design without dropout, paired by seed (mIoU)\n", md(w.fillna("")), ""]
    mg = t[t.metric == "iou_mangrove"]
    rows = []
    for (sp, st), g in mg.groupby(["split", "site"]):
        rec = dict(split=sp, site=st, drone=pm(g.drone.iloc[0], g.drone_sd.iloc[0]))
        for d in DESIGNS:
            for p in sorted(g.dropout.unique()):
                h = g[(g.design == d) & (g.dropout == p)].set_index("variant")
                if len(h):
                    rec[f"{d} {p:g}: present / missing"] = " / ".join(
                        fmt(h.vs_drone.get(v), h.vs_drone_clear.get(v)) if v in h.index else "" for v in ("present", "missing"))
        rows.append(rec)
    lines += ["## Mangrove IoU, difference against drone only (present / missing)\n", md(pd.DataFrame(rows)), ""]
    for var in ("present", "missing"):
        lines += [f"## Per class with the input {var}: IoU difference against drone only\n", class_table(t, var), ""]
    runs = [json.loads(f.read_text()) for f in sorted((res / "runs8_r7").glob("*.json"))] if (res / "runs8_r7").exists() else []
    if runs:
        sec = pd.Series({r["name"]: sum(r["epoch_s"]) for r in runs})
        by = pd.DataFrame([dict(design=r["fusion"], dropout=r["aux_dropout"], s=sum(r["epoch_s"])) for r in runs]).groupby(["design", "dropout"]).s.agg(["size", "sum"])
        lines += [f"Round seven training time (sum of epoch times in the {len(runs)} run files, evaluation not included): "
                  f"{sec.sum() / 3600:.2f} h; per run {sec.min():.0f}-{sec.max():.0f} s.\n",
                  "; ".join(f"{d} {p:g}: {n} runs, {t / 3600:.2f} h" for (d, p), (n, t) in by.iterrows()) + "\n"]
    (res / f"tables_r7{sfx}.md").write_text("\n".join(lines), encoding="utf-8")
    print("->", (res / f"tables_r7{sfx}.md").resolve())


if __name__ == "__main__":
    main()
