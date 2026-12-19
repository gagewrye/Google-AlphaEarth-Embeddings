"""Round six tables (new files only): the fusion point on the 8 classes, and the deliverable candidate.

  fusion8_designs.csv     8-class, per split, site, input, design and variant (present / missing), mIoU and
                          per-class IoU: mean, sd over seeds, paired difference against drone only, clear flag
  fusion_binary_rank.csv  the same designs on the binary site-held-out runs (mangrove IoU; from missing.csv)
  candidate_binary.csv    binary, site held out: FiLM + 30% input dropout with one AlphaEarth year or the 3-year
                          stack, at every centre year 2017-2025 and with the input missing; drone only beside it
  candidate8.csv          the same candidate on the 8 classes (mIoU)
  tables_r6.md

Reads results/runs8 (drone only, bottleneck), results/runs8_r6 (round six), results/missing.csv,
results/dropout_designs.csv, results/runs_temporal_r6 (fusion.temporal --set r6) and the binary
drone-only run files. "Clear": all seeds agree in sign and the mean difference is larger than the
seed sd of both sides. A class counts at a site only with at least 100k test pixels.

    python -m fusion.report_r6
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import load_config
from .report import md, pm
from .train8 import CLASSES, iou_from

DESIGNS = ["bottleneck", "early", "film", "late"]
INP = {"drone_ae": "AlphaEarth", "drone_s2": "Sentinel-2", "drone_ae3": "AlphaEarth 3-year stack", "drone": "drone only"}
SITES = ["jamaica", "la_paz", "puerto_san_carlos"]


def clear(d, a, b):
    d = pd.Series(d).dropna()
    return bool(len(d) >= 3 and np.sign(d.min()) == np.sign(d.max()) and d.min() != 0 and abs(d.mean()) > max(a, b))


def metrics8(cm, scored):
    iou = iou_from(cm, 1)
    out = {f"iou_{c}": iou[k] for k, c in enumerate(CLASSES) if scored[k]}
    out["miou"] = float(np.mean([iou[k] for k in range(len(CLASSES)) if scored[k]]))
    return out


def load8(res, min_px):
    rows = []
    files = [(f, "runs8") for f in sorted((res / "runs8").glob("*.json"))] + [(f, "runs8_r6") for f in sorted((res / "runs8_r6").glob("*.json"))]
    for f, sub in files:
        r = json.loads(f.read_text())
        if r.get("shuffle_train") or r["arm"] not in INP:
            continue
        if sub == "runs8" and r["fusion"] not in ("bottleneck", "none"):
            continue
        for site, cm in r["confusion"].items():
            cm = np.array(cm, float)
            scored = cm[0].sum(1) >= min_px
            for vn in ("base", "mean"):
                if vn not in r["variants"]:
                    continue
                for m, val in metrics8(cm[r["variants"].index(vn)], scored).items():
                    rows.append(dict(split=r["split"], site=site, arm=r["arm"], design=r["fusion"], dropout=r.get("aux_dropout", 0.0) or 0.0,
                                     seed=r["seed"], variant="present" if vn == "base" else "missing", metric=m, value=val))
    return pd.DataFrame(rows)


def versus(df, keys, base_mask):
    """Mean, sd and the paired difference against drone only (present) for each group of keys."""
    drone = df[base_mask].set_index(["split", "site", "metric", "seed"]).value
    out = []
    for k, g in df[~base_mask].groupby(keys):
        rec = dict(zip(keys, k))
        v = g.set_index("seed").value
        d0 = drone.loc[(rec["split"], rec["site"], rec["metric"])] if (rec["split"], rec["site"], rec["metric"]) in drone.index.droplevel(3) else None
        rec.update(seeds=len(v), mean=v.mean(), sd=v.std())
        if d0 is not None:
            diff = (v - d0).dropna()
            rec.update(drone=d0.mean(), drone_sd=d0.std(), vs_drone=diff.mean(), vs_drone_sd=diff.std(), vs_drone_clear=clear(diff, v.std(), d0.std()))
        out.append(rec)
    return pd.DataFrame(out)


def fmt(v, c):
    return "" if pd.isna(v) else f"{v:+.3f}{'*' if c else ''}"


def binary_rank(res, cfg):
    m = pd.concat([pd.read_csv(res / "missing.csv")], ignore_index=True)
    m = m[(m.arch == "resnet18") & m.arm.isin(["drone_ae", "drone_s2"]) & m.split.str.startswith("loso_") & m.fusion.isin(DESIGNS)
          & (m.site == m.split.str[5:]) & m.variant.isin(["base", "mean"])]
    m = m[m.run == [f"resnet18_{a}_{f}_{s}_s{e}" for a, f, s, e in zip(m.arm, m.fusion, m.split, m.seed)]]
    drone = {}
    for f in (res / "runs").glob("resnet18_drone_loso_*_s*.json"):
        r = json.loads(f.read_text())
        if r["config"]["epochs"] == cfg["epochs"]:
            drone[(r["split"][5:], r["seed"])] = r["sites"][r["split"][5:]]["variants"]["base"]["mangrove_iou"]
    dr = pd.Series(drone)
    rows = []
    for (arm, des, site), g in m.groupby(["arm", "fusion", "site"]):
        d = dr.xs(site, level=0)
        for vn, lab in (("base", "present"), ("mean", "missing")):
            v = g[g.variant == vn].set_index("seed").mangrove_iou
            diff = (v - d).dropna()
            rows.append(dict(input=INP[arm], design=des, site=site, variant=lab, seeds=len(v), mean=v.mean(), sd=v.std(),
                             vs_drone=diff.mean(), vs_drone_sd=diff.std(), vs_drone_clear=clear(diff, v.std(), d.std())))
    return pd.DataFrame(rows), dr


def load_r6(res, task, min_px):
    rows = []
    for f in sorted((res / "runs_temporal_r6").glob(f"{task}_*.json")):
        r = json.loads(f.read_text())
        for site, counts in r["counts"].items():
            counts = np.array(counts, float)
            fy = r["flight_year"][site]
            if task == "eight":
                cms = counts.reshape(len(counts), len(CLASSES), len(CLASSES))
                scored = cms[0].sum(1) >= min_px
            for v, vn in enumerate(r["variants"]):
                if task == "eight":
                    val = metrics8(cms[v], scored)["miou"]
                else:
                    tp, fp, fn, tn = counts[v]
                    val = tp / max(tp + fp + fn, 1)
                year = int(vn[1:]) if vn.startswith("y") else None
                rows.append(dict(split=r["split"], site=site, model=INP[r["arm"]], seed=r["seed"], variant=vn, year=year,
                                 offset=None if year is None else year - fy, value=val))
    return pd.DataFrame(rows)


def candidate(df, drone, label):
    """Per split, site and model: present (flight year), missing, every centre year; paired against drone only
    and the stack against the single year."""
    out = []
    for (sp, st), g in df.groupby(["split", "site"]):
        d = drone.loc[(sp, st)] if (sp, st) in drone.index.droplevel(2) else None
        piv = {mod: h.pivot_table(index="seed", columns="variant", values="value") for mod, h in g.groupby("model")}
        fy = g[g.offset == 0].variant.iloc[0]
        for mod, p in piv.items():
            years = [c for c in p.columns if c.startswith("y")]
            rec = dict(split=sp, site=st, model=mod, drone=np.nan if d is None else d.mean(), drone_sd=np.nan if d is None else d.std(),
                       years_scored=f"{years[0][1:]}-{years[-1][1:]}", n_years=len(years))
            for col, lab in ((fy, "present"), ("mean", "missing")):
                v = p[col]
                rec[lab], rec[f"{lab}_sd"] = v.mean(), v.std()
                if d is not None:
                    diff = (v - d).dropna()
                    rec[f"{lab}_vs_drone"], rec[f"{lab}_vs_drone_clear"] = diff.mean(), clear(diff, v.std(), d.std())
            ym = p[years].mean()
            rec["worst_year"], rec["worst"] = int(ym.idxmin()[1:]), ym.min()
            if d is not None:
                gains = p[years].sub(d, axis=0)
                rec["worst_year_vs_drone"] = gains.mean().min()
                rec["years_below_drone_clear"] = int(sum(clear(gains[c], p[c].std(), d.std()) and gains[c].mean() < 0 for c in years))
                rec["years_gain_clear"] = int(sum(clear(gains[c], p[c].std(), d.std()) and gains[c].mean() > 0 for c in years))
            rec["max_change_from_flight"] = float((ym - p[fy].mean()).abs().max())
            if mod != "AlphaEarth" and "AlphaEarth" in piv:
                q = piv["AlphaEarth"]
                for col, lab in ((fy, "present"), ("mean", "missing")):
                    diff = (p[col] - q[col]).dropna()
                    rec[f"stack_minus_single_{lab}"], rec[f"stack_minus_single_{lab}_sd"] = diff.mean(), diff.std()
                    rec[f"stack_minus_single_{lab}_clear"] = clear(diff, p[col].std(), q[col].std())
            out.append(rec)
    return pd.DataFrame(out).assign(task=label)


def main():
    cfg = load_config()
    res = Path(cfg["results_dir"])
    min_px = cfg.get("min_class_px", 100000)
    lines = ["# Round six (generated by `python -m fusion.report_r6`)\n",
             "Mean ± sd over seeds 0-2; differences paired against drone only by seed; `*` = clear of seed noise "
             "(all seeds agree in sign, mean larger than both seed sds). `missing` = the satellite input set to its training mean.\n"]

    # 1. fusion point, 8 classes
    df = load8(res, min_px)
    df = df[df.dropout == 0]
    base = df.arm == "drone"
    t = versus(df[df.variant.eq("present") | ~base], ["split", "site", "arm", "design", "variant", "metric"], base & df.variant.eq("present"))
    t.round(4).to_csv(res / "fusion8_designs.csv", index=False)
    mi = t[t.metric == "miou"]
    for inp in ("drone_ae", "drone_s2"):
        x = mi[mi.arm == inp]
        if x.empty:
            continue
        rows = []
        for (sp, st), g in x.groupby(["split", "site"]):
            rec = dict(split=sp, site=st, drone=pm(g.drone.iloc[0], g.drone_sd.iloc[0]))
            for des in DESIGNS:
                for var in ("present", "missing"):
                    h = g[(g.design == des) & (g.variant == var)]
                    rec[f"{des} {var}"] = "" if h.empty else f"{h['mean'].iloc[0]:.3f} ({fmt(h.vs_drone.iloc[0], h.vs_drone_clear.iloc[0])})"
            rows.append(rec)
        lines += [f"## 8 classes, {INP[inp]}: mIoU by fusion design (difference against drone only)\n", md(pd.DataFrame(rows)), ""]
        cl = t[(t.arm == inp) & (t.metric != "miou") & (t.variant == "present")]
        rows = []
        for (sp, st, m), g in cl.groupby(["split", "site", "metric"]):
            rec = dict(split=sp, site=st, cls=m[4:], drone=f"{g.drone.iloc[0]:.3f}")
            for des in DESIGNS:
                h = g[g.design == des]
                rec[des] = "" if h.empty else fmt(h.vs_drone.iloc[0], h.vs_drone_clear.iloc[0])
            rows.append(rec)
        lines += [f"### {INP[inp]}, per class with the input present: IoU difference against drone only\n", md(pd.DataFrame(rows)), ""]
        cl = t[(t.arm == inp) & (t.metric != "miou") & (t.variant == "missing")]
        rows = []
        for (sp, st, m), g in cl.groupby(["split", "site", "metric"]):
            rec = dict(split=sp, site=st, cls=m[4:], drone=f"{g.drone.iloc[0]:.3f}")
            for des in DESIGNS:
                h = g[g.design == des]
                rec[des] = "" if h.empty else fmt(h.vs_drone.iloc[0], h.vs_drone_clear.iloc[0])
            rows.append(rec)
        lines += [f"### {INP[inp]}, per class with the input missing: IoU difference against drone only\n", md(pd.DataFrame(rows)), ""]
        s = x.groupby(["design", "variant"]).agg(rows=("vs_drone", "size"), mean_vs_drone=("vs_drone", "mean"), worst=("vs_drone", "min"),
                                                 clear_gains=("vs_drone_clear", lambda c: int((c & (x.loc[c.index, "vs_drone"] > 0)).sum())),
                                                 clear_losses=("vs_drone_clear", lambda c: int((c & (x.loc[c.index, "vs_drone"] < 0)).sum()))).reset_index()
        lines += [f"### {INP[inp]}, mean over the five split/site rows (mIoU)\n", md(s), ""]

    # binary ranking of the same designs
    br, dr = binary_rank(res, cfg)
    br.round(4).to_csv(res / "fusion_binary_rank.csv", index=False)
    s = br.groupby(["input", "design", "variant"]).agg(sites=("site", "size"), mean_vs_drone=("vs_drone", "mean"), worst=("vs_drone", "min")).reset_index()
    lines += ["## Binary, site held out (mangrove IoU, from missing.csv): the same designs, mean over three sites\n", md(s), ""]

    # 2. deliverable candidate, binary
    out = []
    b = load_r6(res, "binary", min_px)
    if not b.empty:
        drone = pd.Series({(f"loso_{s}", s, e): v for (s, e), v in dr.items()})
        cb = candidate(b, drone, "binary")
        out.append(cb)
        cb.round(4).to_csv(res / "candidate_binary.csv", index=False)
        lines += ["## Deliverable candidate, binary: FiLM + 30% input dropout, one year or the 3-year stack (mangrove IoU)\n",
                  md(cb.assign(present=[f"{pm(a, b)} ({fmt(c, d)})" for a, b, c, d in zip(cb.present, cb.present_sd, cb.present_vs_drone, cb.present_vs_drone_clear)],
                               missing=[f"{pm(a, b)} ({fmt(c, d)})" for a, b, c, d in zip(cb.missing, cb.missing_sd, cb.missing_vs_drone, cb.missing_vs_drone_clear)],
                               drone=[pm(a, b) for a, b in zip(cb.drone, cb.drone_sd)])
                     [["site", "model", "drone", "present", "missing", "years_scored", "worst_year", "worst", "worst_year_vs_drone",
                       "years_gain_clear", "years_below_drone_clear", "max_change_from_flight"]]), ""]
        st = cb[cb.model != "AlphaEarth"]
        if "stack_minus_single_present" in st:
            lines += ["### Stack minus single year, paired by seed\n",
                      md(st.assign(present=[f"{fmt(a, c)} ± {s:.3f}" for a, s, c in zip(st.stack_minus_single_present, st.stack_minus_single_present_sd, st.stack_minus_single_present_clear)],
                                   missing=[f"{fmt(a, c)} ± {s:.3f}" for a, s, c in zip(st.stack_minus_single_missing, st.stack_minus_single_missing_sd, st.stack_minus_single_missing_clear)])
                         [["site", "present", "missing"]]), ""]
        yr = b.dropna(subset=["year"]).groupby(["site", "model", "year"]).value.agg(["mean", "std"]).reset_index()
        w = yr.assign(v=[f"{a:.3f}" for a in yr["mean"]]).pivot_table(index=["site", "model"], columns="year", values="v", aggfunc="first").reset_index()
        w.columns = [str(int(c)) if isinstance(c, float) else str(c) for c in w.columns]
        lines += ["### Mangrove IoU at each centre year (the stack needs Y-1 and Y+1, so 2017 and 2025 are no data)\n", md(w.fillna("no data")), ""]

    # 3. the candidate on the 8 classes
    e = load_r6(res, "eight", min_px)
    if not e.empty:
        d8 = load8(res, min_px)
        d8 = d8[(d8.arm == "drone") & (d8.metric == "miou") & (d8.variant == "present")].set_index(["split", "site", "seed"]).value
        c8 = candidate(e, d8, "eight")
        out.append(c8)
        c8.round(4).to_csv(res / "candidate8.csv", index=False)
        lines += ["## The candidate on the 8 classes: FiLM + 30% input dropout (mIoU)\n",
                  md(c8.assign(present=[f"{pm(a, b)} ({fmt(c, d)})" for a, b, c, d in zip(c8.present, c8.present_sd, c8.present_vs_drone, c8.present_vs_drone_clear)],
                               missing=[f"{pm(a, b)} ({fmt(c, d)})" for a, b, c, d in zip(c8.missing, c8.missing_sd, c8.missing_vs_drone, c8.missing_vs_drone_clear)],
                               drone=[pm(a, b) for a, b in zip(c8.drone, c8.drone_sd)])
                     [["split", "site", "model", "drone", "present", "missing", "years_scored", "worst_year", "worst", "worst_year_vs_drone",
                       "years_gain_clear", "years_below_drone_clear"]]), ""]
        st = c8[c8.model != "AlphaEarth"]
        if "stack_minus_single_present" in st:
            lines += ["### Stack minus single year, paired by seed (mIoU)\n",
                      md(st.assign(present=[f"{fmt(a, c)} ± {s:.3f}" for a, s, c in zip(st.stack_minus_single_present, st.stack_minus_single_present_sd, st.stack_minus_single_present_clear)],
                                   missing=[f"{fmt(a, c)} ± {s:.3f}" for a, s, c in zip(st.stack_minus_single_missing, st.stack_minus_single_missing_sd, st.stack_minus_single_missing_clear)])
                         [["split", "site", "present", "missing"]]), ""]
    (res / "tables_r6.md").write_text("\n".join(lines), encoding="utf-8")
    print("->", (res / "tables_r6.md").resolve())


if __name__ == "__main__":
    main()
