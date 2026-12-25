"""Round nine: does external labelled data (FloodNet subset, OpenEarthMap) improve the 8-class ResNet18 model?

    python -m fusion.report_external [--tag ext_r9]

Arms are read from the run files of train8 (E0: results/runs8_r8; external arms: results/ext_r9/runs) and the scores
of fusion.eval_external (results/ext_r9/eval). Models: drone only, and drone + AlphaEarth (bottleneck, aux dropout 0.3).
Per seed, for each evaluation:
  test01    the within8_r8 held-out chunks at 0.1 m (hand labels), per site; fused models with the embedding present
            (`base`) and missing (`mean`). A class is scored at a site with at least min_class_px test pixels.
  proxy03   the same chunks downsampled to 0.3 m: a PROXY for the partner mosaics (min_class_px / 9 pixels).
  oem_val   OpenEarthMap val (native 0.25-0.5 m), the 6 classes it has.   fn_val  FloodNet val at 0.1 m, its 6 classes.
mIoU is over the scored classes. A class is flagged dead in a run when its IoU is under 0.02 wherever it is scored on
the hand-labelled test (test01, both sites).
Writes results/<tag>_per_seed.csv, results/<tag>_summary.csv and results/<tag>_exposure.csv (aggregate metrics only).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import load_config
from .train8 import CLASSES, iou_from

OEM_CLASSES = [1, 2, 3, 4, 5, 6]
FN_CLASSES = [1, 2, 3, 5, 6, 7]
SHORT = {"mangrove": "mang", "other tree": "tree", "low vegetation": "lowveg", "water": "water", "bare soil / mud": "bare",
         "building": "bldg", "road / impervious": "road", "car": "car"}


def arm_of(r):
    model = "drone" if not r["inputs"] else f"drone_ae_{r['fusion']}" + (f"_drop{r['aux_dropout']:g}" if r.get("aux_dropout") else "")
    ext = r.get("ext") or {}
    data = "+".join(f"{k}{v:g}" for k, v in ext.items()) if ext else "none"
    return model, data


def scores(cm, min_px, classes=None):
    cm = np.asarray(cm)
    iou = iou_from(cm)
    ok = cm.sum(1) >= min_px
    if classes is not None:
        ok &= np.isin(np.arange(len(CLASSES)), classes)
    out = {SHORT[CLASSES[k]]: iou[k] for k in np.flatnonzero(ok)}
    out["mIoU"] = float(np.mean([iou[k] for k in np.flatnonzero(ok)]))
    return out


def rates(cm):
    """Share of true class a predicted as b (row-normalised), and building recall / precision."""
    cm = np.asarray(cm, float)
    row = cm.sum(1)
    r = lambda a, b: cm[a, b] / max(row[a], 1)
    return {"lowveg>bare": r(2, 4), "lowveg>water": r(2, 3), "lowveg>tree": r(2, 1), "tree>lowveg": r(1, 2),
            "bare>lowveg": r(4, 2), "bldg_recall": r(5, 5), "bldg_precision": cm[5, 5] / max(cm[:, 5].sum(), 1),
            "mang>tree": r(0, 1), "tree>mang": r(1, 0)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", default="ext_r9")
    ap.add_argument("--base-runs", default="runs8_r8")
    a = ap.parse_args()
    cfg = load_config()
    res = Path(cfg["results_dir"])
    mp = cfg["min_class_px"]
    files = [p for p in sorted((res / a.base_runs).glob("resnet18_8class_*_within8_r8_s?.json"))
             if "_drone_within8" in p.name or "drop0.3_within8" in p.name]
    files += sorted((res / a.tag / "runs").glob("resnet18_8class_*.json"))
    rows, expo = [], []
    for p in files:
        r = json.loads(p.read_text())
        model, data = arm_of(r)
        ev_p = res / a.tag / "eval" / f"{r['name']}.json"
        ev = json.loads(ev_p.read_text()) if ev_p.exists() else {}
        base = dict(model=model, data=data, seed=r["seed"], run=r["name"])
        pooled = {}
        for site, cms in r["confusion"].items():
            for var in ("base", "mean"):
                if var not in r["variants"] or (var == "mean" and not r["inputs"]):
                    continue
                s = scores(cms[r["variants"].index(var)], mp)
                pooled[("test01", var)] = pooled.get(("test01", var), 0) + np.array(cms[r["variants"].index(var)])
                rows += [dict(base, eval="test01", site=site, embedding=var if r["inputs"] else "none", metric=k, value=v) for k, v in s.items()]
        for site, d in ev.get("proxy03", {}).items():
            for var, cm in d.items():
                s = scores(cm, mp / 9)
                pooled[("proxy03", var)] = pooled.get(("proxy03", var), 0) + np.array(cm)
                rows += [dict(base, eval="proxy03", site=site, embedding=var if r["inputs"] else "none", metric=k, value=v) for k, v in s.items()]
        for k, cls in (("oem_val", OEM_CLASSES), ("fn_val", FN_CLASSES)):
            if k in ev:
                s = scores(ev[k], 1, cls)
                rows += [dict(base, eval=k, site="all", embedding="missing" if r["inputs"] else "none", metric=m, value=v) for m, v in s.items()]
        for (ev_name, var), cm in pooled.items():       # confusion rates behind the known partner-map faults, sites pooled
            rows += [dict(base, eval=ev_name, site="pooled", embedding=var if r["inputs"] else "none", metric=k, value=v)
                     for k, v in rates(cm).items()]
        if "seen_class_px" in r:
            seen, cw = np.array(r["seen_class_px"], float), np.array(r["crops_with_class"], float)
            for i, src in enumerate(r["ext_sources"]):
                expo.append(dict(base, source=src, crops=cw[i, -1], labelled_px=seen[i, :-1].sum(),
                                 **{f"px_{SHORT[c]}": seen[i, j] for j, c in enumerate(CLASSES)},
                                 **{f"crops_{SHORT[c]}": cw[i, j] for j, c in enumerate(CLASSES)}))
    df = pd.DataFrame(rows)
    # dead classes: IoU < 0.02 at every site where the class is scored on the 0.1 m test (embedding present / none)
    t = df[(df["eval"] == "test01") & (df.site != "pooled") & (df.embedding.isin(["base", "none"])) & (df.metric != "mIoU")]
    dead = t.groupby(["run", "metric"]).value.max().reset_index()
    dead = dead[dead.value < 0.02].groupby("run").metric.apply(lambda s: ",".join(sorted(s)))
    df["dead"] = df.run.map(dead).astype(object).fillna("")
    df.to_csv(res / f"{a.tag}_per_seed.csv", index=False)
    g = df.groupby(["model", "data", "eval", "site", "embedding", "metric"], sort=False).value
    summ = pd.DataFrame({"mean": g.mean(), "min": g.min(), "max": g.max(), "seeds": g.size(),
                         "per_seed": g.apply(lambda v: " ".join(f"{x:.3f}" for x in v))}).reset_index()
    runs = df.drop_duplicates("run")
    nd = runs.groupby(["model", "data"]).apply(lambda g: "; ".join(f"s{sd}:{d}" for sd, d in zip(g.seed, g.dead) if d))
    summ["dead_runs"] = summ.set_index(["model", "data"]).index.map(nd)
    summ.round(4).to_csv(res / f"{a.tag}_summary.csv", index=False)
    if expo:
        e = pd.DataFrame(expo)
        e.to_csv(res / f"{a.tag}_exposure.csv", index=False)
        # per arm: share of labelled training pixels per class and share of crops holding a class (all sources pooled).
        # E0 (no external data) is not logged by train8; its composition is the drone source of the external runs
        # (the drone tiles are drawn with the same site-balanced weights in every arm), reported as data "none (drone source)".
        cols = ["crops", "labelled_px"] + [f"px_{SHORT[c]}" for c in CLASSES] + [f"crops_{SHORT[c]}" for c in CLASSES]
        tot = e.groupby(["model", "data"])[cols].sum()
        d0 = e[e.source == "drone"].groupby("model")[cols].sum()
        d0.index = pd.MultiIndex.from_tuples([(m, "none (drone source)") for m in d0.index], names=["model", "data"])
        tot = pd.concat([d0, tot])
        es = pd.DataFrame({**{f"pct_px_{SHORT[c]}": 100 * tot[f"px_{SHORT[c]}"] / tot.labelled_px for c in CLASSES},
                           **{f"pct_crops_{SHORT[c]}": 100 * tot[f"crops_{SHORT[c]}"] / tot.crops for c in CLASSES}}).round(2)
        es.to_csv(res / f"{a.tag}_exposure_summary.csv")
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 40)
    m = summ[(summ.metric == "mIoU") & summ.embedding.isin(["base", "none", "missing"])]
    print(m.pivot_table(index=["model", "data"], columns=["eval", "site"], values="mean", sort=False).round(3).to_string())
    print(df.drop_duplicates("run")[["run", "dead"]].query("dead != ''").to_string())


if __name__ == "__main__":
    main()
