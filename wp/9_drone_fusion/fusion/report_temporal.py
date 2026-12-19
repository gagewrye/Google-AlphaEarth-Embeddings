"""Round five tables: does a satellite input from another year still help? (results/temporal_*.csv, tables_temporal.md)

Reads results/runs_temporal/*.json (fusion.temporal) and results/temporal_change.csv. Writes only new files:

  temporal_offset8.csv      8-class: per split, site, model and test year, mIoU and per-class IoU (mean, sd over
                            seeds), the paired change against the same model fed the flight year, and the paired
                            difference against drone only
  temporal_offset_binary.csv   the same for the binary site-held-out models (mangrove IoU)
  temporal_quartile.csv     IoU change from the flight year on the quarter of tiles whose input changed most, and on the rest
  temporal_cost.csv         multi-year inputs: parameters, multiply-adds, satellite data per hectare
  tables_temporal.md

"Clear" follows the package rule: all seeds agree in sign and the mean difference is larger than
the seed sd of both sides. Models: `<input>` trained on the flight year; `<input> trained +2` /
`trained 2025` on that year's input; `<input> year-aug` on a random year per crop; `ae mean` /
`ae 3-year stack` the multi-year AlphaEarth inputs.

    python -m fusion.report_temporal
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import load_config
from .report import md
from .train8 import CLASSES, iou_from

INP = {"drone_ae": "AlphaEarth", "drone_s2": "Sentinel-2", "drone_aem": "AlphaEarth mean 2017-2025",
       "drone_ae3": "AlphaEarth 3-year stack", "drone": "drone only"}


def model_name(r):
    m = INP[r["arm"]]
    t = r["train_tags"]
    if len(t) > 1:
        return m + ", year-aug"
    if t[0] == "flight":
        return m
    return m + (f", trained {int(t[0]):+d}" if not t[0].startswith("y") else f", trained {t[0][1:]}")


def metrics8(cm, scored, min_px):
    iou = iou_from(cm, 1)
    out = {f"iou_{c}": iou[k] for k, c in enumerate(CLASSES) if scored[k]}
    out["miou"] = float(np.mean([iou[k] for k in range(len(CLASSES)) if scored[k]]))
    return out


def load(res, task, min_px):
    rows, groups = [], []
    for f in sorted((res / "runs_temporal").glob(f"{task}_*.json")):
        r = json.loads(f.read_text())
        mod = model_name(r)
        for site, counts in r["counts"].items():
            counts = np.array(counts, float)
            fy = r["flight_year"][site]
            if task == "eight":
                cms = counts.reshape(len(counts), len(CLASSES), len(CLASSES))
                scored = cms[0].sum(1) >= min_px
            for v, name in enumerate(r["variants"]):
                year = int(name[1:]) if name.startswith("y") else (fy if name in ("base", "flight") else None)
                if task == "eight":
                    met = metrics8(cms[v], scored, min_px)
                else:
                    tp, fp, fn, tn = counts[v]
                    met = {"mangrove_iou": tp / max(tp + fp + fn, 1)}
                kind = "shuffle" if name == "shuffle" else ("year" if year is not None else name)
                for m, val in met.items():
                    rows.append(dict(split=r["split"], site=site, model=mod, arm=r["arm"], seed=r["seed"], kind=kind,
                                     year=year, offset=None if year is None else year - fy, metric=m, value=val))
            for vn, g in r.get("groups", {}).get(site, {}).items():
                fv = r["variants"].index(f"y{fy}") if f"y{fy}" in r["variants"] else None
                v = r["variants"].index(vn)
                if fv is None:
                    continue
                for part in ("top", "rest"):
                    c = np.array(g[part], float)
                    if task == "eight":
                        cms = c.reshape(len(c), len(CLASSES), len(CLASSES))
                        sc = scored & (cms[fv].sum(1) >= min_px)
                        if not sc.any():
                            continue
                        a, b = metrics8(cms[fv], sc, min_px)["miou"], metrics8(cms[v], sc, min_px)["miou"]
                        wat = {}
                        for k, cl in enumerate(CLASSES):
                            if sc[k]:
                                wat[cl] = iou_from(cms[fv], 1)[k] - iou_from(cms[v], 1)[k]
                    else:
                        iou = lambda q: q[0] / max(q[0] + q[1] + q[2], 1)
                        a, b, wat = iou(c[fv]), iou(c[v]), {}
                    groups.append(dict(split=r["split"], site=site, model=mod, seed=r["seed"], year=int(vn[1:]), offset=int(vn[1:]) - fy,
                                       part=part, tiles=g[f"n_{part}"], change=g[f"mean_change_{part}"], loss=a - b,
                                       **{f"loss_{k}": x for k, x in wat.items()}))
    return pd.DataFrame(rows), pd.DataFrame(groups)


def clear(d, sd_a, sd_b):
    same = (np.sign(d.min()) == np.sign(d.max())) & (d.min() != 0)
    return bool(same and abs(d.mean()) > max(sd_a, sd_b) and len(d) >= 3)


def offsets(df):
    """Per split, site, model, year, metric: mean, sd; paired change against the flight year; against drone only."""
    yr = df[df.kind.isin(["year", "base"])]
    drone = df[df.arm == "drone"].set_index(["split", "site", "seed", "metric"]).value
    out = []
    for (sp, st, mod, met), g in yr[yr.arm != "drone"].groupby(["split", "site", "model", "metric"]):
        fy_off = g[g.offset == 0].set_index("seed").value
        for (year, off), h in g.groupby(["year", "offset"]):
            v = h.set_index("seed").value
            row = dict(split=sp, site=st, model=mod, metric=met, year=int(year), offset=int(off), n=len(v), mean=v.mean(), sd=v.std())
            if len(fy_off):
                d = (v - fy_off).dropna()
                row.update(vs_flight=d.mean(), vs_flight_sd=d.std(), vs_flight_clear=clear(d, v.std(), fy_off.std()) if off else False)
            try:
                b = drone.loc[(sp, st)].xs(met, level="metric")
                d = (v - b).dropna()
                row.update(drone=b.mean(), drone_sd=b.std(), vs_drone=d.mean(), vs_drone_sd=d.std(), vs_drone_clear=clear(d, v.std(), b.std()))
            except KeyError:
                pass
            out.append(row)
    return pd.DataFrame(out)


def shuffles(df):
    s = df[df.kind == "shuffle"].set_index(["split", "site", "model", "metric", "seed"]).value
    return s.groupby(level=[0, 1, 2, 3]).agg(["mean", "std"]).reset_index()


def cost(cfg, res):
    import torch
    from .bench import count_macs
    from .model import FusionUNet
    data = Path(cfg["data_dir"])
    names = [c["name"] for c in json.loads((data / "chunks8.json").read_text())]
    ha = sum(np.load(data / "ee" / f"{n}_ae2022.npz")["x"].shape[1] * np.load(data / "ee" / f"{n}_ae2022.npz")["x"].shape[2]
             for n in names) / 100                                       # 10 m pixels -> hectares fetched
    per_year = sum((data / "ee" / f"{n}_ae2022.npz").stat().st_size for n in names) / ha / 1e3
    rows = []
    for label, ch, layers in (("AlphaEarth, one year", 64, 1), ("AlphaEarth mean 2017-2025", 64, 9), ("AlphaEarth 3-year stack", 192, 3),
                              ("Sentinel-2, one window", 13, None)):
        m = FusionUNet(ch, "bottleneck", False, 8)
        rows.append(dict(input=label, channels=ch, parameters=sum(p.numel() for p in m.parameters()),
                         gmacs_per_512_tile=count_macs(m, torch.zeros(1, 3, 512, 512), torch.zeros(1, ch, 16, 16)) / 1e9,
                         annual_layers_fetched=layers, kb_per_ha_fetched=per_year * layers if layers else None))
    return pd.DataFrame(rows)


def summary(off, metric, fy):
    """One row per split, site and model: the score at the flight year, at the year it was trained on, its worst and
    mean over every scored year, and how many years keep a gain over drone only that is clear of seed noise."""
    rows = []
    for (sp, st, mod), g in off[off.metric == metric].groupby(["split", "site", "model"]):
        if ", trained " in mod:
            t = mod.split(", trained ")[1]
            mt = int(t) - fy[st] if len(t) == 4 else int(t)
        else:
            mt = 0
        at = lambda o: g[g.offset == o]
        f, m = at(0), at(mt)
        w = g.loc[g["mean"].idxmin()]
        rows.append(dict(split=sp, site=st, model=mod, drone=g.drone.iloc[0], drone_sd=g.drone_sd.iloc[0],
                         at_flight=f["mean"].iloc[0] if len(f) else np.nan, at_flight_sd=f["sd"].iloc[0] if len(f) else np.nan,
                         train_offset=mt, at_train_year=m["mean"].iloc[0] if len(m) else np.nan, at_train_year_sd=m["sd"].iloc[0] if len(m) else np.nan,
                         years=len(g), mean_all_years=g["mean"].mean(), worst=w["mean"], worst_offset=int(w.offset),
                         gain_at_train_year=m.vs_drone.iloc[0] if len(m) else np.nan, gain_worst=g.vs_drone.min(), gain_mean=g.vs_drone.mean(),
                         years_gain_clear=int((g.vs_drone_clear & (g.vs_drone > 0)).sum()), years_below_drone_clear=int((g.vs_drone_clear & (g.vs_drone < 0)).sum())))
    return pd.DataFrame(rows)


def wide(off, metric, models, digits=3):
    """split, site, model rows; one column per offset: mean (change against the flight year, * clear)."""
    d = off[(off.metric == metric) & off.model.isin(models)].copy()
    d["cell"] = [f"{m:.{digits}f}" + ("" if o == 0 or pd.isna(c) else f" ({c:+.3f}{'*' if k else ''})")
                 for m, o, c, k in zip(d["mean"], d.offset, d.vs_flight, d.vs_flight_clear)]
    w = d.pivot_table(index=["split", "site", "model"], columns="offset", values="cell", aggfunc="first").reset_index()
    w.columns = [c if isinstance(c, str) else f"{c:+d}" for c in w.columns]
    return w.fillna("no data")


def main():
    cfg = load_config()
    res = Path(cfg["results_dir"])
    min_px = cfg.get("min_class_px", 100000)
    lines = ["# WP9 round five: satellite input from another year (generated by `python -m fusion.report_temporal`)\n",
             "Offsets are test year minus flight year (Jamaica 2022, La Paz and Puerto San Carlos 2018). Cells: mean over "
             "seeds 0-2; in brackets the paired change against the same model fed its flight-year input; * = clear of seed "
             "noise (all seeds agree in sign, |mean| > seed sd of both). 'no data' = a year the collection or the "
             "composite does not have for every test chunk.\n"]
    for task, fname in (("eight", "temporal_offset8.csv"), ("binary", "temporal_offset_binary.csv")):
        df, grp = load(res, task, min_px)
        if not len(df):
            continue
        off = offsets(df)
        off.round(4).to_csv(res / fname, index=False)
        fy = {k: v["year"] for k, v in cfg["sites"].items()}
        sm = summary(off, "miou" if task == "eight" else "mangrove_iou", fy)
        sm.round(4).to_csv(res / fname.replace("offset", "summary"), index=False)
        lines += [f"## {'8 classes, mIoU' if task == 'eight' else 'Binary, mangrove IoU'}: every model at its flight year, its training year, "
                  "its worst year and over all years; years with a clear gain over drone only\n",
                  md(sm.assign(at_flight=[f"{a:.3f} ± {b:.3f}" for a, b in zip(sm.at_flight, sm.at_flight_sd)],
                               at_train_year=[f"{a:.3f} ± {b:.3f}" for a, b in zip(sm.at_train_year, sm.at_train_year_sd)])
                     [["split", "site", "model", "drone", "at_flight", "train_offset", "at_train_year", "worst", "worst_offset", "mean_all_years",
                       "gain_worst", "gain_mean", "years", "years_gain_clear", "years_below_drone_clear"]]), ""]
        sh = shuffles(df)
        metric = "miou" if task == "eight" else "mangrove_iou"
        flight_models = ["AlphaEarth", "Sentinel-2"]
        lines += [f"## {'8 classes: mIoU' if task == 'eight' else 'Binary, site held out: mangrove IoU'} against test year, "
                  "models trained on the flight year\n", md(wide(off, metric, flight_models)), ""]
        dr = off[(off.metric == metric) & (off.offset == 0) & off.model.isin(flight_models)][["split", "site", "model", "drone", "drone_sd", "mean", "vs_drone", "vs_drone_sd", "vs_drone_clear"]]
        lines += ["### Drone only and the flight-year gain on the same splits\n", md(dr), ""]
        if task == "eight":
            pcs = off[off.metric.str.startswith("iou_") & off.model.isin(flight_models) & (off.offset != 0)]
            agg = pcs.groupby(["split", "site", "model", "metric"]).agg(
                years=("offset", "size"), worst=("vs_flight", "min"), best=("vs_flight", "max"), mean_change=("vs_flight", "mean"),
                clear_drops=("vs_flight_clear", lambda s: int((s & (pcs.loc[s.index, "vs_flight"] < 0)).sum())),
                clear_rises=("vs_flight_clear", lambda s: int((s & (pcs.loc[s.index, "vs_flight"] > 0)).sum()))).reset_index()
            agg.round(4).to_csv(res / "temporal_class_summary.csv", index=False)
            lines += ["## Per class: change in IoU against the flight year over all other years (flight-year-trained models)\n",
                      "worst / best / mean change over the off years; clear_drops / clear_rises = years whose change is clear of seed noise.\n",
                      md(agg.assign(cls=agg.metric.str[4:])[["split", "site", "model", "cls", "years", "worst", "best", "mean_change", "clear_drops", "clear_rises"]]), ""]
            for cl in CLASSES:
                m = f"iou_{cl}"
                if (off.metric == m).any():
                    lines += [f"### {cl}: IoU against test year\n", md(wide(off, m, flight_models)), ""]
            trained = [x for x in off.model.unique() if x not in flight_models]
            if trained:
                lines += ["## Trained on another year, several years, or a random year: mIoU against test year\n",
                          md(wide(off, "miou", flight_models + sorted(trained))), ""]
                g = off[(off.metric == "miou")][["split", "site", "model", "year", "offset", "mean", "sd", "vs_drone", "vs_drone_sd", "vs_drone_clear"]]
                lines += ["### Gain over drone only at each test year (mIoU)\n",
                          md(g.assign(cell=[f"{v:+.3f}{'*' if c else ''}" for v, c in zip(g.vs_drone, g.vs_drone_clear)])
                             .pivot_table(index=["split", "site", "model"], columns="offset", values="cell", aggfunc="first").reset_index()
                             .rename(columns=lambda c: c if isinstance(c, str) else f"{c:+d}").fillna("no data")), ""]
        if len(sh):
            lines += ["### Shuffled input (another tile's), at the training year\n",
                      md(sh[sh.metric == metric].rename(columns={"mean": "value", "std": "sd"})), ""]
        if len(grp):
            q = grp.groupby(["split", "site", "model", "year", "offset", "part"]).agg(
                seeds=("loss", "size"), tiles=("tiles", "first"), change=("change", "first"), loss=("loss", "mean"), loss_sd=("loss", "std"),
                **({f"loss_{c}": (f"loss_{c}", "mean") for c in CLASSES if f"loss_{c}" in grp} if task == "eight" else {})).reset_index()
            q.round(4).to_csv(res / f"temporal_quartile{'8' if task == 'eight' else '_binary'}.csv", index=False)
            pooled = q.groupby(["split", "site", "model", "part"]).agg(years=("year", "size"), change=("change", "mean"), loss=("loss", "mean"),
                                                                       worst=("loss", "max")).reset_index()
            lines += [f"### {metric} lost against the flight year, on the most-changed quarter of tiles and on the rest "
                      "(mean over off years; per year in the CSV)\n", md(pooled), ""]
    ch = res / "temporal_change.csv"
    if ch.exists():
        c = pd.read_csv(ch)
        for lab in c["labels"].unique():
            d = c[(c["labels"] == lab)]
            w = d.assign(cell=d.cos_mean.map(lambda x: f"{x:.3f}")).pivot_table(index=["input", "site", "cls"], columns="offset", values="cell",
                                                                                 aggfunc="first").reset_index()
            w.columns = [x if isinstance(x, str) else f"{x:+d}" for x in w.columns]
            lines += [f"## Input change from the flight year: mean cosine distance per {'hand class' if lab == 'eight' else 'mask class'} "
                      f"({'13 hand-labelled chunks' if lab == 'eight' else 'all 73 binary chunks, scored tiles'})\n", md(w.fillna("")), ""]
            w = d.assign(cell=d.z_mean.map(lambda x: f"{x:.2f}")).pivot_table(index=["input", "site", "cls"], columns="offset", values="cell",
                                                                              aggfunc="first").reset_index()
            w.columns = [x if isinstance(x, str) else f"{x:+d}" for x in w.columns]
            lines += ["### The same as standardised distance (RMS over channels of the change in sd units; comparable across inputs)\n",
                      md(w.fillna(""), 2), ""]
    co = cost(cfg, res)
    co.round(4).to_csv(res / "temporal_cost.csv", index=False)
    lines += ["## Cost of the multi-year inputs (8-class U-Net, per 512 px tile)\n", md(co, 2), ""]
    (res / "tables_temporal.md").write_text("\n".join(lines), encoding="utf-8")
    print("->", res / "tables_temporal.md")


if __name__ == "__main__":
    main()
