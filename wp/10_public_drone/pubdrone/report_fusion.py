"""Round 3 tables (new files only): WP9's fusion-point and input-dropout comparison on FLAIR-HUB.

RGB aerial image + AlphaEarth (flight year), 11 coarse classes, core evaluation. Each model is scored with
the embedding present (`base`) and missing (`mean`: set to its training mean). Differences are taken
against the image-only runs of the same setting, paired by seed. mIoU and per-class IoU come from the
confusion matrix pooled over every test tile (as in analyse_lc).

"Clear" is WP9's rule (wp/9_drone_fusion/fusion/report_r6.py `clear`): at least 3 paired differences,
all of one sign and non-zero, and |mean difference| larger than both arms' seed sd. (analyse_lc's
rule for the earlier WP10 tables is 2 standard errors; this round uses WP9's so the two can be compared.)

Settings: `official` (all 14,282 training tiles) and `official_d56r0` (sweep draw 0: 56 training domains,
400 training tiles; image-only and bottleneck runs from the addendum sweep).

    python -m pubdrone.report_fusion [--tag r3]

Writes (refuses to overwrite) results/lc_fusion_<tag>.csv (every setting, design, dropout, variant and
metric against image only), lc_fusion_vs_nodrop_<tag>.csv (dropout model minus the same design without
dropout, paired by seed), lc_fusion_summary_<tag>.csv (mIoU only, one row per setting / design / dropout)
and lc_fusion_<tag>.md (the tables quoted in the README). With --gpu it writes only
lc_fusion_gpu_<tag>.csv: GPU time (run wall time) of the round-3 runs, i.e. those that are new in this
comparison (early, FiLM or late fusion, any dropout, or seeds 3-4); the addendum's image-only and bottleneck
runs (seeds 0-2) are reused.
With --seeds it writes only lc_fusion_seeds_<tag>.csv: every run's value per variant and metric (one row
per setting / design / dropout / variant / metric / seed), the numbers the means are taken over.
With --water it writes only lc_fusion_water_<tag>.csv: for every fused run and variant, mIoU, water IoU,
the share of water pixels predicted as water, the number of pixels predicted as water anywhere, and the
class most water pixels go to (from the saved confusion matrices; nothing is re-run).
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from .analyse_lc import load_runs, pooled
from .common import load_config, new_csv
from .train_lc import iou_from

DESIGNS = ("early", "bottleneck", "film", "late")
VARIANTS = (("base", "present"), ("mean", "missing"))


def setting_of(r):
    """Setting name of a run in this comparison, or None if it is not one."""
    if r.get("rgbi") or r.get("shuffle_train") or r["arm"] not in ("drone", "drone_ae") or r["split"] != "official":
        return None
    if not r.get("n_domains"):
        return "official"
    if r["n_domains"] == 56 and r.get("draw") == 0 and r["n_train_tiles"] == 400:
        return "official_d56r0"
    return None


def design_of(r):
    return r["fusion"] if r["inputs"] else "image only"


def rows_of(r):
    """[(setting, design, dropout, variant, metric, seed, value)] for one run."""
    st = setting_of(r)
    if st is None:
        return []
    out = []
    for vn, lab in VARIANTS:
        if vn not in r["variants"] or (lab == "missing" and not r["inputs"]):
            continue
        iou = iou_from(pooled(r, vn))
        vals = {"miou": float(np.nanmean(iou))}
        vals.update({f"iou_{c}": float(x) for c, x in zip(r["classes"], iou) if not np.isnan(x)})
        for m, v in vals.items():
            out.append((st, design_of(r), float(r.get("aux_dropout") or 0.0), lab, m, r["seed"], v))
    return out


def clear(d, sd_a, sd_b):
    """WP9 report_r6 rule: >= 3 pairs, one sign, none zero, |mean| > max of the two seed sds."""
    d = np.asarray([x for x in d if not np.isnan(x)], float)
    return bool(len(d) >= 3 and np.all(np.sign(d) == np.sign(d[0])) and d[0] != 0 and abs(d.mean()) > max(sd_a, sd_b))


def sd(x):
    return float(np.std(x, ddof=1)) if len(x) > 1 else float("nan")


def versus(rows):
    """One record per (setting, design, dropout, variant, metric) of the fused models: mean and sd over seeds,
    image-only mean and sd (input present), and the difference paired by seed with its clear flag."""
    vals = defaultdict(dict)
    for st, des, p, var, m, seed, v in rows:
        vals[(st, des, p, var, m)][seed] = v
    out = []
    for (st, des, p, var, m), byseed in sorted(vals.items(), key=lambda kv: str(kv[0])):
        if des == "image only":
            continue
        base = vals.get((st, "image only", 0.0, "present", m), {})
        seeds = sorted(set(byseed) & set(base))
        x = [byseed[s] for s in sorted(byseed)]
        b = [base[s] for s in sorted(base)]
        d = [byseed[s] - base[s] for s in seeds]
        rec = dict(setting=st, design=des, dropout=p, variant=var, metric=m, seeds=len(x), mean=float(np.mean(x)), sd=sd(x),
                   image_only=float(np.mean(b)) if b else float("nan"), image_only_sd=sd(b), pairs=len(d),
                   vs_image=float(np.mean(d)) if d else float("nan"), vs_image_sd=sd(d),
                   vs_image_clear=clear(d, sd(x), sd(b)) if d else False)
        out.append(rec)
    return out


def against_nodrop(rows):
    """Each dropout model minus the same design without dropout (same setting, variant, metric), paired by seed."""
    vals = defaultdict(dict)
    for st, des, p, var, m, seed, v in rows:
        vals[(st, des, p, var, m)][seed] = v
    out = []
    for (st, des, p, var, m), byseed in sorted(vals.items(), key=lambda kv: str(kv[0])):
        if p == 0 or des == "image only" or (st, des, 0.0, var, m) not in vals:
            continue
        ref = vals[(st, des, 0.0, var, m)]
        seeds = sorted(set(byseed) & set(ref))
        d = [byseed[s] - ref[s] for s in seeds]
        x, r0 = list(byseed.values()), list(ref.values())
        out.append(dict(setting=st, design=des, dropout=p, variant=var, metric=m, pairs=len(d),
                        minus_nodrop=float(np.mean(d)) if d else float("nan"), minus_nodrop_sd=sd(d),
                        minus_nodrop_clear=clear(d, sd(x), sd(r0)) if d else False))
    return out


def summary(t):
    """mIoU only: one row per setting / design / dropout with the present and missing columns side by side."""
    out = {}
    for r in t:
        if r["metric"] != "miou":
            continue
        k = (r["setting"], r["design"], r["dropout"])
        rec = out.setdefault(k, dict(setting=k[0], design=k[1], dropout=k[2], seeds=r["seeds"], image_only=r["image_only"],
                                     image_only_sd=r["image_only_sd"]))
        v = r["variant"]
        rec.update({f"{v}": r["mean"], f"{v}_sd": r["sd"], f"{v}_vs_image": r["vs_image"],
                    f"{v}_vs_image_sd": r["vs_image_sd"], f"{v}_clear": r["vs_image_clear"]})
    order = {d: i for i, d in enumerate(DESIGNS)}
    return sorted(out.values(), key=lambda r: (r["setting"], r["dropout"] > 0, order.get(r["design"], 9), r["dropout"]))


def is_new(r):
    """A round-3 run: in this comparison and not one of the addendum's image-only / bottleneck-without-dropout runs
    (seeds 0-2); seeds 3-4 of those were trained in round 3."""
    reused = not r["inputs"] or (r["fusion"] == "bottleneck" and not r.get("aux_dropout"))
    return setting_of(r) is not None and (not reused or r["seed"] >= 3)


def gpu_table(runs):
    by = defaultdict(list)
    for r in runs:
        if is_new(r):
            by[(setting_of(r), r["fusion"], float(r.get("aux_dropout") or 0.0))].append(r["wall_s"])
    out = [dict(setting=k[0], design=k[1], dropout=k[2], runs=len(v), gpu_hours=sum(v) / 3600, minutes_per_run=np.mean(v) / 60)
           for k, v in sorted(by.items())]
    allw = [w for v in by.values() for w in v]
    out.append(dict(setting="all", design="", dropout="", runs=len(allw), gpu_hours=sum(allw) / 3600,
                    minutes_per_run=np.mean(allw) / 60 if allw else float("nan")))
    return out


def water_table(runs, cls="water"):
    out = []
    for r in runs:
        st = setting_of(r)
        if st is None or not r["inputs"]:
            continue
        w = r["classes"].index(cls)
        for vn, lab in VARIANTS:
            cm = pooled(r, vn)
            row = cm[w] / max(cm[w].sum(), 1)
            out.append(dict(setting=st, design=r["fusion"], dropout=float(r.get("aux_dropout") or 0.0), seed=r["seed"], variant=lab,
                            miou=float(np.nanmean(iou_from(cm))), iou_water=float(iou_from(cm)[w]), water_recall=float(row[w]),
                            px_predicted_water=int(cm[:, w].sum()), water_mostly_predicted_as=r["classes"][int(np.argmax(row))],
                            water_share_to_that_class=float(row.max())))
    return sorted(out, key=lambda x: (x["setting"], x["design"], x["dropout"], x["variant"], x["seed"]))


def fmt(v, c=False):
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:+.3f}{'*' if c else ''}"


def write_csv(path, recs):
    if not recs:
        print(f"{path}: nothing to write")
        return
    keys = list(dict.fromkeys(k for r in recs for k in r))
    with open(new_csv(path), "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        for r in recs:
            w.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})
    print(f"{path}: {len(recs)} rows")


def md_table(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def markdown(t, s, nd):
    lines = ["# WP10 round 3: fusion points and input dropout on FLAIR-HUB (generated by `python -m pubdrone.report_fusion`)", "",
             "RGB aerial + AlphaEarth (flight year), 11 coarse classes. Mean over the seeds given per row (0-2 or 0-4); differences paired by seed against "
             "image only; `*` = clear (WP9 rule: all pairs one sign, |mean| > both seed sds). `missing` = embedding set to its "
             "training mean at test.", ""]
    for st in sorted({r["setting"] for r in s}):
        g = [r for r in s if r["setting"] == st]
        lines += [f"## mIoU, setting `{st}` (image only {g[0]['image_only']:.3f} ± {g[0]['image_only_sd']:.3f}; "
                  f"differences paired over the seeds both arms have)", ""]
        lines.append(md_table(["design", "dropout", "seeds", "present", "vs image only", "missing", "vs image only"],
                              [[r["design"], f"{r['dropout']:g}", r["seeds"], f"{r.get('present', float('nan')):.3f}",
                                fmt(r.get("present_vs_image"), r.get("present_clear")),
                                f"{r.get('missing', float('nan')):.3f}", fmt(r.get("missing_vs_image"), r.get("missing_clear"))] for r in g]))
        lines.append("")
    x = [r for r in nd if r["metric"] == "miou"]
    if x:
        lines += ["## Dropout model minus the same design without dropout (mIoU, paired by seed)", "",
                  md_table(["setting", "design", "dropout", "variant", "difference"],
                           [[r["setting"], r["design"], f"{r['dropout']:g}", r["variant"], fmt(r["minus_nodrop"], r["minus_nodrop_clear"])]
                            for r in x]), ""]
    for st in sorted({r["setting"] for r in t}):
        cols = [(r["design"], r["dropout"]) for r in s if r["setting"] == st]
        for var in ("present", "missing"):
            cl = [r for r in t if r["setting"] == st and r["variant"] == var and r["metric"] != "miou"]
            classes = list(dict.fromkeys(r["metric"][4:] for r in cl))
            by = {(r["metric"][4:], r["design"], r["dropout"]): r for r in cl}
            rows = []
            for c in classes:
                first = next(r for r in cl if r["metric"][4:] == c)
                rows.append([c, f"{first['image_only']:.3f}"] + [fmt(by[(c, d, p)]["vs_image"], by[(c, d, p)]["vs_image_clear"])
                                                                 if (c, d, p) in by else "" for d, p in cols])
            lines += [f"## Per-class IoU difference against image only, `{st}`, embedding {var}", "",
                      md_table(["class", "image only"] + [f"{d} {p:g}" for d, p in cols], rows), ""]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config")
    ap.add_argument("--tag", default="r3")
    ap.add_argument("--gpu", action="store_true", help="write only the GPU-time table")
    ap.add_argument("--seeds", action="store_true", help="write only the per-run (per-seed) values")
    ap.add_argument("--water", action="store_true", help="write only the per-run water table")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    res = Path(cfg["results_dir"])
    runs = load_runs(res / "runs_lc")
    if a.gpu:
        write_csv(res / f"lc_fusion_gpu_{a.tag}.csv", gpu_table(runs))
        return
    if a.water:
        write_csv(res / f"lc_fusion_water_{a.tag}.csv", water_table(runs))
        return
    rows = [x for r in runs for x in rows_of(r)]
    if a.seeds:
        keys = ("setting", "design", "dropout", "variant", "metric", "seed", "value")
        write_csv(res / f"lc_fusion_seeds_{a.tag}.csv", [dict(zip(keys, x)) for x in sorted(rows, key=str)])
        return
    t = versus(rows)
    nd = against_nodrop(rows)
    s = summary(t)
    write_csv(res / f"lc_fusion_{a.tag}.csv", t)
    write_csv(res / f"lc_fusion_vs_nodrop_{a.tag}.csv", nd)
    write_csv(res / f"lc_fusion_summary_{a.tag}.csv", s)
    md = new_csv(res / f"lc_fusion_{a.tag}.md")
    md.write_text(markdown(t, s, nd) + "\n", encoding="utf-8")
    print(f"{md}: written")


if __name__ == "__main__":
    main()
