"""Tables of the WP10 FLAIR-HUB training runs (results/runs_lc/*.json) -> new CSVs in results/.

mIoU is computed from the confusion matrix pooled over every test tile (all held-out domains), over
the classes with at least one test pixel. Seeds: mean and sample sd over runs. Differences between
arms are paired by seed (and, in the sweep, by domain draw): mean, sd, n of the paired differences.
"clear" = every paired difference has the same sign and |mean| > 2 x sd / sqrt(n); otherwise the
difference is not clear of seed (and draw) noise.

    python -m pubdrone.analyse_lc [--tag addendum1]

Writes (refuses to overwrite) results/lc_<table>_<tag>.csv for: arms, classes, controls, sweep,
sweep_runs, years, years_offset, years_classes, s2dates, region, gpu.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .common import load_config, new_csv
from .train_lc import iou_from

ARM_NAMES = {"drone": "aerial only", "drone_s2": "+ Sentinel-2", "drone_ae": "+ AlphaEarth", "drone_both": "+ both"}


def load_runs(d):
    return [json.loads(p.read_text()) for p in sorted(Path(d).glob("*.json"))]


def pooled(run, variant, sites=None):
    """[K, K] confusion summed over test sites (all, or the given ones) for one variant."""
    v = run["variants"].index(variant)
    return sum(np.asarray(c[v], float) for s, c in run["confusion"].items() if sites is None or s in sites)


def miou(cm):
    return float(np.nanmean(iou_from(cm)))


def stats(x):
    x = np.asarray(x, float)
    return float(x.mean()), float(x.std(ddof=1)) if len(x) > 1 else float("nan"), len(x)


def paired(d):
    """mean, sd, n, clear of paired differences."""
    d = np.asarray(d, float)
    m, s, n = stats(d)
    clear = n > 1 and (np.all(d > 0) or np.all(d < 0)) and abs(m) > 2 * s / np.sqrt(n)
    return m, s, n, bool(clear)


def fmt(v, k=4):
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else round(v, k) if isinstance(v, float) else v


def write(path, header, rows):
    with open(new_csv(path), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow([fmt(v) for v in r])
    print(f"{path}: {len(rows)} rows")


def key(r):
    return (r["arm"], r["shuffle_train"], r.get("rgbi", False))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config")
    ap.add_argument("--tag", default="addendum1")
    a = ap.parse_args()
    cfg = load_config(a.config)
    res = Path(cfg["results_dir"])
    runs = load_runs(res / "runs_lc")
    out = lambda t: res / f"lc_{t}_{a.tag}.csv"
    full = [r for r in runs if r["split"] == "official" and not r.get("n_domains")]
    classes = full[0]["classes"] if full else runs[0]["classes"]
    by = defaultdict(dict)                         # (arm, shuftrain, rgbi) -> seed -> run
    for r in full:
        by[key(r)][r["seed"]] = r
    base = by.get(("drone", False, False), {})

    # --- arms on official: base, missing, shuffled-at-test
    rows, crow = [], []
    for k in sorted(by, key=lambda k: (k[2], k[1], list(ARM_NAMES).index(k[0]))):
        seeds = sorted(by[k])
        for v in ("base", "mean", "shuffle"):
            if v not in by[k][seeds[0]]["variants"]:
                continue
            vals = [miou(pooled(by[k][s], v)) for s in seeds]
            m, sd, n = stats(vals)
            common = [s for s in seeds if s in base]
            dm, dsd, dn, clear = paired([miou(pooled(by[k][s], v)) - miou(pooled(base[s], "base")) for s in common]) if common else (None,) * 4
            rows.append([ARM_NAMES[k[0]] + (" (shuffled in training)" if k[1] else "") + (" RGBI" if k[2] else ""),
                         k[0], k[1], k[2], v, m, sd, n, dm, dsd, dn, clear])
    write(out("arms"), ["arm", "arm_id", "shuffle_train", "rgbi", "eval_variant", "miou_mean", "miou_sd", "n_seeds",
                        "gain_vs_aerial_only_mean", "gain_sd", "n_pairs", "clear_of_seed_noise"], rows)

    # --- per-class IoU on official, gain vs aerial only
    rows = []
    for k in sorted(by, key=lambda k: (k[2], k[1], list(ARM_NAMES).index(k[0]))):
        seeds = sorted(by[k])
        ious = np.array([iou_from(pooled(by[k][s], "base")) for s in seeds])
        for c, name in enumerate(classes):
            m, sd, n = stats(ious[:, c])
            common = [s for s in seeds if s in base]
            d = [iou_from(pooled(by[k][s], "base"))[c] - iou_from(pooled(base[s], "base"))[c] for s in common]
            dm, dsd, dn, clear = paired(d) if common and k != ("drone", False, False) else (None,) * 4
            rows.append([ARM_NAMES[k[0]] + (" (shuffled in training)" if k[1] else "") + (" RGBI" if k[2] else ""),
                         name, m, sd, n, dm, dsd, dn, clear])
    write(out("classes"), ["arm", "class", "iou_mean", "iou_sd", "n_seeds", "gain_vs_aerial_only_mean", "gain_sd", "n_pairs",
                           "clear_of_seed_noise"], rows)

    # --- controls: each input's own missing / shuffled variants vs the arm's base, paired by seed
    rows = []
    for k in sorted(by, key=lambda k: (k[2], k[1], list(ARM_NAMES).index(k[0]))):
        seeds = sorted(by[k])
        for v in by[k][seeds[0]]["variants"]:
            if v == "base" or v.startswith(("date:", "year:")):
                continue
            d = [miou(pooled(by[k][s], v)) - miou(pooled(by[k][s], "base")) for s in seeds]
            rows.append([ARM_NAMES[k[0]] + (" (shuffled in training)" if k[1] else ""), v, *paired(d)])
    write(out("controls"), ["arm", "variant", "change_vs_input_present_mean", "sd", "n_seeds", "clear_of_seed_noise"], rows)

    # --- training-diversity sweep (paired by d, draw, seed) + the full-data runs as "all tiles"
    sw = [r for r in runs if r["split"] == "official" and r.get("n_domains")]
    cell = defaultdict(dict)
    for r in sw:
        cell[(r["n_domains"], r["n_train_tiles"])][(r["arm"], r["draw"], r["seed"])] = r
    run_rows, rows = [], []
    for (d, nt), rr in sorted(cell.items()):
        for (arm, draw, seed), r in sorted(rr.items()):
            run_rows.append([d, nt, arm, draw, seed, ";".join(q[0] for q in r["quotas"]), miou(pooled(r, "base")),
                             miou(pooled(r, "mean")) if "mean" in r["variants"] else None,
                             miou(pooled(r, "shuffle")) if "shuffle" in r["variants"] else None])
        for arm in ("drone", "drone_s2", "drone_ae"):
            ks = sorted(k for k in rr if k[0] == arm)
            if not ks:
                continue
            m, sd, n = stats([miou(pooled(rr[k], "base")) for k in ks])
            pairs = [(k, ("drone",) + k[1:]) for k in ks if ("drone",) + k[1:] in rr]
            g = paired([miou(pooled(rr[k], "base")) - miou(pooled(rr[b], "base")) for k, b in pairs]) if arm != "drone" and pairs else (None,) * 4
            draws = sorted({k[1] for k in ks})
            # spread between draws: per draw, the paired gain averaged over seeds
            per_draw = [np.mean([miou(pooled(rr[k], "base")) - miou(pooled(rr[b], "base")) for k, b in pairs if k[1] == dr])
                        for dr in draws] if arm != "drone" and pairs else []
            rows.append([d, nt, ARM_NAMES[arm], len(ks), len(draws), m, sd, *g,
                         ";".join(f"{x:.4f}" for x in per_draw), min(per_draw) if per_draw else None, max(per_draw) if per_draw else None])
    for arm in ("drone", "drone_s2", "drone_ae"):        # full data: every training domain, every tile
        k = (arm, False, False)
        if k not in by:
            continue
        seeds = sorted(by[k])
        m, sd, n = stats([miou(pooled(by[k][s], "base")) for s in seeds])
        g = paired([miou(pooled(by[k][s], "base")) - miou(pooled(base[s], "base")) for s in seeds if s in base]) if arm != "drone" else (None,) * 4
        rows.append([56, by[k][seeds[0]]["n_train_tiles"] if "n_train_tiles" in by[k][seeds[0]] else "", ARM_NAMES[arm], n, 1, m, sd, *g, "", None, None])
    write(out("sweep"), ["n_domains", "n_train_tiles", "arm", "n_runs", "n_draws", "miou_mean", "miou_sd", "gain_vs_aerial_only_mean",
                         "gain_sd", "n_pairs", "clear_of_noise", "gain_per_draw", "gain_draw_min", "gain_draw_max"], rows)
    write(out("sweep_runs"), ["n_domains", "n_train_tiles", "arm", "draw", "seed", "train_domains", "miou", "miou_input_missing",
                              "miou_input_shuffled"], run_rows)

    # --- year offset: AlphaEarth by calendar year and by offset from the flight year; Sentinel-2 dates
    sites = {s: v["year"] for s, v in cfg["sites"].items()}
    rows, orows, crows, srows = [], [], [], []
    for k in [("drone_ae", False, False), ("drone_both", False, False)]:
        if k not in by:
            continue
        seeds = sorted(by[k])
        r0 = by[k][seeds[0]]
        test_sites = sorted(r0["confusion"])
        for y in range(2017, 2026):
            v = f"year:ae:{y}"
            d = [miou(pooled(by[k][s], v)) - miou(pooled(by[k][s], "base")) for s in seeds]
            m, sd, n = stats([miou(pooled(by[k][s], v)) for s in seeds])
            rows.append([ARM_NAMES[k[0]], y, sum(sites[t] == y for t in test_sites), m, sd, n, *paired(d)])
            ious = np.array([iou_from(pooled(by[k][s], v)) - iou_from(pooled(by[k][s], "base")) for s in seeds])
            for c, name in enumerate(classes):
                crows.append([ARM_NAMES[k[0]], "calendar", y, name, *paired(ious[:, c])])
        for off in range(-5, 9):
            # each test domain read at its own flight year + off (domains where that year is outside 2017-2025 drop out)
            use = [t for t in test_sites if 2017 <= sites[t] + off <= 2025]
            if not use:
                continue
            vals, d, base_same = [], [], []
            for s in seeds:
                cm = sum(pooled(by[k][s], f"year:ae:{sites[t] + off}", [t]) for t in use)
                cb = pooled(by[k][s], "base", use)
                vals.append(miou(cm))
                d.append(miou(cm) - miou(cb))
                base_same.append(miou(cb))
            m, sd, n = stats(vals)
            orows.append([ARM_NAMES[k[0]], off, len(use), m, sd, float(np.mean(base_same)), *paired(d)])
            if off in (-2, -1, 1, 2):
                ious = np.array([iou_from(sum(pooled(by[k][s], f"year:ae:{sites[t] + off}", [t]) for t in use))
                                 - iou_from(pooled(by[k][s], "base", use)) for s in seeds])
                for c, name in enumerate(classes):
                    crows.append([ARM_NAMES[k[0]], "offset", off, name, *paired(ious[:, c])])
    for k in [("drone_s2", False, False), ("drone_both", False, False)]:
        if k not in by:
            continue
        seeds = sorted(by[k])
        r0 = by[k][seeds[0]]
        for v in [x for x in r0["variants"] if x.startswith("date:s2")]:
            ok = [s for s, av in r0["available"].items() if av.get(v)]
            d = [miou(pooled(by[k][s], v, ok)) - miou(pooled(by[k][s], "base", ok)) for s in seeds]
            m, sd, n = stats([miou(pooled(by[k][s], v, ok)) for s in seeds])
            srows.append([ARM_NAMES[k[0]], v.split(":")[-1], len(ok), len(r0["available"]), m, sd,
                          float(np.mean([miou(pooled(by[k][s], "base", ok)) for s in seeds])), *paired(d)])
            ious = np.array([iou_from(pooled(by[k][s], v, ok)) - iou_from(pooled(by[k][s], "base", ok)) for s in seeds])
            for c, name in enumerate(classes):
                crows.append([ARM_NAMES[k[0]], "s2", v.split(":")[-1], name, *paired(ious[:, c])])
    write(out("years"), ["arm", "ae_year", "n_test_domains_flown_that_year", "miou_mean", "miou_sd", "n_seeds",
                         "change_vs_flight_year_mean", "sd", "n", "clear_of_seed_noise"], rows)
    write(out("years_offset"), ["arm", "ae_offset_years", "n_test_domains", "miou_mean", "miou_sd", "miou_flight_year_same_domains",
                                "change_mean", "sd", "n", "clear_of_seed_noise"], orows)
    write(out("s2dates"), ["arm", "s2_window", "n_test_domains_available", "n_test_domains", "miou_mean", "miou_sd",
                           "miou_flight_window_same_domains", "change_mean", "sd", "n", "clear_of_seed_noise"], srows)
    write(out("years_classes"), ["arm", "kind", "year_or_offset", "class", "iou_change_mean", "sd", "n", "clear_of_seed_noise"], crows)

    # --- owner's 2x2: image {RGB, RGBI} x satellite {none, + AlphaEarth} (and + Sentinel-2), paired by seed
    rows, crows = [], []
    for sat in ("drone_ae", "drone_s2"):
        cells = {(img, s): by.get((arm, False, img == "RGBI"), {}) for img in ("RGB", "RGBI") for s, arm in (("none", "drone"), ("sat", sat))}
        seeds = sorted(set.intersection(*[set(v) for v in cells.values()])) if all(cells.values()) else []
        if not seeds:
            continue

        def val(img, s, seed, c=None):
            cm = pooled(cells[(img, s)][seed], "base")
            return miou(cm) if c is None else iou_from(cm)[c]
        for c in [None] + list(range(len(classes))):
            g_rgb = [val("RGB", "sat", s, c) - val("RGB", "none", s, c) for s in seeds]
            g_rgbi = [val("RGBI", "sat", s, c) - val("RGBI", "none", s, c) for s in seeds]
            nir = [val("RGBI", "none", s, c) - val("RGB", "none", s, c) for s in seeds]
            row = [ARM_NAMES[sat], "mIoU" if c is None else classes[c]]
            for img, s in (("RGB", "none"), ("RGB", "sat"), ("RGBI", "none"), ("RGBI", "sat")):
                m, sd, _ = stats([val(img, s, x, c) for x in seeds])
                row += [m, sd]
            row += [len(seeds), *paired(g_rgb), *paired(g_rgbi), *paired(np.subtract(g_rgbi, g_rgb)), *paired(nir)]
            (rows if c is None else crows).append(row)
    hdr = ["satellite", "metric_or_class", "rgb_mean", "rgb_sd", "rgb_sat_mean", "rgb_sat_sd", "rgbi_mean", "rgbi_sd",
           "rgbi_sat_mean", "rgbi_sat_sd", "n_seeds"]
    for p in ("gain_rgb", "gain_rgbi", "gain_rgbi_minus_gain_rgb", "nir_gain_no_sat"):
        hdr += [f"{p}_mean", f"{p}_sd", f"{p}_n", f"{p}_clear"]
    write(out("rgbi_2x2"), hdr, rows + crows)

    # --- region fold
    rg = [r for r in runs if r["split"] != "official"]
    rows = []
    for split in sorted({r["split"] for r in rg}):
        rb = {(r["arm"], r["seed"]): r for r in rg if r["split"] == split and not r["shuffle_train"]}
        for arm in ARM_NAMES:
            ks = sorted(k for k in rb if k[0] == arm)
            if not ks:
                continue
            m, sd, n = stats([miou(pooled(rb[k], "base")) for k in ks])
            g = paired([miou(pooled(rb[k], "base")) - miou(pooled(rb[("drone", k[1])], "base")) for k in ks
                        if ("drone", k[1]) in rb]) if arm != "drone" else (None,) * 4
            rows.append([split, ARM_NAMES[arm], len(rb[ks[0]]["confusion"]), m, sd, n, *g])
    write(out("region"), ["split", "arm", "n_test_domains", "miou_mean", "miou_sd", "n_seeds", "gain_vs_aerial_only_mean", "gain_sd",
                          "n_pairs", "clear_of_seed_noise"], rows)

    # --- GPU time (wall time of each run, startup to results written)
    rows = defaultdict(lambda: [0, 0.0])
    for r in runs:
        ph = ("sweep" if r.get("n_domains") else "rgbi" if r.get("rgbi") else "official" if r["split"] == "official" else r["split"])
        rows[ph][0] += 1
        rows[ph][1] += r.get("wall_s", sum(r["epoch_s"]) + r["eval_s"]) / 3600
    tot = [sum(v[0] for v in rows.values()), sum(v[1] for v in rows.values())]
    write(out("gpu"), ["phase", "runs", "gpu_hours"], [[k, *v] for k, v in sorted(rows.items())] + [["all", *tot]])


if __name__ == "__main__":
    main()
