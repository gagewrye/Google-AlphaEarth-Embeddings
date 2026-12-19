"""
WP7: run files -> the tables under results/.

  python wp/7_leakage/wp7_tables.py            # after wp7_sweep.py run ... (and the repro commands)

  results/runs.csv            one row per run: split sizes, distances, pooled scores
  results/per_region.csv      one row per run and region
  results/block_table.csv     score against block size per model, with the spread from block
                              assignment (split seed) and from the model seed kept apart
  results/buffer_table.csv    score against buffer distance, against a control that drops as many
                              training chips at random, on the same test chips
  results/distance_table.csv  test chips grouped by distance to the nearest training chip
  results/repro_table.csv     the repo's own pooled commands rerun, against the README
  results/summary.csv         the shared WP format (one row per model, seed, split, region, metric)
"""
import argparse
import datetime
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

import wp7_leakage as L  # noqa: E402

SUMMARY_COLUMNS = ["package", "model", "features", "split", "region", "seed", "n_labels", "metric",
                   "value", "commit", "date", "notes"]
METRICS = ["mangrove_iou", "balanced_accuracy", "mangrove_iou_tuned"]
DIST_BINS = [0, 1.28, 2.5, 5, 10, 20, np.inf]
README = {"fcn_rf1": 0.91, "logreg": 0.90, "mlp_bn": 0.90}     # README 2.1, pooled IoU


def git_commit():
    try:
        return subprocess.check_output(["git", "-C", str(HERE), "rev-parse", "--short", "HEAD"],
                                       text=True).strip()
    except Exception:
        return ""


def load_runs(runs_dir):
    """-> (runs: one row per run, per_region, per_chip)."""
    metas, regs, chips = [], [], []
    for js in sorted(Path(runs_dir).glob("*.json")):
        m = json.loads(js.read_text())
        pc = pd.read_parquet(js.with_suffix(".parquet"))
        reg = L.summarise(pc)
        tuned = L.summarise(pc.drop(columns=["tp", "fp", "fn", "tn"]).rename(
            columns=dict(tp_t="tp", fp_t="fp", fn_t="fn", tn_t="tn")))
        reg["mangrove_iou_tuned"] = tuned.mangrove_iou.values
        reg.insert(0, "run", m["run"])
        regs.append(reg)
        pc.insert(0, "run", m["run"])
        chips.append(pc)
        flat = {k: v for k, v in m.items() if not isinstance(v, (dict, list))}
        for r in ("region_mean", "micro"):
            row = reg[reg.region == r].iloc[0]
            flat.update({f"{k}_{r}": row[k] for k in METRICS})
        metas.append(flat)
    if not metas:
        raise SystemExit(f"No runs under {runs_dir}.")
    runs = pd.DataFrame(metas)
    key = ["exp", "model", "block_deg", "split_seed", "model_seed", "buffer_km", "control"]
    return (runs, pd.concat(regs, ignore_index=True).merge(runs[["run", *key]], on="run"),
            pd.concat(chips, ignore_index=True).merge(runs[["run", *key]], on="run"))


def _sd(x):
    return float(np.std(x, ddof=1)) if len(x) > 1 else float("nan")


def block_table(runs, metric="mangrove_iou_region_mean"):
    """Per model and block size. The mean is over split seeds of the per-split mean over model
    seeds. sd_split: spread over block assignments (model seed 0 at each split seed). sd_model:
    spread over model seeds within a block assignment (pooled over the splits that have several).
    se = sd_split / sqrt(split seeds): the uncertainty of the mean that matters when two block
    sizes are compared, since each block size has its own test chips."""
    base = runs[(runs.buffer_km == 0)]
    rows = []
    for (model, deg), g in base.groupby(["model", "block_deg"]):
        per_split = g.groupby("split_seed")[metric].mean()
        s0 = g[g.model_seed == 0].set_index("split_seed")[metric]
        within = g.groupby("split_seed")[metric].agg(["var", "size"])
        within = within[within["size"] > 1]
        rows.append(dict(
            model=model, block_deg=deg, block_km=deg * L.KM_PER_DEG, runs=len(g),
            split_seeds=g.split_seed.nunique(), model_seeds=g.model_seed.nunique(),
            mean=per_split.mean(), sd_split=_sd(s0.values),
            sd_model=float(np.sqrt(within["var"].mean())) if len(within) else float("nan"),
            se=_sd(s0.values) / np.sqrt(len(s0)), min=g[metric].min(), max=g[metric].max(),
            micro_iou=g.groupby("split_seed").mangrove_iou_micro.mean().mean(),
            balanced_accuracy=g.groupby("split_seed").balanced_accuracy_region_mean.mean().mean(),
            tuned_iou=g.groupby("split_seed").mangrove_iou_tuned_region_mean.mean().mean(),
            test_frac=g.test_frac.mean(), train_chips=g.train_chips.mean(),
            nearest_train_km_median=g.nearest_train_km_median.mean(),
            test_chips_overlapping_train=g.test_chips_overlapping_train.mean()))
    out = pd.DataFrame(rows)
    ref = out[out.block_deg == 0.05].set_index("model")
    if len(ref):
        out["diff_vs_0.05"] = out["mean"] - out.model.map(ref["mean"])
        out["diff_se"] = np.sqrt(out.se ** 2 + out.model.map(ref.se) ** 2)
        out.loc[out.block_deg == 0.05, ["diff_se"]] = 0.0
    return out


def buffer_table(runs, metric="mangrove_iou_region_mean"):
    """Per model, block size and buffer: buffered runs against the unbuffered run and against the
    random-drop control, paired on split seed and model seed (identical test chips)."""
    key = ["model", "block_deg", "split_seed", "model_seed"]
    base = runs[runs.buffer_km == 0].set_index(key)
    rows = []
    for (model, deg, buf), g in runs[runs.buffer_km > 0].groupby(["model", "block_deg", "buffer_km"]):
        b = g[~g.control].set_index(key)
        c = g[g.control].set_index(key).reindex(b.index)
        z = base.reindex(b.index)
        d_ctrl, d_base = b[metric] - c[metric], b[metric] - z[metric]
        d_micro = b.mangrove_iou_micro - c.mangrove_iou_micro
        n = int(d_ctrl.notna().sum())
        rows.append(dict(
            model=model, block_deg=deg, buffer_km=buf, pairs=n,
            unbuffered=z[metric].mean(), buffered=b[metric].mean(), control=c[metric].mean(),
            buffered_minus_control=d_ctrl.mean(), sd=_sd(d_ctrl.dropna().values),
            se=_sd(d_ctrl.dropna().values) / np.sqrt(max(n, 1)),
            buffered_minus_unbuffered=d_base.mean(),
            micro_buffered_minus_control=d_micro.mean(),
            micro_se=_sd(d_micro.dropna().values) / np.sqrt(max(n, 1)),
            train_chips=b.train_chips.mean(), train_chips_unbuffered=z.train_chips.mean(),
            regions_without_train=b.regions_without_train.mean(),
            nearest_train_km_median=b.nearest_train_km_median.mean()))
    return pd.DataFrame(rows)


def distance_table(per_chip):
    """Unbuffered runs: test chips grouped by centre distance to the nearest train/val chip.
    Descriptive only (chips far from training also sit in different places)."""
    pc = per_chip[per_chip.buffer_km == 0].copy()
    pc["dist_bin"] = pd.cut(pc.nearest_train_km, DIST_BINS, right=False).astype(str)
    rows = []
    for (model, deg, b), g in pc.groupby(["model", "block_deg", "dist_bin"]):
        s = L.scores(*g[["tp", "fp", "fn", "tn"]].sum())
        rows.append(dict(model=model, block_deg=deg, nearest_train_km=b,
                         test_chips_per_run=len(g) / g.run.nunique(), share_of_test_chips=len(g) / len(pc[(pc.model == model) & (pc.block_deg == deg)]),
                         overlapping_train=g.overlaps_train.mean(),
                         mangrove_iou=s["mangrove_iou"], balanced_accuracy=s["balanced_accuracy"],
                         error_rate=(g.fp.sum() + g.fn.sum()) / max(s["valid_px"], 1)))
    return pd.DataFrame(rows)


def repro_table(repro_dir, committed_dir):
    """The repo's pooled commands rerun here (repro_dir) against the committed results folders
    and the README. Mean over regions of argmax mangrove IoU, as `compare-seg` prints."""
    names = {"pooled_fcn_rf1": "fcn_rf1", "pooled_mlp_h128-64_bn_do0.1": "mlp_bn",
             "pooled_pixel_logreg": "logreg"}
    rows = []
    for folder, where in ((Path(repro_dir), "rerun"), (Path(committed_dir), "committed")):
        for f in sorted(folder.glob("*/summary.csv")):
            stem = f.parent.name
            base = stem.rsplit("_s", 1)[0] if stem.rsplit("_s", 1)[-1].isdigit() else stem
            if base not in names:
                continue
            s = pd.read_csv(f)
            has = s[s.mangrove_px > 0]
            rows.append(dict(model=names[base], source=where, run=stem, regions=len(s),
                             regions_without_test_mangrove=int((s.mangrove_px == 0).sum()),
                             mean_iou_all_regions=s.mangrove_iou.mean(),
                             mean_iou_regions_with_mangrove=has.mangrove_iou.mean(),
                             mean_iou_tuned=has.mangrove_iou_tuned.mean() if "mangrove_iou_tuned" in s else np.nan,
                             readme=README[names[base]]))
    return pd.DataFrame(rows)


def summary_rows(runs, per_region, repro_dir=None, commit="", date=""):
    rows = []
    info = runs.set_index("run")
    for r in per_region.itertuples():
        m = info.loc[r.run]
        split = f"pooled_block{m.block_deg:g}deg_split{m.split_seed}"
        if m.buffer_km:
            split += f"_buffer{m.buffer_km:g}km" + ("_randomdrop" if m.control else "")
        region = {"region_mean": "all", "micro": "all_pixels"}.get(r.region, r.region)
        note = (f"train chips {m.train_chips}; test chips {r.chips}; median distance to nearest "
                f"train chip {m.nearest_train_km_median:.2f} km")
        for metric in METRICS:
            rows.append(["wp7", m.model, "alphaearth_64", split, region, m.model_seed,
                         m.get("train_px", ""), metric, round(float(getattr(r, metric)), 5),
                         commit, date, note])
    if repro_dir and Path(repro_dir).exists():
        names = {"pooled_fcn_rf1": "fcn_rf1", "pooled_mlp_h128-64_bn_do0.1": "mlp_bn",
                 "pooled_pixel_logreg": "logreg"}
        for f in sorted(Path(repro_dir).glob("*/summary.csv")):
            stem = f.parent.name
            tail = stem.rsplit("_s", 1)
            base, seed = (tail[0], int(tail[1])) if tail[-1].isdigit() else (stem, 42)
            if base not in names:
                continue
            for r in pd.read_csv(f).itertuples():
                for metric in ("mangrove_iou", "mangrove_iou_tuned"):
                    rows.append(["wp7", names[base], "alphaearth_64", "pooled_repo_block0.1deg",
                                 r.region, seed, "", metric, round(float(getattr(r, metric)), 5),
                                 commit, date, f"repo CLI rerun ({stem}); test mangrove px {r.mangrove_px}"])
    out = pd.DataFrame(rows, columns=SUMMARY_COLUMNS)
    out["n_labels"] = out.n_labels.replace({np.nan: ""})
    return out


def build(runs_dir, out_dir, repro_dir=None, committed_dir=None, commit=None, figures=True):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    runs, per_region, per_chip = load_runs(runs_dir)
    commit = git_commit() if commit is None else commit
    date = datetime.date.today().isoformat()
    res = dict(runs=runs, per_region=per_region, block_table=block_table(runs),
               block_table_micro=block_table(runs, "mangrove_iou_micro"),
               buffer_table=buffer_table(runs), distance_table=distance_table(per_chip))
    if repro_dir and Path(repro_dir).exists():
        res["repro_table"] = repro_table(repro_dir, committed_dir)
    for k, v in res.items():
        v.to_csv(out / f"{k}.csv", index=False, float_format="%.5g")
    summary_rows(runs, per_region, repro_dir, commit, date).to_csv(out / "summary.csv", index=False)
    if figures:
        import wp7_figures
        wp7_figures.make(out)
    return res


def main(argv=None):
    from wp7_sweep import load_config
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(HERE / "config.yaml"))
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    res = build(cfg["runs_dir"], HERE / "results", HERE / "results" / "repro" / "model_comparison",
                HERE.parents[1] / "results" / "model_comparison", figures=not a.no_figures)
    pd.set_option("display.width", 250)
    for k in ("block_table", "buffer_table", "repro_table"):
        if k in res and len(res[k]):
            print(f"\n== {k}\n{res[k].round(4).to_string(index=False)}")


if __name__ == "__main__":
    main()
