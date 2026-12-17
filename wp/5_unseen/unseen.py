"""
WP5: train on the training regions, score on unseen regions, keep the full confusion matrix.

Protocol (the README's Baja protocol, `train-seg --protocol pooled` then `eval-seg`, with one
change: all 11 regions train instead of 10)
  train    80% of each training region's ~10 km blocks, minus 10% of those as validation
  val      epoch selection (train-seg models) on training regions only
  test     every chip of each unseen region; also the held-out 20% of training-region blocks,
           as the in-distribution reference
The unseen regions are never read before the model is final: they take no part in training,
epoch selection, thresholds or hyperparameters. Scores are argmax over the 11 classes.

Models are WP4's, with WP4's names and settings:
  knn, logreg, pixel_mlp                      sklearn, on pixels sampled from the same train chips
  mlp_h128-64, mlp_h128-64_bn_do0.1           train-seg --model mlp
  fcn_rf1, fcn_rf63, segformer                train-seg --model fcn / segformer

Train sets
  all11      all 11 regions of configs/default.yaml (the WP5 deliverable)
  no_mexpac  the README's Baja protocol: Mexico Pacific left out. Control for the README numbers.

  python wp/5_unseen/unseen.py run --models knn logreg pixel_mlp --seeds 0 1 2 --wandb
  python wp/5_unseen/unseen.py summarize

`run` is resumable: a (train set, model, seed) whose unseen.json exists is skipped. Each writes
<results>/runs/<train_set>/<folder>/unseen.json: per test region the 11 x 11 confusion matrix
(rows = label, columns = prediction) and mangrove AP. `summarize` turns those into summary.csv
(team columns), tables.md and errors.csv (which classes are confused with mangrove).
"""
import argparse
import os
import sys

# The PC is shared: cap this process at WP5_THREADS cores (default 2) before numpy / torch load,
# and run at below-normal priority.
THREADS = int(os.environ.get("WP5_THREADS", "2"))
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = str(THREADS)
if sys.platform == "win32":
    import ctypes
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)

import csv
import datetime
import json
import logging
import subprocess
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger("wp5")

HERE = Path(__file__).resolve().parent
SHARED_CHIPS = "A:/Desktop/AlphaEarth/repo/data/chips"     # shared extraction, read-only
PIXEL = {"knn": "knn", "logreg": "logreg", "pixel_mlp": "mlp"}   # ours -> mangrove_embed.pixel
SEG = {
    "mlp_h128-64": dict(model="mlp", mlp_hidden=(128, 64)),
    "mlp_h128-64_bn_do0.1": dict(model="mlp", mlp_hidden=(128, 64), mlp_norm=True, mlp_dropout=0.1),
    "fcn_rf1": dict(model="fcn", fcn_dilations=(0, 0, 0, 0, 0)),
    "fcn_rf63": dict(model="fcn", fcn_dilations=(1, 2, 4, 8, 16)),
    "segformer": dict(model="segformer"),
}
MODELS = list(PIXEL) + list(SEG)
DESCRIBE = {
    "knn": "kNN k=5 cosine on chip pixels",
    "logreg": "logistic regression on chip pixels",
    "pixel_mlp": "sklearn MLP 128-64 on chip pixels, no BatchNorm or dropout",
    "mlp_h128-64": "per-pixel MLP 128-64 (1x1 convs), no regularization",
    "mlp_h128-64_bn_do0.1": "per-pixel MLP 128-64 with BatchNorm and dropout 0.1",
    "fcn_rf1": "per-pixel FCN (all 1x1 blocks, 10 m receptive field)",
    "fcn_rf63": "dilated FCN, 630 m receptive field",
    "segformer": "SegFormer-B0, ADE-pretrained, 64-band stem",
}
TRAIN_SETS = {"all11": None, "no_mexpac": ("mexico_pacific",)}   # name -> regions left out
WB_PROJECT, WB_GROUP = "alphaearth-mangrove-paper", "wp5"
SUMMARY_COLS = ["package", "model", "features", "split", "region", "seed", "n_labels", "metric",
                "value", "commit", "date", "notes"]
METRICS = ["mangrove_iou", "balanced_accuracy", "mangrove_precision", "mangrove_recall",
           "mangrove_ap"]
TIMING_COLS = ["train_set", "model", "folder", "seed", "seconds", "device", "commit", "date"]
K = 0   # mangrove's row / column in a confusion matrix (class 1)


# ------------------------------------------------------------------ pure helpers (tested)
def confusion(y, pred, n=11):
    """n x n counts, rows = label, columns = prediction; y and pred hold class ids 1..n."""
    y, pred = np.asarray(y, np.int64) - 1, np.asarray(pred, np.int64) - 1
    return np.bincount(y * n + pred, minlength=n * n).reshape(n, n)


def scores(cm):
    """Mangrove-vs-rest scores from a confusion matrix (rows = label, columns = prediction).
    balanced_accuracy = (mangrove recall + non-mangrove recall) / 2, as in WP4; nan when the
    region has no mangrove or no non-mangrove pixels."""
    cm = np.asarray(cm, float)
    tp = cm[K, K]
    fn, fp = cm[K].sum() - tp, cm[:, K].sum() - tp
    tn = cm.sum() - tp - fn - fp
    rec = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    return dict(mangrove_iou=float(tp / max(tp + fp + fn, 1)),
                balanced_accuracy=float((rec + spec) / 2),
                mangrove_precision=float(tp / max(tp + fp, 1)),
                mangrove_recall=float(rec),
                mangrove_px=int(tp + fn), valid_px=int(cm.sum()))


def error_rows(cm, class_names):
    """One row per non-mangrove class: how it is confused with mangrove.
      fp_px        pixels labelled this class and predicted mangrove
      fp_rate      fp_px / pixels labelled this class      (how often the class is called mangrove)
      fp_share     fp_px / all false-positive pixels       (what the false mangrove is made of)
      fn_px        pixels labelled mangrove and predicted this class
      fn_share     fn_px / all missed mangrove pixels      (what missed mangrove is called)"""
    cm = np.asarray(cm, float)
    fp_tot = cm[:, K].sum() - cm[K, K]
    fn_tot = cm[K].sum() - cm[K, K]
    rows = []
    for i, c in enumerate(class_names):
        if i == K:
            continue
        rows.append(dict(cls=c, label_px=int(cm[i].sum()), fp_px=int(cm[i, K]),
                         fp_rate=cm[i, K] / cm[i].sum() if cm[i].sum() else float("nan"),
                         fp_share=cm[i, K] / fp_tot if fp_tot else 0.0,
                         fn_px=int(cm[K, i]), fn_share=cm[K, i] / fn_tot if fn_tot else 0.0))
    return rows


def pooled_split(df, seed, block_deg=0.1, val_frac=0.1, test_frac=0.2):
    """train-seg's pooled split: (train, val, test) boolean masks over the chip index."""
    from mangrove_embed.seg.train import add_blocks, split_blocks
    df = add_blocks(df, block_deg)
    test = split_blocks(df, test_frac, seed + 1)
    val = np.zeros(len(df), bool)
    val[np.flatnonzero(~test)] = split_blocks(df[~test], val_frac, seed)
    return ~test & ~val, val, test


def folder_of(model, seed):
    if model in PIXEL:
        return f"pooled_pixel_{PIXEL[model]}_s{seed}"
    from mangrove_embed.seg.train import TrainConfig, run_name
    return run_name(replace(TrainConfig(seed=seed, name_seed=True), **SEG[model]), "pooled")


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, cwd=HERE).stdout.strip()
    except OSError:
        return ""


def wait_for_gpu(min_free_mb, poll_s=60):
    """Block until the shared GPU has min_free_mb free. No-op without nvidia-smi."""
    while min_free_mb:
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free",
                                  "--format=csv,noheader,nounits"], capture_output=True, text=True)
            free = int(out.stdout.split()[0])
        except (OSError, ValueError, IndexError):
            return
        if free >= min_free_mb:
            return
        log.info("GPU has %d MB free, need %d; waiting", free, min_free_mb)
        time.sleep(poll_s)


def gpu_hours(results_dir):
    path = Path(results_dir) / "timing.csv"
    if not path.exists():
        return 0.0
    with open(path, newline="") as f:
        return sum(float(r["seconds"]) for r in csv.DictReader(f)
                   if r["device"].startswith("cuda")) / 3600


def _record(results_dir, **row):
    path = Path(results_dir) / "timing.csv"
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=TIMING_COLS)
        if new:
            w.writeheader()
        w.writerow(row)


# ------------------------------------------------------------------ one (model, seed)
def fit_pixel(model, seed, df, masks, tests, n_train=30_000, n_test=500_000):
    """sklearn model on pixels sampled from the train chips (n_train per region), scored on a
    uniform sample of up to n_test valid pixels per test set."""
    from sklearn.metrics import average_precision_score
    from mangrove_embed import MANGROVE, pixel
    train, _, _ = masks
    Xs, Ys = [], []
    for g in sorted(df.region.unique()):
        X, Y = pixel.sample_pixels(list(df.path[train & (df.region == g).values]), n_train, seed)
        Xs.append(X); Ys.append(Y)
    Xtr, ytr = np.concatenate(Xs), np.concatenate(Ys)
    m = pixel.make(PIXEL[model], seed)
    if model == "knn":
        m.set_params(n_jobs=THREADS)
    m.fit(Xtr, ytr)
    cl = np.asarray(m.classes_)
    out = {}
    for name, paths in tests.items():
        Xte, yte = pixel.sample_pixels(paths, n_test, seed + 2)
        if not len(yte):
            continue
        proba = m.predict_proba(Xte)
        t = yte == MANGROVE
        ap = float(average_precision_score(t, proba[:, list(cl).index(MANGROVE)])) if t.any() else None
        out[name] = dict(cm=confusion(yte, cl[proba.argmax(1)]).tolist(), mangrove_ap=ap,
                         chips=len(paths))
    return out, dict(n_labels=int(len(ytr)), params=pixel.n_params(m), device="cpu")


def fit_seg(model, seed, chips_dir, regions, tests, out_dir, wandb_cfg=None, **overrides):
    """train-seg pooled on `regions`, then the saved best-validation checkpoint on each test set."""
    import torch
    from mangrove_embed.seg import train as seg
    torch.set_num_threads(1)
    tc = replace(seg.TrainConfig(chips_dir=str(chips_dir), out_dir=str(out_dir), seed=seed,
                                 name_seed=True), **SEG[model], **overrides)
    if wandb_cfg:
        tc = replace(tc, wandb=True, **wandb_cfg)
    folder = seg.run_name(tc, "pooled")
    js = Path(out_dir) / folder / "pooled.json"
    if not js.exists():
        seg.run(tc, "pooled", regions=regions)
    res = json.loads(js.read_text())
    x0 = np.load(next(p for paths in tests.values() for p in paths))["x"]
    net, tc2 = seg.load_checkpoint(js, x0.shape[0], x0.shape[-1], overrides.get("device"))
    device = seg._device(tc2)
    amp = seg._use_amp(tc2, device)
    out = {}
    for name, paths in tests.items():
        if not paths:
            continue
        meter = seg.Meter()
        with torch.no_grad():
            for x, y in seg._loader(paths, replace(tc2, workers=0), False, device):
                with seg._autocast(device, amp):
                    meter.update(net(x.to(device)), y.to(device))
        out[name] = dict(cm=meter.cm.tolist(), mangrove_ap=meter.result()["mangrove_ap"],
                         chips=len(paths))
    info = dict(n_labels=int(sum(res["train_class_px"].values())),
                params=res["model_info"]["params"], device=str(device),
                best_epoch=res["best_epoch"], train_chips=res["train_chips"])
    return out, info


def run_queue(chips_dir, test_chips, results_dir, models, seeds, train_set="all11", wandb=False,
              min_free_mb=0, limit_hours=None, n_train=30_000, n_test=500_000, **seg_overrides):
    """Run every missing (seed, model). Returns the number run."""
    from mangrove_embed import CLASS_NAMES
    from mangrove_embed.seg import train as seg
    from mangrove_embed.wb import log_run, update_summary

    df = seg.load_index(chips_dir)
    drop = TRAIN_SETS[train_set] or ()
    df = df[~df.region.isin(drop)].reset_index(drop=True)
    regions = sorted(df.region.unique())
    te = seg.load_index(test_chips)
    if set(te.region) & set(regions):
        raise SystemExit(f"test regions overlap training regions: {set(te.region) & set(regions)}")
    out_dir = Path(results_dir) / "runs" / train_set
    out_dir.mkdir(parents=True, exist_ok=True)
    commit, n_run = git_commit(), 0
    for seed in seeds:
        masks = pooled_split(df, seed)
        tests = {r: list(g.path) for r, g in te.groupby("region")}
        kinds = {r: "unseen" for r in tests}
        for r in regions:   # in-distribution reference: train-seg's held-out pooled blocks
            tests[r] = list(df.path[masks[2] & (df.region == r).values])
            kinds[r] = "pooled"
        for model in models:
            folder = folder_of(model, seed)
            path = out_dir / folder / "unseen.json"
            if path.exists():
                continue
            note = (f"WP5 unseen regions, {train_set}: {DESCRIBE[model]}; pooled training on "
                    f"{len(regions)} regions, seed {seed}; scored on {sorted(te.region.unique())}")
            name = f"{train_set}/{folder}"
            t0 = time.time()
            if model in PIXEL:
                scored, info = fit_pixel(model, seed, df, masks, tests, n_train, n_test)
            else:
                if limit_hours is not None and gpu_hours(results_dir) >= limit_hours:
                    log.warning("GPU budget of %.1f h reached; stopping before %s s%d",
                                limit_hours, model, seed)
                    return n_run
                wait_for_gpu(min_free_mb)
                wb = dict(wandb_project=WB_PROJECT, wandb_group=WB_GROUP, wandb_name=name,
                          wandb_notes=note, wandb_tags=("wp5", train_set, model)) if wandb else None
                scored, info = fit_seg(model, seed, chips_dir, regions, tests, out_dir, wb,
                                       **seg_overrides)
            secs = round(time.time() - t0, 1)
            for r, s in scored.items():
                s["kind"] = kinds[r]
                s.update(scores(s["cm"]))
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(dict(
                model=model, seed=seed, train_set=train_set, train_regions=regions, folder=folder,
                class_names=CLASS_NAMES, commit=commit, date=datetime.date.today().isoformat(),
                seconds=secs, description=note, **info, test=scored)))
            _record(results_dir, train_set=train_set, model=model, folder=folder, seed=seed,
                    seconds=secs, device=info["device"], commit=commit,
                    date=datetime.date.today().isoformat())
            for r, s in scored.items():
                if s["kind"] == "unseen":
                    print(f"[{train_set}/{folder}] -> {r}: IoU {s['mangrove_iou']:.3f} "
                          f"bal. acc. {s['balanced_accuracy']:.3f}", flush=True)
            if wandb:
                summ = {f"test/{r}/{k}": v for r, s in scored.items() for k, v in s.items()
                        if k in METRICS and v is not None}
                try:   # train-seg runs: add the unseen scores to the training run
                    hit = model in SEG and update_summary(WB_PROJECT, None, WB_GROUP,
                                                          f"{name}/pooled", summ)
                except Exception as e:   # W&B outage: fall back to a separate run
                    log.warning("W&B summary update failed (%s)", e)
                    hit = False
                if not hit:
                    log_run(WB_PROJECT, None, WB_GROUP, name, "unseen",
                            dict(model=model, seed=seed, train_set=train_set, description=note,
                                 **info), summ, tags=["wp5", train_set, model])
            n_run += 1
    return n_run


# ------------------------------------------------------------------ tables
def load_runs(results_dir):
    return [json.loads(p.read_text())
            for p in sorted(Path(results_dir).glob("runs/*/*/unseen.json"))]


def summary_frame(runs):
    """Team summary.csv: one row per model, seed, split, region and metric."""
    rows = []
    for r in runs:
        for region, s in r["test"].items():
            for metric in METRICS:
                v = s.get(metric)
                if v is None or (isinstance(v, float) and np.isnan(v)):
                    continue
                rows.append(dict(
                    package="wp5", model=r["model"], features="alphaearth_64",
                    split=f"{s['kind']}_{r['train_set']}", region=region, seed=r["seed"],
                    n_labels=r["n_labels"], metric=metric, value=round(float(v), 6),
                    commit=r["commit"], date=r["date"],
                    notes=("mangrove vs rest; " if metric == "balanced_accuracy" else "")
                          + f"argmax; {s['valid_px']} test px, {s['mangrove_px']} mangrove"))
    return pd.DataFrame(rows, columns=SUMMARY_COLS)


def errors_frame(runs):
    """Mean over seeds of error_rows, per split, region, model and class."""
    rows = []
    for r in runs:
        for region, s in r["test"].items():
            for e in error_rows(s["cm"], r["class_names"]):
                rows.append(dict(split=f"{s['kind']}_{r['train_set']}", region=region,
                                 model=r["model"], seed=r["seed"], **e))
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return (df.groupby(["split", "region", "model", "cls"], sort=False)
              .agg(seeds=("seed", "nunique"), label_px=("label_px", "mean"),
                   fp_px=("fp_px", "mean"), fp_rate=("fp_rate", "mean"),
                   fp_share=("fp_share", "mean"), fn_px=("fn_px", "mean"),
                   fn_share=("fn_share", "mean")).reset_index())


def _md(t):
    """DataFrame -> GitHub markdown table (no tabulate dependency). Index is the first column."""
    t = t.reset_index()
    cell = lambda v: "" if (isinstance(v, float) and np.isnan(v)) else (
        f"{v:.3f}" if isinstance(v, float) else str(v))
    lines = ["| " + " | ".join(map(str, t.columns)) + " |", "|" + "---|" * len(t.columns)]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in t.itertuples(index=False)]
    return "\n".join(lines)


def _pm(g):
    return f"{g.mean():.3f} ± {g.std(ddof=1):.3f}" if len(g) > 1 else f"{g.mean():.3f}"


def tables_md(summary, errors, unseen_order=None):
    """Markdown: per split, model x region mean ± std over seeds; then the error breakdown."""
    out = []
    order = [m for m in MODELS if m in set(summary.model)]
    for split in sorted(summary.split.unique(), key=lambda s: (not s.startswith("unseen"), s)):
        for metric in ("mangrove_iou", "balanced_accuracy"):
            d = summary[(summary.split == split) & (summary.metric == metric)]
            if d.empty:
                continue
            present = [m for m in order if m in set(d.model)]
            t = d.groupby(["model", "region"]).value.apply(_pm).unstack("region").reindex(present)
            cols = list(t.columns)
            if split.startswith("unseen") and unseen_order:
                cols = [c for c in unseen_order if c in cols] + [c for c in cols if c not in unseen_order]
            else:   # pooled: add the mean over regions, per seed first
                by_seed = d.groupby(["model", "seed"]).value.mean()
                t["mean of regions"] = by_seed.groupby("model").apply(_pm)
                cols = ["mean of regions"] + cols
            n = d.groupby("model").seed.nunique().reindex(present).astype(int)
            t.insert(0, "seeds", n)
            out.append(f"### {split}: {metric} (mean ± std over seeds)\n")
            out.append(_md(t[["seeds"] + cols].dropna(how="all")) + "\n")
    e = errors[errors.split.str.startswith("unseen")] if len(errors) else errors
    for (split, region), g in e.groupby(["split", "region"], sort=False):
        out.append(f"### {split}, {region}: what is confused with mangrove (mean over seeds)\n")
        out.append("fp_rate = share of the class's pixels predicted mangrove; fp_share = share of "
                   "all false mangrove; fn_share = share of missed mangrove predicted as the class.\n")
        for col in ("fp_rate", "fp_share", "fn_share"):
            t = g.pivot(index="model", columns="cls", values=col).reindex(order).dropna(how="all")
            px = g.groupby("cls").label_px.first()
            t = t[[c for c in px.sort_values(ascending=False).index if px[c] > 0 or col == "fn_share"]]
            out.append(f"**{col}**\n")
            out.append(_md(t) + "\n")
        lab = g.groupby("cls").label_px.first().sort_values(ascending=False)
        out.append("label pixels per class (seg models, all chips): "
                   + ", ".join(f"{c} {int(v):,}" for c, v in lab.items() if v > 0) + "\n")
    return "\n".join(out)


def summarize(results_dir, unseen_order=("baja_north", "qeshm", "nz_northland", "saloum")):
    runs = load_runs(results_dir)
    if not runs:
        raise SystemExit(f"no unseen.json under {results_dir}/runs")
    summary, errors = summary_frame(runs), errors_frame(runs)
    rd = Path(results_dir)
    summary.to_csv(rd / "summary.csv", index=False)
    errors.round(5).to_csv(rd / "errors.csv", index=False)
    (rd / "tables.md").write_text(tables_md(summary, errors, unseen_order), encoding="utf-8")
    print(f"{len(runs)} runs -> {rd / 'summary.csv'}, errors.csv, tables.md")
    return summary, errors


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="train and score every missing (model, seed)")
    r.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    r.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    r.add_argument("--train-set", choices=list(TRAIN_SETS), default="all11")
    r.add_argument("--chips", default=SHARED_CHIPS, help="training chips (shared extraction)")
    r.add_argument("--test-chips", default=str(HERE / "data" / "chips"))
    r.add_argument("--wandb", action="store_true")
    r.add_argument("--min-free-mb", type=int, default=8000,
                   help="wait until the shared GPU has this much free memory before a GPU run")
    r.add_argument("--limit-hours", type=float,
                   help="stop starting GPU runs once timing.csv holds this many GPU hours")
    r.add_argument("--n-test", type=int, default=500_000,
                   help="sklearn models: test pixels sampled per test set (kNN was run with "
                        "100000, brute-force cosine search being the slow step)")
    r.add_argument("--epochs", type=int)
    r.add_argument("--loader-workers", type=int)
    r.add_argument("--device")
    s = sub.add_parser("summarize", help="summary.csv, errors.csv and tables.md from the runs")
    for p in (r, s):
        p.add_argument("--results", default=str(HERE / "results"))
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")
    if a.cmd == "summarize":
        summarize(a.results)
        return
    over = {k: v for k, v in dict(epochs=a.epochs, workers=a.loader_workers,
                                  device=a.device).items() if v is not None}
    n = run_queue(a.chips, a.test_chips, a.results, a.models, a.seeds, a.train_set, a.wandb,
                  a.min_free_mb, a.limit_hours, n_test=a.n_test, **over)
    print(f"ran {n}; GPU hours logged so far: {gpu_hours(a.results):.2f}")


if __name__ == "__main__":
    main()
