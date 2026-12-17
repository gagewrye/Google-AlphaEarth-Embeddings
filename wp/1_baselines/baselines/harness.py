"""
WP1 pipeline: pools -> features -> probes -> summary. Every stage is resumable.

    python -m baselines.harness pools  --kind chips|points [--seeds 0 1 2]
    python -m baselines.harness feats  --kind chips|points --features aef xy ... [--seeds ...]
    python -m baselines.harness probe  --kind chips|points --features aef xy ... [--wandb]
    python -m baselines.harness summarize

Files (under wp/1_baselines):
  data/pools/<kind>/index/<region>_s<seed>.npz        pixel pools (see pools.py)
  data/pools/<kind>/<feature>/<region>_s<seed>.npz    features of those pixels, float16
  results/runs/<split>__<feature>__s<seed>.csv        one job's rows (summary.csv columns)
  results/summary.csv                                 all jobs, rebuilt by `summarize`
"""
import argparse
import datetime
import logging
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import DATA, RESULTS, ROOT, SHARED_DATA, SUMMARY_COLUMNS
from . import features as F
from . import pools as P
from . import probes as M

log = logging.getLogger(__name__)
SPLIT = {"chips": "loro_chips", "points": "loro_points"}
SHOTS = {1: 100, 10: 50}           # labels per class -> random draws per fold and seed
DESCRIPTION = ("WP1 baseline probe: LORO over regions, {features} features, {split}, seed {seed}; "
               "kNN (k=1,3, L2) and least-squares linear probe at 1, 10 and max labels per class, "
               "logreg and MLP at max")


def commit_hash():
    try:
        h = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True,
                           capture_output=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "wp/1_baselines/baselines"],
                               cwd=ROOT.parents[1], text=True, capture_output=True).stdout.strip()
        return h + ("+dirty" if dirty else "")
    except Exception:
        return ""


def regions_available(kind, shared=SHARED_DATA):
    if kind == "chips":
        return sorted(p.parent.name for p in (Path(shared) / "chips").glob("*/index.csv"))
    return sorted(p.name[:-len("_labeled.parquet")]
                  for p in (Path(shared) / "processed").glob("*_labeled.parquet"))


def pool_path(kind, what, region, seed, own=DATA):
    return Path(own) / "pools" / kind / what / f"{region}_s{seed}.npz"


# ------------------------------------------------------------------ stages 1 and 2
def build_pools(kind, seeds, regions=None, own=DATA, shared=SHARED_DATA, **kw):
    for region in regions or regions_available(kind, shared):
        for seed in seeds:
            path = pool_path(kind, "index", region, seed, own)
            if path.exists():
                continue
            if kind == "chips":
                pool, _ = P.build_chip_pool(Path(shared) / "chips", region, seed, **kw)
            else:
                pool = P.build_point_pool(Path(shared) / "processed", region, seed)
            P.save_pool(path, pool)
            log.info("pool %s %s s%d: %s", kind, region, seed,
                     {s: len(d["y"]) for s, d in pool.items()})


def extract_features(kind, names, seeds, regions=None, own=DATA, shared=SHARED_DATA,
                     device="cpu"):
    for name in names:
        for region in regions or regions_available(kind, shared):
            index = P.read_chip_index(Path(shared) / "chips", region) if kind == "chips" else None
            for seed in seeds:
                path = pool_path(kind, name, region, seed, own)
                if path.exists():
                    continue
                pool = P.load_pool(pool_path(kind, "index", region, seed, own))
                t0 = time.time()
                if kind == "chips":
                    X = F.chip_features(name, region, pool, index, own, shared, device)
                else:
                    X = F.point_features(name, region, pool, own, shared, device)
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".tmp.npz")
                np.savez(tmp, **{s: np.clip(x, -6e4, 6e4).astype(np.float16) for s, x in X.items()})
                tmp.replace(path)
                log.info("feats %s %s %s s%d: %s, %.0f s, %.4f missing", kind, name, region, seed,
                         X["test"].shape, time.time() - t0, float(np.isnan(X["test"]).mean()))


# ------------------------------------------------------------------ stage 3
def load_split(kind, name, seed, regions, split, own=DATA):
    """(X float32, y) of one split concatenated over regions, read from disk on demand so only
    the current fold is in memory."""
    ys = [P.load_pool(pool_path(kind, "index", r, seed, own))[split]["y"].astype(int)
          for r in regions]
    first = np.load(pool_path(kind, name, regions[0], seed, own))[split]
    X = np.empty((sum(len(y) for y in ys), first.shape[1]), np.float32)
    lo = 0
    for r, y in zip(regions, ys):
        X[lo:lo + len(y)] = first if r == regions[0] else np.load(
            pool_path(kind, name, r, seed, own))[split]
        lo += len(y)
    return X, np.concatenate(ys)


def _rows(model, n_labels, region, metrics, notes=""):
    return [dict(model=model, region=region, n_labels=n_labels, metric=k, value=v, notes=notes)
            for k, v in metrics.items()]


def probe_fold(Xtr, ytr, Xva, yva, Xte, yte, region, seed, scale=True, device="cpu",
               models=("knn", "linear", "logreg", "mlp"), shots=SHOTS):
    """All probes for one held-out region. Returns a list of row dicts."""
    mu, sd = M.fit_scaler(Xtr)
    Xtr, Xva, Xte = (M.apply_scaler(x, mu, sd, scale) for x in (Xtr, Xva, Xte))
    rows = []
    vt, tt = yva == M.MANGROVE, yte == M.MANGROVE
    if "knn" in models:
        for k, pred in M.knn_predict(Xtr, ytr, Xte, (1, 3), device).items():
            rows += _rows(f"knn{k}", "max", region, M.class_metrics(yte, pred))
    if "linear" in models:
        rows += _rows("linear", "max", region,
                      M.class_metrics(yte, M.linear_predict(Xtr, ytr, Xte, device)))
    for name in ("logreg", "mlp"):
        if name not in models:
            continue
        if name == "logreg":
            W, b, classes = M.logreg_fit(Xtr, ytr, device=device, seed=seed)
            pv, pt = M.affine_proba(W, b, Xva, device), M.affine_proba(W, b, Xte, device)
        else:
            net, classes = M.mlp_fit(Xtr, ytr, Xva, yva, seed=seed, device=device)
            pv, pt = M.mlp_proba(net, Xva, device), M.mlp_proba(net, Xte, device)
        m = M.class_metrics(yte, classes[pt.argmax(1)])
        if M.MANGROVE in classes and vt.any():
            j = list(classes).index(M.MANGROVE)
            m["mangrove_iou_tuned"], thr = M.tuned_iou(vt, pv[:, j], tt, pt[:, j])
        rows += _rows(name, "max", region, m)
    for n, trials in shots.items():
        acc = {}
        for t in range(trials):
            rng = np.random.default_rng([seed, P.zlib.crc32(region.encode()), n, t])
            i = M.few_shot_index(ytr, n, rng)
            if "knn" in models:
                for k, pred in M.knn_predict(Xtr[i], ytr[i], Xte, (1, 3), device).items():
                    acc.setdefault(f"knn{k}", []).append(M.class_metrics(yte, pred))
            if "linear" in models:
                acc.setdefault("linear", []).append(
                    M.class_metrics(yte, M.linear_predict(Xtr[i], ytr[i], Xte, device)))
        for model, ms in acc.items():
            df = pd.DataFrame(ms)
            for k in df.columns:
                rows.append(dict(model=model, region=region, n_labels=n, metric=k,
                                 value=float(df[k].mean()),
                                 notes=f"mean of {trials} draws; draw sd {df[k].std():.4f}"))
    return rows


def run_job(kind, name, seed, regions=None, own=DATA, shared=SHARED_DATA, out=RESULTS,
            device="cpu", wandb=False, models=("knn", "linear", "logreg", "mlp"), shots=SHOTS,
            holdouts=None):
    regions = regions or regions_available(kind, shared)
    rows, t0 = [], time.time()
    for h in holdouts or regions:
        tr = [r for r in regions if r != h]
        Xtr, ytr = load_split(kind, name, seed, tr, "train", own)
        Xva, yva = load_split(kind, name, seed, tr, "val", own)
        Xte, yte = load_split(kind, name, seed, [h], "test", own)
        fold = probe_fold(Xtr, ytr, Xva, yva, Xte, yte, h, seed, F.SCALE.get(name, True), device,
                          models, shots)
        rows += fold
        iou = {(r["model"], r["n_labels"]): r["value"] for r in fold if r["metric"] == "mangrove_iou"}
        log.info("%s %s s%d holdout %s (train %d, test %d, %.0f s): %s", kind, name, seed, h,
                 len(ytr), len(yte), time.time() - t0,
                 " ".join(f"{m}@{n}={v:.3f}" for (m, n), v in iou.items()))
    df = pd.DataFrame(rows)
    df["package"], df["features"], df["split"], df["seed"] = "wp1", name, SPLIT[kind], seed
    df["commit"], df["date"] = commit_hash(), datetime.date.today().isoformat()
    df = df[SUMMARY_COLUMNS]
    path = Path(out) / "runs" / f"{SPLIT[kind]}__{name}__s{seed}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    if wandb:
        log_wandb_safe(path, own)
    return df


def run_ridge_job(kind, name, seed, regions=None, own=DATA, shared=SHARED_DATA, out=RESULTS,
                  device="cpu", wandb=False, shots=SHOTS):
    """Regularised linear probe (probes.ridge_predict) at 1 and 10 labels per class, on the
    same random draws as the least-squares probe in run_job. Kept as its own job so finished
    jobs are not rerun; rows go to results/runs/<split>_ridge__<feature>__s<seed>.csv."""
    regions = regions or regions_available(kind, shared)
    rows, t0 = [], time.time()
    for h in regions:
        tr = [r for r in regions if r != h]
        Xtr, ytr = load_split(kind, name, seed, tr, "train", own)
        Xte, yte = load_split(kind, name, seed, [h], "test", own)
        mu, sd = M.fit_scaler(Xtr)
        scale = F.SCALE.get(name, True)
        Xte = M.apply_scaler(Xte, mu, sd, scale)
        for n, trials in shots.items():
            ms, cs = [], []
            for t in range(trials):
                rng = np.random.default_rng([seed, P.zlib.crc32(h.encode()), n, t])
                i = np.sort(M.few_shot_index(ytr, n, rng))
                pred, c = M.ridge_predict(M.apply_scaler(Xtr[i], mu, sd, scale), ytr[i], Xte,
                                          device)
                ms.append(M.class_metrics(yte, pred)); cs.append(c)
            df = pd.DataFrame(ms)
            for k in df.columns:
                rows.append(dict(model="ridge", region=h, n_labels=n, metric=k,
                                 value=float(df[k].mean()),
                                 notes=f"mean of {trials} draws; draw sd {df[k].std():.4f}; "
                                       f"median c {np.median(cs):g}"))
        log.info("ridge %s %s s%d holdout %s (%.0f s): %s", kind, name, seed, h, time.time() - t0,
                 " ".join(f"@{r['n_labels']}={r['value']:.3f}" for r in rows[-6:]
                          if r["metric"] == "mangrove_iou"))
    df = pd.DataFrame(rows)
    df["package"], df["features"], df["split"], df["seed"] = "wp1", name, SPLIT[kind], seed
    df["commit"], df["date"] = commit_hash(), datetime.date.today().isoformat()
    path = Path(out) / "runs" / f"{SPLIT[kind]}_ridge__{name}__s{seed}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df[SUMMARY_COLUMNS].to_csv(path, index=False)
    if wandb:
        log_wandb_safe(path, own)
    return df[SUMMARY_COLUMNS]


def log_wandb_safe(csv_path, own=DATA, tries=3):
    """Log one job's csv to W&B. A W&B outage must not lose a finished job: failures are
    retried, then left for `python -m baselines.harness wandb` to backfill. A marker under
    data/wandb_logged records what has been logged."""
    csv_path = Path(csv_path)
    mark = Path(own) / "wandb_logged" / (csv_path.stem + ".ok")
    if mark.exists():
        return True
    df = pd.read_csv(csv_path, dtype={"n_labels": str})
    split, name, seed = csv_path.stem.split("__")          # split may carry a _ridge suffix
    for k in range(tries):
        try:
            log_wandb(df, name, split, int(seed[1:]),
                      dict(regions=sorted(df.region.unique()), dim=F.DIMS.get(name),
                           scaled=F.SCALE.get(name, True), commit=str(df.commit.iloc[0])))
            mark.parent.mkdir(parents=True, exist_ok=True)
            mark.write_text(datetime.datetime.now().isoformat())
            return True
        except Exception as e:
            log.warning("wandb logging of %s failed (%d/%d): %s", csv_path.name, k + 1, tries,
                        str(e)[:200])
            time.sleep(30 * (k + 1))
    return False


def log_wandb(df, name, split, seed, config):
    import wandb as wb
    desc = DESCRIPTION.format(features=name, split=split, seed=seed)
    run = wb.init(project="alphaearth-mangrove-paper", group="wp1", job_type=split,
                  name=f"wp1/{split}/{name}/s{seed}", notes=desc, reinit="finish_previous",
                  config=dict(config, features=name, split=split, seed=seed, description=desc),
                  tags=["wp1", name, split])
    mean = df.groupby(["model", "n_labels", "metric"]).value.mean()
    run.summary.update({f"{m}@{n}/{k}": float(v) for (m, n, k), v in mean.items()})
    run.summary.update({f"{r.model}@{r.n_labels}/{r.region}/{r.metric}": float(r.value)
                        for r in df.itertuples()})
    run.finish()


# ------------------------------------------------------------------ stage 4
def summarize(out=RESULTS):
    files = sorted((Path(out) / "runs").glob("*.csv"))
    df = pd.concat([pd.read_csv(f, keep_default_na=False, na_values=[""], dtype={"n_labels": str})
                    for f in files], ignore_index=True)[SUMMARY_COLUMNS]
    df.to_csv(Path(out) / "summary.csv", index=False)
    log.info("summary.csv: %d rows from %d runs", len(df), len(files))
    return df


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["pools", "feats", "probe", "ridge", "summarize", "wandb"])
    ap.add_argument("--kind", choices=["chips", "points"], default="chips")
    ap.add_argument("--features", nargs="*")
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--regions", nargs="*")
    ap.add_argument("--device")
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--force", action="store_true", help="probe: rerun jobs that have a csv")
    a = ap.parse_args(argv)
    from .limits import apply
    apply()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")
    import torch
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    default = F.CHIP_FEATURES if a.kind == "chips" else F.POINT_FEATURES
    if a.stage == "pools":
        build_pools(a.kind, a.seeds, a.regions)
    elif a.stage == "feats":
        extract_features(a.kind, a.features or default, a.seeds, a.regions, device=device)
    elif a.stage == "probe":
        for name in a.features or default:
            for seed in a.seeds:
                path = RESULTS / "runs" / f"{SPLIT[a.kind]}__{name}__s{seed}.csv"
                if path.exists() and not a.force:
                    continue
                run_job(a.kind, name, seed, a.regions, device=device, wandb=a.wandb)
    elif a.stage == "ridge":
        for name in a.features or default:
            for seed in a.seeds:
                path = RESULTS / "runs" / f"{SPLIT[a.kind]}_ridge__{name}__s{seed}.csv"
                if path.exists() and not a.force:
                    continue
                run_ridge_job(a.kind, name, seed, a.regions, device=device, wandb=a.wandb)
    elif a.stage == "wandb":                       # backfill jobs whose W&B logging failed
        todo = [f for f in sorted((RESULTS / "runs").glob("loro_*__s*.csv"))
                if "_fcn__" not in f.name]
        print(sum(log_wandb_safe(f) for f in todo), "of", len(todo), "probe jobs are in W&B")
    else:
        summarize()


if __name__ == "__main__":
    main()
