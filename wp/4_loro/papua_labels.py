"""
Lead (leads/2026-12-17-papua-local-labels.md): do a few local labels fix Papua?

Papua is held out as in the main WP4 runs; n labelled Papua pixels are then added to the
10-region training pool. The protocol and weighting follow WP5's few-shot lead
(wp/5_unseen/fewshot.py, mode `pool_region`) so the two results compare.

For each seed and label draw:
  pool          30,000 pixels from each of the 10 other regions: the training pixels of
                `compare-pixel --holdout papua --seed N` (validation blocks excluded)
  label blocks  3 whole 0.1 degree blocks of Papua whose chips hold at least 1% mangrove and 1%
                coastal forest
  local labels  n pixels from those blocks' chips, nested in n, drawn two ways:
                  stratified       the same number from every class present (round-robin)
                  mangrove_forest  mangrove and coastal forest only, half each
  test          Papua pixels from chips outside the label blocks and at least BUFFER_KM from every
                label chip (centre to centre; chips are 1.28 km wide)
  weighting     the n local pixels together count as one training region: 30,000 / n each
Models
  logreg        sklearn LogisticRegression(max_iter=3000), warm-started from the n = 0 fit
  mlp_bn_do     per-pixel MLP 64-128-64-11 with BatchNorm and dropout 0.1, trained on sampled
                pixels (batches drawn in proportion to weight). A pixel-sampled stand-in for the
                chip-trained regularized MLP of the main table, not the same training run.
  knn           k = 5, cosine, as in the main runs; local pixels are simply added to the pool
                (kNN has no weights). Reference: it already works at n = 0.

Labels are the paper's global-product labels, so this measures agreement with the label source.

  python wp/4_loro/papua_labels.py run         # resumable; results/papua_labels/runs_s<seed>.csv
  python wp/4_loro/papua_labels.py summarize   # summary.csv, curve.csv, confusion.csv, tables.md
  python wp/4_loro/papua_labels.py wandb       # one W&B run per model holding the curve
"""
import argparse
import datetime
import os
import subprocess
import time
from pathlib import Path

CPU_CAP = int(os.environ.get("WP4_THREADS", 3))
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = str(CPU_CAP)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
NS = (30, 100, 300, 1000)
MODELS = ("logreg", "mlp_bn_do", "knn")
DRAW_TYPES = ("stratified", "mangrove_forest")
MANGROVE, FOREST, IGNORE, N_CLASSES = 1, 8, 255, 11
BUFFER_KM = 2.0
CM_AT = (0, 300)          # confusion matrices are kept for these n
SUMMARY_COLS = ["package", "model", "features", "split", "region", "seed", "n_labels", "metric",
                "value", "commit", "date", "notes"]
METRICS = ["mangrove_iou", "mangrove_precision", "mangrove_recall", "coastal_forest_iou",
           "balanced_accuracy"]


# ------------------------------------------------------------------ data
def pool_pixels(df, holdout, seed, n_per_region, val_frac=0.15):
    """compare-pixel's LORO training pixels for this holdout and seed."""
    from mangrove_embed import pixel
    tr = df[df.region != holdout]
    val = pixel.split_val_blocks(tr, val_frac, seed)
    Xs, Ys = [], []
    for g in sorted(tr.region.unique()):
        X, Y = pixel.sample_pixels(list(tr.path[(tr.region == g).values & ~val]), n_per_region, seed)
        Xs.append(X); Ys.append(Y)
    return np.concatenate(Xs), np.concatenate(Ys)


def chip_pixels(paths, n_total, rng):
    """~n_total valid pixels, proportional to each chip's valid count -> (X, y, chip index).
    n_total=None takes every valid pixel."""
    X, Y, C = [], [], []
    ys = [np.load(p)["y"].reshape(-1) for p in paths]
    valid = np.array([(y != IGNORE).sum() for y in ys], float)
    for ci, (p, y) in enumerate(zip(paths, ys)):
        ok = np.flatnonzero(y != IGNORE)
        if n_total is not None:
            k = min(int(round(n_total * valid[ci] / max(valid.sum(), 1))), len(ok))
            ok = rng.choice(ok, k, replace=False)
        if len(ok) == 0:
            continue
        x = np.load(p)["x"]
        X.append(x.reshape(x.shape[0], -1)[:, ok].T.astype(np.float32))
        Y.append(y[ok]); C.append(np.full(len(ok), ci))
    return np.concatenate(X), np.concatenate(Y), np.concatenate(C)


def label_blocks(g, n_blocks, rng, min_frac=0.01):
    """Pick n_blocks of the region's blocks whose chips hold >= min_frac mangrove and >= min_frac
    coastal forest. -> (boolean chip mask, block names)."""
    ok = []
    for b, d in g.groupby("block"):
        y = np.concatenate([np.load(p)["y"].ravel() for p in d.path])
        y = y[y != IGNORE]
        if len(y) and (y == MANGROVE).mean() >= min_frac and (y == FOREST).mean() >= min_frac:
            ok.append(b)
    if len(ok) < n_blocks:
        raise SystemExit(f"only {len(ok)} blocks hold both mangrove and coastal forest")
    pick = list(rng.choice(np.array(sorted(ok), dtype=object), n_blocks, replace=False))
    return g.block.isin(pick).values, pick


def chip_distance_km(g, a, b):
    """Centre-to-centre distances [len(a), len(b)] in km between chips a and chips b (masks)."""
    lat0 = np.deg2rad(g.lat.mean())
    x = g.lon.values * 111.32 * np.cos(lat0)
    y = g.lat.values * 110.57
    return np.hypot(x[a][:, None] - x[b][None, :], y[a][:, None] - y[b][None, :])


def split_chips(g, lab, buffer_km=BUFFER_KM):
    """Test chips: outside the label blocks and >= buffer_km from every label chip.
    -> (test mask, min label-to-test distance km, chips dropped by the buffer)."""
    d = chip_distance_km(g, ~lab, lab).min(1)
    test = ~lab
    test[np.flatnonzero(~lab)[d < buffer_km]] = False
    return test, float(d[d >= buffer_km].min()), int((d < buffer_km).sum())


def nested_order(y, classes, n_max, rng):
    """Indices of up to n_max pixels, class round-robin over `classes`, so that every prefix is
    as class-balanced as the supply allows. Classes absent from y are skipped."""
    queues = [list(rng.permutation(np.flatnonzero(y == c))) for c in classes]
    queues = [q for q in queues if q]
    out = []
    while queues and len(out) < n_max:
        for q in list(queues):
            out.append(q.pop())
            if not q:
                queues.remove(q)
            if len(out) == n_max:
                break
    return np.array(out, int)


# ------------------------------------------------------------------ models
class LogReg:
    def __init__(self, seed=0):
        from sklearn.linear_model import LogisticRegression
        self.m = LogisticRegression(max_iter=3000, warm_start=True)

    def fit(self, X, y, w=None, init=None):
        if init is not None and np.array_equal(np.unique(y), init.m.classes_):
            self.m.coef_, self.m.intercept_ = init.m.coef_.copy(), init.m.intercept_.copy()
            self.m.classes_ = init.m.classes_
        self.m.fit(X, y, sample_weight=w)
        return self

    def predict(self, X):
        return self.m.predict(X)


class RegMLP:
    """64 -> 128 -> 64 -> 11 with BatchNorm and dropout after each hidden layer. AdamW, one-cycle
    schedule, `epochs` passes over the pool; batches are drawn in proportion to the weights."""
    def __init__(self, seed=0, epochs=10, min_steps=300, batch=1024, lr=1e-3, dropout=0.1,
                 device="cpu"):
        import torch
        self.t, self.seed, self.epochs, self.min_steps = torch, seed, epochs, min_steps
        self.batch, self.lr, self.dropout, self.device = batch, lr, dropout, device

    def fit(self, X, y, w=None, init=None):
        t = self.t
        t.set_num_threads(CPU_CAP)
        t.manual_seed(self.seed)
        dev = self.device
        X = t.as_tensor(X, device=dev)
        Y = t.as_tensor(np.asarray(y, np.int64) - 1, device=dev)
        W = t.ones(len(Y)) if w is None else t.as_tensor(np.asarray(w, np.float32))
        nn = t.nn
        self.net = nn.Sequential(
            nn.Linear(X.shape[1], 128, bias=False), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(self.dropout),
            nn.Linear(128, 64, bias=False), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(self.dropout),
            nn.Linear(64, N_CLASSES)).to(dev)
        opt = t.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=0.01)
        n, b = len(Y), min(self.batch, len(Y))
        steps = max(self.min_steps, self.epochs * (n // b))
        sched = t.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr * 3, total_steps=steps)
        g = t.Generator().manual_seed(self.seed)
        idx = t.multinomial(W, steps * b, replacement=True, generator=g).view(steps, b).to(dev)
        self.net.train()
        for s in range(steps):
            loss = nn.functional.cross_entropy(self.net(X[idx[s]]), Y[idx[s]])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step()
        return self

    def predict(self, X):
        t = self.t
        self.net.eval()
        out = []
        with t.no_grad():
            for i in range(0, len(X), 200_000):
                out.append(self.net(t.as_tensor(X[i:i + 200_000], device=self.device))
                           .argmax(1).cpu().numpy() + 1)
        return np.concatenate(out)


class KNNPool:
    """k = 5 cosine kNN against a fixed pool, with cheap re-prediction when a few extra training
    points are added: the pool neighbours of the test pixels are found once."""
    def __init__(self, Xp, yp, Xte, k=5):
        from sklearn.neighbors import KNeighborsClassifier
        self.k = k
        m = KNeighborsClassifier(n_neighbors=k, metric="cosine", n_jobs=1).fit(Xp, yp)
        d, i = m.kneighbors(Xte)
        self.d, self.lab = d, np.asarray(yp)[i]
        self.Xte = Xte / np.linalg.norm(Xte, axis=1, keepdims=True)

    def predict(self, rows=None, Xl=None, yl=None):
        """Majority vote over the k nearest of pool + (Xl, yl), for test rows `rows`; ties go to
        the lowest class id, as sklearn's predict does."""
        rows = np.arange(len(self.d)) if rows is None else rows
        d, lab = self.d[rows], self.lab[rows]
        if Xl is not None and len(Xl):
            dl = 1 - self.Xte[rows] @ (Xl / np.linalg.norm(Xl, axis=1, keepdims=True)).T
            d = np.concatenate([d, dl], 1)
            lab = np.concatenate([lab, np.broadcast_to(np.asarray(yl), dl.shape)], 1)
            top = np.argsort(d, 1, kind="stable")[:, :self.k]
            lab = np.take_along_axis(lab, top, 1)
        votes = np.zeros((len(rows), N_CLASSES + 1), np.int32)
        np.add.at(votes, (np.repeat(np.arange(len(rows)), self.k), lab.reshape(-1)), 1)
        return votes.argmax(1)


# ------------------------------------------------------------------ scores
def confusion(y, pred, n=N_CLASSES):
    """n x n counts, rows = label, columns = prediction; class ids 1..n."""
    y, pred = np.asarray(y, np.int64) - 1, np.asarray(pred, np.int64) - 1
    return np.bincount(y * n + pred, minlength=n * n).reshape(n, n)


def scores(cm):
    tp = np.diag(cm).astype(float)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    iou = tp / np.maximum(tp + fp + fn, 1)
    m, f = MANGROVE - 1, FOREST - 1
    neg = cm.sum() - cm[m].sum()
    rec = tp[m] / max(cm[m].sum(), 1)
    return dict(mangrove_iou=float(iou[m]), mangrove_precision=float(tp[m] / max(tp[m] + fp[m], 1)),
                mangrove_recall=float(rec), coastal_forest_iou=float(iou[f]),
                balanced_accuracy=float((rec + (neg - fp[m]) / max(neg, 1)) / 2),
                forest_called_mangrove=float(cm[f, m] / max(cm[f].sum(), 1)))


# ------------------------------------------------------------------ experiment
def run_seed(df, seed, holdout="papua", draws=5, ns=NS, models=MODELS, n_label_blocks=3,
             n_test=150_000, pool_per_region=30_000, buffer_km=BUFFER_KM, **mlp_kw):
    """-> (rows, confusion rows) for one seed."""
    g = df[df.region == holdout].reset_index(drop=True)
    Xp, yp = pool_pixels(df, holdout, seed, pool_per_region)
    Xall, yall, call = chip_pixels(list(g.path), n_test, np.random.default_rng(seed + 2))
    base, pred0 = {}, {}
    for m in models:
        if m == "knn":
            base[m] = KNNPool(Xp, yp, Xall)
            pred0[m] = base[m].predict()
        else:
            base[m] = (LogReg(seed) if m == "logreg" else RegMLP(seed, **mlp_kw)).fit(Xp, yp)
            pred0[m] = base[m].predict(Xall)
    rows, cms = [], []

    def add(m, kind, n, draw, y, pred, **meta):
        cm = confusion(y, pred)
        rows.append(dict(model=m, draw_type=kind, n=n, seed=seed, draw=draw, **meta,
                         **{k: round(v, 5) for k, v in scores(cm).items()}))
        if n in CM_AT:
            cms.append(dict(model=m, draw_type=kind, n=n, seed=seed, draw=draw, cm=cm))

    for draw in range(draws):
        rng = np.random.default_rng(1000 * seed + draw)
        lab, blocks = label_blocks(g, n_label_blocks, rng)
        test, min_km, dropped = split_chips(g, lab, buffer_km)
        te = np.flatnonzero(test[call])
        Xte, yte = Xall[te], yall[te]
        Xl, yl, _ = chip_pixels(list(g.path[lab]), None, rng)
        present = [c for c in range(1, N_CLASSES + 1) if (yl == c).any()]
        orders = dict(stratified=nested_order(yl, present, max(ns), rng),
                      mangrove_forest=nested_order(yl, [MANGROVE, FOREST], max(ns), rng))
        meta = dict(label_blocks=" ".join(blocks), label_chips=int(lab.sum()),
                    test_chips=int(test.sum()), buffer_dropped_chips=dropped,
                    min_label_test_km=round(min_km, 2), test_px=len(yte))
        for m in models:
            for kind in DRAW_TYPES:      # n = 0 is the same fit for both draw types
                add(m, kind, 0, draw, yte, pred0[m][te], local_mangrove=0, local_forest=0, **meta)
                for n in ns:
                    o = orders[kind][:n]
                    if len(o) < n:
                        continue
                    Xn, yn = Xl[o], yl[o]
                    if m == "knn":
                        pred = base[m].predict(te, Xn, yn)
                    else:
                        w = np.concatenate([np.ones(len(yp), np.float32),
                                            np.full(n, pool_per_region / n, np.float32)])
                        fit = LogReg(seed) if m == "logreg" else RegMLP(seed, **mlp_kw)
                        pred = fit.fit(np.concatenate([Xp, Xn]), np.concatenate([yp, yn]), w,
                                       init=base[m]).predict(Xte)
                    add(m, kind, n, draw, yte, pred, local_mangrove=int((yn == MANGROVE).sum()),
                        local_forest=int((yn == FOREST).sum()), **meta)
    return rows, cms


def run(chips_dir, out_dir, seeds=(0, 1, 2), **kw):
    from mangrove_embed import pixel
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pixel.load_index(chips_dir, 0.1)
    n = 0
    for seed in seeds:
        f = out_dir / f"runs_s{seed}.csv"
        if f.exists():
            continue
        t0 = time.time()
        rows, cms = run_seed(df, seed, **kw)
        np.savez_compressed(out_dir / f"confusion_s{seed}.npz", cm=np.stack([c["cm"] for c in cms]))
        pd.DataFrame([{k: v for k, v in c.items() if k != "cm"} for c in cms]).to_csv(
            out_dir / f"confusion_s{seed}_index.csv", index=False)
        pd.DataFrame(rows).to_csv(f, index=False)
        n += 1
        print(f"seed {seed}: {len(rows)} rows in {time.time() - t0:.0f}s", flush=True)
    return n


# ------------------------------------------------------------------ tables
def load(out_dir):
    files = sorted(Path(out_dir).glob("runs_s*.csv"))
    if not files:
        raise SystemExit(f"no results under {out_dir}")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def curve(df):
    """Per model, draw type and n: mean and std over all (seed, draw) repeats, plus the std of
    the per-seed means (seed instability with the label draw averaged out)."""
    keys = ["model", "draw_type", "n"]
    out = df.groupby(keys)[METRICS + ["forest_called_mangrove"]].mean()
    out["iou_std"] = df.groupby(keys).mangrove_iou.std()
    out["iou_min"] = df.groupby(keys).mangrove_iou.min()
    per_seed = df.groupby(keys + ["seed"]).mangrove_iou.mean()
    out["iou_std_seed_means"] = per_seed.groupby(keys).std()
    out["repeats"] = df.groupby(keys).size()
    return out.reset_index()


def summary_frame(df, commit, date, region="papua"):
    rows = []
    for (model, kind, n, seed), g in df.groupby(["model", "draw_type", "n", "seed"]):
        for metric in METRICS:
            rows.append(dict(package="wp4", model=model, features="alphaearth_64",
                             split=f"loro_local_{kind}", region=region, seed=seed, n_labels=n,
                             metric=metric, value=round(float(g[metric].mean()), 6), commit=commit,
                             date=date, notes=f"mean of {len(g)} label draws; n_labels = local "
                             "labelled pixels added to the 10-region pool, weighted as one region"))
    return pd.DataFrame(rows, columns=SUMMARY_COLS)


def confusion_frame(out_dir):
    """Row-normalized confusion (share of each true class), summed over seeds and draws, for the
    classes that matter here."""
    from mangrove_embed import CLASS_NAMES
    rows = []
    idx, cms = [], []
    for f in sorted(Path(out_dir).glob("confusion_s*_index.csv")):
        idx.append(pd.read_csv(f))
        cms.append(np.load(str(f).replace("_index.csv", ".npz"))["cm"])
    idx, cms = pd.concat(idx, ignore_index=True), np.concatenate(cms)
    for (model, kind, n), g in idx.groupby(["model", "draw_type", "n"]):
        cm = cms[g.index.values].sum(0)
        for i in range(N_CLASSES):
            if cm[i].sum() == 0:
                continue
            rows.append(dict(model=model, draw_type=kind, n=n, true=CLASS_NAMES[i],
                             pixels=int(cm[i].sum()),
                             **{f"pred_{CLASS_NAMES[j]}": cm[i, j] / cm[i].sum()
                                for j in range(N_CLASSES)}))
    return pd.DataFrame(rows)


def _md(df, fmt="{:.3f}"):
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else fmt.format(v))
    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns)
    return head + "\n" + "\n".join("| " + " | ".join(map(str, r)) + " |"
                                   for r in df.itertuples(index=False))


def tables_md(df, cf):
    c = curve(df)
    out = ["# Papua with local labels (generated by papua_labels.py; do not edit)\n",
           f"Split: label chips {df.label_chips.min()}-{df.label_chips.max()} per draw, test chips "
           f"{df.test_chips.min()}-{df.test_chips.max()}; nearest label-to-test chip centres "
           f"{df.min_label_test_km.min():.2f}-{df.min_label_test_km.max():.2f} km apart "
           f"(buffer {BUFFER_KM:g} km dropped {df.buffer_dropped_chips.min()}-"
           f"{df.buffer_dropped_chips.max()} chips per draw).\n"]
    for kind in DRAW_TYPES:
        g = c[c.draw_type == kind]
        cell = [f"{a:.3f} ± {b:.3f}" for a, b in zip(g.mangrove_iou, g.iou_std)]
        p = g.assign(cell=cell).pivot(index="model", columns="n", values="cell")
        out += [f"## Mangrove IoU vs n local labels, {kind} draw (mean ± std over seeds x draws)\n",
                _md(p.reindex([m for m in MODELS if m in p.index]).reset_index()), ""]
        cols = ["model", "n", "mangrove_precision", "mangrove_recall", "coastal_forest_iou",
                "forest_called_mangrove", "iou_min", "iou_std_seed_means", "repeats"]
        out += [f"### {kind}: precision, recall, coastal-forest IoU, worst repeat, seed spread\n",
                _md(g[cols]), ""]
    keep = ["mangrove", "coastal_forest", "water", "tidal_flat", "seasonal_water"]
    for n in sorted(cf.n.unique()):
        g = cf[(cf.n == n) & (cf.draw_type == "stratified") & cf.true.isin(keep[:2])]
        cols = ["model", "true", "pixels"] + [f"pred_{k}" for k in keep]
        t = g[cols].copy()
        t["pred_other"] = 1 - t[[f"pred_{k}" for k in keep]].sum(1)
        out += [f"## Confusion at n = {n} (stratified draw): share of each true class by "
                "predicted class, summed over seeds and draws\n", _md(t), ""]
    return "\n".join(out)


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=HERE).stdout.strip()
    except OSError:
        return ""


def summarize(out_dir):
    out_dir = Path(out_dir)
    df = load(out_dir)
    summary_frame(df, git_commit(), datetime.date.today().isoformat()).to_csv(
        out_dir / "summary.csv", index=False)
    curve(df).round(5).to_csv(out_dir / "curve.csv", index=False)
    cf = confusion_frame(out_dir)
    cf.round(5).to_csv(out_dir / "confusion.csv", index=False)
    (out_dir / "tables.md").write_text(tables_md(df, cf), encoding="utf-8")
    print((out_dir / "tables.md").read_text(encoding="utf-8"))


def log_wandb(out_dir):
    import wandb
    c = pd.read_csv(Path(out_dir) / "curve.csv")
    for model, g in c.groupby("model"):
        run = wandb.init(project="alphaearth-mangrove-paper", group="wp4", job_type="lead",
                         name=f"papua_local_labels/{model}",
                         tags=["wp4", "lead", "papua_local_labels", model],
                         notes="WP4 lead: Papua held out, then n local labelled pixels (stratified "
                               "or mangrove + coastal forest only) added to the 10-region pool, "
                               "weighted as one region; 3 seeds x 5 label draws; test on Papua "
                               "chips at least 2 km from the label chips",
                         config=dict(model=model, ns=sorted(g.n.unique().tolist()),
                                     repeats=int(g.repeats.max())), reinit="finish_previous")
        run.log({"curve": wandb.Table(dataframe=g.round(4))})
        run.summary.update({f"{r.draw_type}/n{r.n}/mangrove_iou": r.mangrove_iou
                            for r in g.itertuples()})
        run.finish()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("cmd", choices=["run", "summarize", "wandb"])
    ap.add_argument("--config", default=str(HERE / "config.yaml"))
    ap.add_argument("--out", default=str(HERE / "results" / "papua_labels"))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        if os.name == "nt":
            import ctypes
            k = ctypes.windll.kernel32
            k.SetPriorityClass(k.GetCurrentProcess(), 0x00004000)   # below normal
        from mangrove_embed import config
        cfg = config.load(a.config)
        run(f"{cfg.data_dir}/chips", a.out, a.seeds, draws=a.draws, models=tuple(a.models))
    elif a.cmd == "summarize":
        summarize(a.out)
    else:
        log_wandb(a.out)


if __name__ == "__main__":
    main()
