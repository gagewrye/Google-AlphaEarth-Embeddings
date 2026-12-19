"""
Lead (leads/2026-12-16-local-labels.md): how many local labelled pixels repair transfer to an
unseen region?

For each unseen region, seed and block draw:
  label blocks  3 whole 0.1 degree blocks of the region that hold both mangrove and other classes
  local labels  k pixels drawn uniformly from the valid pixels of those blocks' chips; nested in k
  test          a uniform sample of valid pixels from every other block of the region
  pool          30,000 pixels per training region from the main runs' training chips (same split
                and seed as wp/5_unseen/unseen.py), so k = 0 is the main table's protocol
Modes
  zero_shot      pool only (k = 0)
  pool_w1        pool + local labels, every pixel weight 1
  pool_region    pool + local labels, local pixels weighted so that together they count as one
                 training region (pool_per_region / k each)
  local_only     the k local labels alone
Models
  logreg         sklearn LogisticRegression(max_iter=3000), as in the main runs; pool fits are
                 warm-started from the zero-shot solution (same convex optimum, less time)
  mlp_h128-64    per-pixel MLP 64-128-64-11, cross-entropy, AdamW; a pixel-sampled
                 re-implementation, not the chip-trained train-seg model of the main table
`within` gives the other end of the curve: 5-fold block cross-validation inside the region.

Labels are the paper's global-product labels: this measures agreement with the label source.

  python wp/5_unseen/fewshot.py run        # resumable; results/fewshot/<region>_s<seed>.csv
  python wp/5_unseen/fewshot.py within     # results/fewshot/within.csv
  python wp/5_unseen/fewshot.py summarize  # results/fewshot_summary.csv, fewshot_tables.md
"""
import argparse
import importlib.util
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _unseen():
    if "wp5_unseen" not in sys.modules:
        spec = importlib.util.spec_from_file_location("wp5_unseen", HERE / "unseen.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    return sys.modules["wp5_unseen"]


u = _unseen()   # first: it caps the thread count before numpy loads

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

KS = (10, 30, 100, 300, 1000, 3000)
MODELS = ("logreg", "mlp_h128-64")
MODES = ("zero_shot", "pool_w1", "pool_region", "local_only")
MANGROVE = 1


# ------------------------------------------------------------------ data
def label_blocks(df, n_blocks, rng, block_deg=0.1, min_frac=0.01):
    """Pick n_blocks spatial blocks whose chips hold at least min_frac mangrove and min_frac
    non-mangrove valid pixels. Returns (boolean chip mask of the label blocks, block names)."""
    from mangrove_embed.seg.train import add_blocks
    d = add_blocks(df, block_deg)
    ok = []
    for b, g in d.groupby("block"):
        y = np.concatenate([np.load(p)["y"].ravel() for p in g.path])
        y = y[y != 255]
        f = (y == MANGROVE).mean() if len(y) else 0.0
        if min_frac <= f <= 1 - min_frac:
            ok.append(b)
    if len(ok) < n_blocks:
        raise SystemExit(f"only {len(ok)} blocks hold both mangrove and other classes")
    pick = list(rng.choice(np.array(sorted(ok), dtype=object), n_blocks, replace=False))
    return d.block.isin(pick).values, pick


def all_pixels(paths):
    """Every valid pixel of these chips -> (X float32 [n, 64], y uint8 [n])."""
    X, Y = [], []
    for p in paths:
        d = np.load(p)
        y = d["y"].reshape(-1)
        ok = y != 255
        X.append(d["x"].reshape(d["x"].shape[0], -1)[:, ok].T.astype(np.float32))
        Y.append(y[ok])
    return np.concatenate(X), np.concatenate(Y)


def local_order(n, k_max, rng):
    """Indices of the k_max local pixels, in the order they are added (nested in k)."""
    return rng.permutation(n)[:min(k_max, n)]


def weights(n_pool, k, mode, pool_per_region):
    """Per-pixel weights for [pool, local]."""
    w_local = 1.0 if mode == "pool_w1" else pool_per_region / k
    return np.concatenate([np.ones(n_pool, np.float32), np.full(k, w_local, np.float32)])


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


class TorchMLP:
    """64 -> 128 -> 64 -> 11 per-pixel MLP. Inputs are scaled by 8 (unit-length 64-d embeddings
    have per-band variance ~1/64). Fixed schedule, no validation: `epochs` passes, at least
    `min_steps` updates."""
    def __init__(self, seed=0, epochs=20, min_steps=300, batch=1024, lr=1e-3, device=None):
        import torch
        self.t, self.seed, self.epochs, self.min_steps = torch, seed, epochs, min_steps
        self.batch, self.lr = batch, lr
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    def fit(self, X, y, w=None, init=None):
        t = self.t
        t.manual_seed(self.seed)
        dev = self.device
        X = t.as_tensor(X, device=dev) * 8.0
        Y = t.as_tensor(np.asarray(y, np.int64) - 1, device=dev)
        W = t.ones(len(Y), device=dev) if w is None else t.as_tensor(w, device=dev)
        self.net = t.nn.Sequential(t.nn.Linear(X.shape[1], 128), t.nn.ReLU(), t.nn.Linear(128, 64),
                                   t.nn.ReLU(), t.nn.Linear(64, 11)).to(dev)
        opt = t.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=0.01)
        n, b = len(Y), min(self.batch, len(Y))
        steps = max(self.min_steps, self.epochs * (n // b))
        sched = t.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr * 3, total_steps=steps)
        g = t.Generator(device=dev).manual_seed(self.seed)
        perm, i = t.randperm(n, device=dev, generator=g), 0
        for _ in range(steps):
            if i + b > n:
                perm, i = t.randperm(n, device=dev, generator=g), 0
            idx = perm[i:i + b]; i += b
            loss = (t.nn.functional.cross_entropy(self.net(X[idx]), Y[idx], reduction="none")
                    * W[idx]).sum() / W[idx].sum()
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
                out.append(self.net(t.as_tensor(X[i:i + 200_000], device=self.device) * 8.0)
                           .argmax(1).cpu().numpy() + 1)
        return np.concatenate(out)


def make(model, seed, **kw):
    return LogReg(seed) if model == "logreg" else TorchMLP(seed, **kw)


def _row(y, pred, **meta):
    s = u.scores(u.confusion(y, pred))
    return dict(**meta, **{k: (round(v, 5) if isinstance(v, float) else v) for k, v in s.items()})


# ------------------------------------------------------------------ experiment
def pool_pixels(chips_dir, seed, n_per_region):
    """The main runs' training pixels for this seed: n_per_region from each training region."""
    from mangrove_embed import pixel
    from mangrove_embed.seg.train import load_index
    df = load_index(chips_dir)
    train, _, _ = u.pooled_split(df, seed)
    Xs, Ys = [], []
    for g in sorted(df.region.unique()):
        X, Y = pixel.sample_pixels(list(df.path[train & (df.region == g).values]), n_per_region, seed)
        Xs.append(X); Ys.append(Y)
    return np.concatenate(Xs), np.concatenate(Ys)


def run_region(g, Xp, yp, seed, draws, ks, models, n_label_blocks, n_test, pool_per_region, **mlp_kw):
    """All rows for one region and seed. g: that region's chip index."""
    from mangrove_embed import pixel
    rows = []
    base = {m: make(m, seed, **mlp_kw).fit(Xp, yp) for m in models}
    for draw in range(draws):
        rng = np.random.default_rng(1000 * seed + draw)
        lab, blocks = label_blocks(g, n_label_blocks, rng)
        Xl, yl = all_pixels(list(g.path[lab]))
        order = local_order(len(yl), max(ks), rng)
        Xte, yte = pixel.sample_pixels(list(g.path[~lab]), n_test, seed + 2)
        meta = dict(seed=seed, draw=draw, label_blocks=" ".join(blocks), test_px=len(yte))
        for m in models:
            rows.append(_row(yte, base[m].predict(Xte), model=m, mode="zero_shot", k=0,
                             local_mangrove=0, **meta))
            for k in ks:
                if k > len(order):
                    continue
                Xk, yk = Xl[order[:k]], yl[order[:k]]
                nm = int((yk == MANGROVE).sum())
                for mode in ("pool_w1", "pool_region"):
                    w = weights(len(yp), k, mode, pool_per_region)
                    fit = make(m, seed, **mlp_kw).fit(np.concatenate([Xp, Xk]),
                                                      np.concatenate([yp, yk]), w, init=base[m])
                    rows.append(_row(yte, fit.predict(Xte), model=m, mode=mode, k=k,
                                     local_mangrove=nm, **meta))
                if len(np.unique(yk)) > 1:
                    fit = make(m, seed, **mlp_kw).fit(Xk, yk)
                    rows.append(_row(yte, fit.predict(Xte), model=m, mode="local_only", k=k,
                                     local_mangrove=nm, **meta))
    return rows


def run(chips_dir, test_chips, out_dir, seeds=(0, 1, 2), draws=3, ks=KS, models=MODELS,
        regions=None, n_label_blocks=3, n_test=200_000, pool_per_region=30_000, **mlp_kw):
    from mangrove_embed.seg.train import load_index
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    te = load_index(test_chips, regions)
    n = 0
    for seed in seeds:
        todo = [r for r in sorted(te.region.unique()) if not (out_dir / f"{r}_s{seed}.csv").exists()]
        if not todo:
            continue
        Xp, yp = pool_pixels(chips_dir, seed, pool_per_region)
        for r in todo:
            t0 = time.time()
            rows = run_region(te[te.region == r].reset_index(drop=True), Xp, yp, seed, draws, ks,
                              models, n_label_blocks, n_test, pool_per_region, **mlp_kw)
            df = pd.DataFrame(rows)
            df.insert(0, "region", r)
            df.to_csv(out_dir / f"{r}_s{seed}.csv", index=False)
            n += 1
            print(f"{r} s{seed}: {len(df)} rows in {time.time() - t0:.0f}s", flush=True)
    return n


def within(test_chips, out_csv, seeds=(0, 1, 2), k=5, models=MODELS, n_train=30_000,
           n_test=200_000, **mlp_kw):
    """5-fold block cross-validation inside each region: the far end of the curve."""
    from mangrove_embed import pixel
    from mangrove_embed.seg.train import add_blocks, load_index
    rows = []
    for region, g in load_index(test_chips).groupby("region"):
        g = g.reset_index(drop=True)
        blocks = add_blocks(g, 0.1).block.values
        for seed in seeds:
            uniq = np.array(sorted(set(blocks)), dtype=object)
            np.random.default_rng(seed).shuffle(uniq)
            fold = np.array([{b: i % k for i, b in enumerate(uniq)}[b] for b in blocks])
            for m in models:
                cm = np.zeros((11, 11), np.int64)
                for f in range(k):
                    if not (fold == f).any() or (fold == f).all():
                        continue
                    Xtr, ytr = pixel.sample_pixels(list(g.path[fold != f]), n_train, seed)
                    Xte, yte = pixel.sample_pixels(list(g.path[fold == f]), n_test // k, seed + 2)
                    cm += u.confusion(yte, make(m, seed, **mlp_kw).fit(Xtr, ytr).predict(Xte))
                s = u.scores(cm)
                rows.append(dict(region=region, model=m, seed=seed, folds=k, n_train=n_train,
                                 **{c: round(v, 5) if isinstance(v, float) else v
                                    for c, v in s.items()}))
                print(rows[-1], flush=True)
    out = pd.DataFrame(rows)
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False)
    return out


# ------------------------------------------------------------------ tables
def load(out_dir):
    files = [f for f in sorted(Path(out_dir).glob("*_s*.csv"))]
    if not files:
        raise SystemExit(f"no results under {out_dir}")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def curve(df, metric="mangrove_iou"):
    """Mean and std over (seed, draw) repeats per region, model, mode and k."""
    return (df.groupby(["region", "model", "mode", "k"])[metric]
              .agg(mean="mean", std="std", n="count").reset_index())


def summary_frame(df, commit, date, within_df=None):
    """Team summary.csv columns: one row per model, seed, split, region and metric; draws are
    averaged within a seed and n_labels is k (local labels)."""
    rows = []
    for (region, model, mode, k, seed), g in df.groupby(["region", "model", "mode", "k", "seed"]):
        for metric in ("mangrove_iou", "balanced_accuracy"):
            rows.append(dict(package="wp5", model=model, features="alphaearth_64",
                             split=f"fewshot_{mode}", region=region, seed=seed, n_labels=k,
                             metric=metric, value=round(float(g[metric].mean()), 6), commit=commit,
                             date=date, notes=f"mean of {len(g)} block draws; n_labels = local "
                             "labelled pixels; test = blocks without local labels"))
    if within_df is not None:
        for r in within_df.itertuples():
            for metric in ("mangrove_iou", "balanced_accuracy"):
                rows.append(dict(package="wp5", model=r.model, features="alphaearth_64",
                                 split="fewshot_within_region", region=r.region, seed=r.seed,
                                 n_labels=r.n_train, metric=metric,
                                 value=round(float(getattr(r, metric)), 6), commit=commit, date=date,
                                 notes=f"{r.folds}-fold block CV inside the region"))
    return pd.DataFrame(rows, columns=u.SUMMARY_COLS)


def tables_md(df, within_df=None, order=("baja_north", "qeshm", "nz_northland", "saloum")):
    c = curve(df)
    out = []
    for model in [m for m in MODELS if m in set(c.model)]:
        for region in [r for r in order if r in set(c.region)] + sorted(set(c.region) - set(order)):
            g = c[(c.model == model) & (c.region == region)]
            if g.empty:
                continue
            z = g[g["mode"] == "zero_shot"]
            head = f"### {region}, {model}: mangrove IoU vs local labels k"
            ends = f"zero-shot {z['mean'].iloc[0]:.3f} ± {z['std'].iloc[0]:.3f}"
            if within_df is not None:
                w = within_df[(within_df.model == model) & (within_df.region == region)]
                if len(w):
                    ends += f"; within-region {w.mangrove_iou.mean():.3f}"
            t = g[g["mode"] != "zero_shot"].copy()
            t["cell"] = [f"{a:.3f} ± {b:.3f}" if b == b else f"{a:.3f}" for a, b in zip(t["mean"], t["std"])]
            p = t.pivot(index="mode", columns="k", values="cell").reindex(
                [m for m in MODES[1:] if m in set(t["mode"])]).fillna("")
            out += [head + "\n", f"Ends: {ends}. Mean ± std over {int(g.n.max())} repeats "
                    "(seeds × block draws).\n", u._md(p) + "\n"]
    return "\n".join(out)


def summarize(results_dir):
    rd = Path(results_dir)
    df = load(rd / "fewshot")
    wp = rd / "fewshot" / "within.csv"
    w = pd.read_csv(wp) if wp.exists() else None
    import datetime
    summary_frame(df, u.git_commit(), datetime.date.today().isoformat(), w).to_csv(
        rd / "fewshot_summary.csv", index=False)
    curve(df).round(5).to_csv(rd / "fewshot_curve.csv", index=False)
    (rd / "fewshot_tables.md").write_text(tables_md(df, w), encoding="utf-8")
    print(f"{len(df)} rows -> {rd / 'fewshot_summary.csv'}, fewshot_curve.csv, fewshot_tables.md")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("cmd", choices=["run", "within", "summarize"])
    ap.add_argument("--chips", default=u.SHARED_CHIPS)
    ap.add_argument("--test-chips", default=str(HERE / "data" / "chips"))
    ap.add_argument("--results", default=str(HERE / "results"))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    ap.add_argument("--regions", nargs="*")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        run(a.chips, a.test_chips, Path(a.results) / "fewshot", a.seeds, a.draws, models=a.models,
            regions=a.regions)
    elif a.cmd == "within":
        within(a.test_chips, Path(a.results) / "fewshot" / "within.csv", a.seeds, models=a.models)
    else:
        summarize(a.results)


if __name__ == "__main__":
    main()
