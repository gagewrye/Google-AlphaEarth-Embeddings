"""
WP7 spatial leakage check: shared helpers.

  splits      block assignment at any block size (optionally with a random grid origin), test / val
              selection matched on the *chip* fraction, distance buffers and a size-matched
              random-drop control
  cache       all chips in one float16 file, so sweeps do not re-read 3300 npz files per run
  models      logistic regression (the repo's `pixel.make`) and the repo's per-pixel torch models
              trained by `seg.train.fit` itself, both scored per test chip on every valid pixel
  variogram   empirical semivariogram accumulated per chip pair (so chips can be bootstrapped),
              and the range read at a stated fraction of the sill

Nothing here writes outside the paths it is given.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

IGNORE = 255
MANGROVE = 1            # label value in chips (1..11)
PX_M = 10.0
KM_PER_DEG = 111.32     # one degree of latitude


# ------------------------------------------------------------------ index and geometry
def load_index(chips_dir, regions=None):
    """The repo's chip index plus chip-centre coordinates (cx, cy) in each region's UTM grid."""
    from mangrove_embed.seg.train import load_index as seg_index
    df = seg_index(chips_dir, regions)
    return add_centres(df)


def add_centres(df, chip_px=128):
    df = df.copy()
    half = chip_px * PX_M / 2
    df["cx"], df["cy"] = df.x0 + half, df.y1 - half
    return df


def block_ids(df, block_deg, origin=(0.0, 0.0)):
    """Block label per chip. block_deg <= 0 puts every chip in its own block (a random chip
    split, no spatial blocking). origin = (0, 0) is exactly the repo's `add_blocks`."""
    if block_deg <= 0:
        return (df.region + "_" + df.chip).values
    bx = np.floor((df.lon.values - origin[0]) / block_deg).astype(int).astype(str)
    by = np.floor((df.lat.values - origin[1]) / block_deg).astype(int).astype(str)
    return (df.region.values + "_" + bx + "_" + by).astype(object)


def pick_blocks(region, block, frac, rng, candidates=None):
    """Mask of chips in whole blocks holding as close to `frac` of each region's candidate chips
    as a random block order allows (at least one block, never all of them). Matching the chip
    fraction, not the block fraction, keeps test and training sizes equal across block sizes."""
    region, block = np.asarray(region), np.asarray(block)
    cand = np.ones(len(region), bool) if candidates is None else np.asarray(candidates, bool)
    pick = np.zeros(len(region), bool)
    for r in sorted(set(region[cand])):
        sel = cand & (region == r)
        names, counts = np.unique(block[sel], return_counts=True)
        if len(names) < 2:
            continue
        order = rng.permutation(len(names))
        cum = np.cumsum(counts[order])[:-1]            # never take every block
        k = int(np.argmin(np.abs(cum - frac * sel.sum()))) + 1
        pick |= sel & np.isin(block, names[order[:k]])
    return pick


def make_split(df, block_deg, split_seed, test_frac=0.2, val_frac=0.1, random_origin=True):
    """-> (role array of 'train' / 'val' / 'test', block labels, grid origin).
    The split seed sets the grid origin (uniform within one block) and which blocks are held out;
    val is `val_frac` of the remaining chips, by blocks of the same size."""
    rng = np.random.default_rng([int(split_seed), int(round(block_deg * 1000))])
    origin = tuple(rng.uniform(0, block_deg, 2)) if (random_origin and block_deg > 0) else (0.0, 0.0)
    block = block_ids(df, block_deg, origin)
    test = pick_blocks(df.region.values, block, test_frac, rng)
    val = pick_blocks(df.region.values, block, val_frac, rng, candidates=~test)
    role = np.where(test, "test", np.where(val, "val", "train")).astype(object)
    return role, block, origin


def nearest_km(df, src, dst):
    """For each chip in mask `src`: centre distance (km) to the nearest chip in mask `dst` of the
    same region (inf when the region has none), and whether one of them shares pixels with it
    (both |dx| and |dy| below one chip width). Returns arrays aligned with df[src]."""
    src, dst = np.asarray(src, bool), np.asarray(dst, bool)
    width = float((df.cx - df.x0).iloc[0] * 2)
    dist = np.full(src.sum(), np.inf)
    overlap = np.zeros(src.sum(), bool)
    pos = np.flatnonzero(src)
    for r in df.region[src].unique():
        a = np.flatnonzero(src & (df.region == r).values)
        b = np.flatnonzero(dst & (df.region == r).values)
        if not len(b):
            continue
        dx = df.cx.values[a][:, None] - df.cx.values[b][None]
        dy = df.cy.values[a][:, None] - df.cy.values[b][None]
        where = np.searchsorted(pos, a)
        dist[where] = np.sqrt(dx ** 2 + dy ** 2).min(1) / 1000
        overlap[where] = ((np.abs(dx) < width) & (np.abs(dy) < width)).any(1)
    return dist, overlap


def apply_buffer(df, role, buffer_km):
    """Mark as 'drop' every train / val chip whose centre is within buffer_km of a test chip
    centre in its region. Chips are 1.28 km wide, so 1.81 km (the chip diagonal) is the smallest
    buffer that guarantees no test pixel is also a training pixel."""
    role = np.array(role, dtype=object)
    if buffer_km <= 0:
        return role
    fit = np.isin(role, ["train", "val"])
    d, _ = nearest_km(df, fit, role == "test")
    out = role.copy()
    out[np.flatnonzero(fit)[d < buffer_km]] = "drop"
    return out


def random_drop(df, role, like, rng):
    """Control for `apply_buffer`: drop the same number of train and of val chips per region as
    `like` did, chosen at random instead of by distance to the test chips."""
    role, like = np.array(role, dtype=object), np.asarray(like, dtype=object)
    out = role.copy()
    for r in sorted(df.region.unique()):
        reg = (df.region == r).values
        for part in ("train", "val"):
            pool = np.flatnonzero(reg & (role == part))
            n = int((reg & (role == part) & (like == "drop")).sum())
            out[rng.choice(pool, n, replace=False)] = "drop"
    return out


# ------------------------------------------------------------------ chip cache
class _ChipReader:
    """Reads chips from the cache file with plain file reads. A memory map would work too, but
    every chip a process touches then stays in its working set (7 GB for the full set)."""
    def __init__(self, path):
        m = np.load(path, mmap_mode="r")
        self.shape, self.dtype, self.offset = m.shape, m.dtype, m.offset
        del m
        self.f = open(path, "rb", buffering=0)
        self.step = int(np.prod(self.shape[1:])) * self.dtype.itemsize

    def _one(self, i):
        self.f.seek(self.offset + int(i) * self.step)
        return np.frombuffer(self.f.read(self.step), self.dtype).reshape(self.shape[1:])

    def __getitem__(self, i):
        if np.ndim(i) == 0:
            return self._one(i)
        return np.stack([self._one(j) for j in i])


class ChipCache:
    """All chips in one float16 file [N, C, H, W] (read chip by chip) plus labels [N, H, W]."""
    def __init__(self, cache_dir):
        d = Path(cache_dir)
        meta = json.loads((d / "meta.json").read_text())
        self.paths = meta["paths"]
        self.row = {p: i for i, p in enumerate(self.paths)}
        self.x = _ChipReader(d / "x.npy")
        self.y = np.load(d / "y.npy")

    def rows(self, paths):
        return np.array([self.row[p] for p in paths], int)


def limit_resources(threads=1):
    """One compute thread and below-normal priority: the machine is shared."""
    import os
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = str(threads)
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        k32.SetPriorityClass(k32.GetCurrentProcess(), 0x4000)      # BELOW_NORMAL_PRIORITY_CLASS
    except Exception:
        try:
            os.nice(5)
        except Exception:
            pass
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(threads)
    except Exception:
        pass


def build_cache(df, cache_dir):
    """Write the cache for the chips in df (skipped when it already matches)."""
    d = Path(cache_dir)
    d.mkdir(parents=True, exist_ok=True)
    paths = list(df.path)
    if (d / "meta.json").exists() and json.loads((d / "meta.json").read_text())["paths"] == paths:
        return ChipCache(d)
    first = np.load(paths[0])
    x = np.lib.format.open_memmap(d / "x.npy", "w+", np.float16, (len(paths), *first["x"].shape))
    y = np.lib.format.open_memmap(d / "y.npy", "w+", np.uint8, (len(paths), *first["y"].shape))
    for i, p in enumerate(paths):
        c = np.load(p)
        x[i], y[i] = c["x"], c["y"]
    x.flush(); y.flush()
    del x, y
    (d / "meta.json").write_text(json.dumps(dict(paths=paths)))
    return ChipCache(d)


def sample_pixels(cache, rows, n_total, seed):
    """`mangrove_embed.pixel.sample_pixels` on the cache: ~n_total valid pixels from these chips,
    proportional to each chip's valid-pixel count. Same draws as the repo function."""
    rng = np.random.default_rng(seed)
    c = cache.x.shape[1]
    valid = np.array([(cache.y[i] != IGNORE).sum() for i in rows], float)
    if valid.sum() == 0:
        return np.zeros((0, c), np.float32), np.zeros(0, np.uint8)
    take = np.minimum(np.round(n_total * valid / valid.sum()).astype(int), valid.astype(int))
    X, Y = [], []
    for i, k in zip(rows, take):
        if k == 0:
            continue
        y = np.asarray(cache.y[i]).reshape(-1)
        ok = np.flatnonzero(y != IGNORE)
        j = rng.choice(ok, k, replace=False)
        X.append(np.asarray(cache.x[i]).reshape(c, -1)[:, j].T.astype(np.float32))
        Y.append(y[j])
    return np.concatenate(X), np.concatenate(Y)


# ------------------------------------------------------------------ scoring
def chip_counts(y, pred_mangrove):
    """Binary mangrove confusion counts over a chip's valid pixels."""
    ok = y != IGNORE
    t, p = (y == MANGROVE)[ok], np.asarray(pred_mangrove, bool)[ok]
    return dict(tp=int((t & p).sum()), fp=int((~t & p).sum()), fn=int((t & ~p).sum()),
                tn=int((~t & ~p).sum()))


def scores(tp, fp, fn, tn):
    """Mangrove IoU and balanced accuracy (mangrove vs everything else) from counts."""
    iou = tp / max(tp + fp + fn, 1)
    tpr = tp / max(tp + fn, 1)
    tnr = tn / max(tn + fp, 1)
    return dict(mangrove_iou=float(iou), balanced_accuracy=float((tpr + tnr) / 2),
                mangrove_px=int(tp + fn), valid_px=int(tp + fp + fn + tn))


def summarise(per_chip):
    """Per-chip counts -> one row per region plus the two pooled figures: `region_mean` (mean of
    per-region scores, the README convention; regions whose test chips hold no mangrove pixel are
    left out because their IoU is undefined) and `micro` (all test pixels pooled)."""
    cols = ["tp", "fp", "fn", "tn"]
    rows = []
    for r, g in per_chip.groupby("region"):
        rows.append(dict(region=r, chips=len(g), **scores(*g[cols].sum())))
    reg = pd.DataFrame(rows)
    has = reg[reg.mangrove_px > 0]
    rows.append(dict(region="region_mean", chips=int(reg.chips.sum()),
                     mangrove_iou=float(has.mangrove_iou.mean()),
                     balanced_accuracy=float(has.balanced_accuracy.mean()),
                     mangrove_px=int(reg.mangrove_px.sum()), valid_px=int(reg.valid_px.sum())))
    rows.append(dict(region="micro", chips=int(reg.chips.sum()), **scores(*per_chip[cols].sum())))
    return pd.DataFrame(rows)


def _tune(val_t, val_p):
    from mangrove_embed.thresholds import tune_threshold
    if not len(val_t) or not val_t.any():
        return 0.5
    return tune_threshold(val_t, val_p)[0]


def _per_chip(df, role, cache, prob_fn, thr):
    """Score every test chip on all of its valid pixels. prob_fn(rows) -> (argmax is mangrove,
    p_mangrove), each [n, H, W]."""
    test = df[role == "test"]
    rows = cache.rows(test.path)
    out = []
    for s in range(0, len(rows), 16):
        arg, pm = prob_fn(rows[s:s + 16])
        for k, i in enumerate(rows[s:s + 16]):
            y = np.asarray(cache.y[i])
            c = chip_counts(y, arg[k])
            t = chip_counts(y, pm[k] >= thr)
            out.append(dict(**c, tp_t=t["tp"], fp_t=t["fp"], fn_t=t["fn"], tn_t=t["tn"]))
    res = pd.DataFrame(out)
    res.insert(0, "region", test.region.values)
    res.insert(1, "chip", test.chip.values)
    return res


# ------------------------------------------------------------------ models
def run_sklearn(cache, df, role, model="logreg", seed=0, n_train_per_region=30_000, n_val=30_000):
    """The repo's pooled per-pixel protocol (`pixel.run_pooled`) on a given split: equal pixel
    counts per region from the train chips, mangrove threshold tuned on val pixels."""
    from mangrove_embed.pixel import make
    Xs, Ys = [], []
    for r in sorted(df.region.unique()):
        rows = cache.rows(df.path[(df.region == r).values & (role == "train")])
        X, Y = sample_pixels(cache, rows, n_train_per_region, seed)
        Xs.append(X); Ys.append(Y)
    Xtr, ytr = np.concatenate(Xs), np.concatenate(Ys)
    Xva, yva = sample_pixels(cache, cache.rows(df.path[role == "val"]), n_val, seed + 1)
    m = make(model, seed).fit(Xtr, ytr)
    cl = list(m.classes_)
    k = cl.index(MANGROVE)
    thr = _tune(yva == MANGROVE, m.predict_proba(Xva)[:, k]) if len(yva) else 0.5
    c, h, w = cache.x.shape[1:]

    def prob(rows):
        x = cache.x[rows].astype(np.float32)
        p = m.predict_proba(x.transpose(0, 2, 3, 1).reshape(-1, c))
        return ((p.argmax(1) == k).reshape(len(rows), h, w), p[:, k].reshape(len(rows), h, w))

    per_chip = _per_chip(df, role, cache, prob, thr)
    return per_chip, dict(train_px=int(len(ytr)), val_px=int(len(yva)), threshold=float(thr))


TORCH_MODELS = {   # the two per-pixel torch models with pooled numbers in the README
    "fcn_rf1": dict(model="fcn", fcn_dilations=(0, 0, 0, 0, 0), fcn_width=184),
    "mlp_bn": dict(model="mlp", mlp_hidden=(128, 64), mlp_norm=True, mlp_dropout=0.1),
}


def run_torch(cache, df, role, model, seed, run_dir, tag, epochs=40, device=None, wandb=None,
              keep_checkpoint=False):
    """Train with the repo's `seg.train.fit` (same loss, schedule, augmentation and model
    selection) on a given split; chips come from the cache instead of npz files. Then score each
    test chip with the best checkpoint."""
    import torch
    from mangrove_embed.seg import train as T
    torch.set_num_threads(1)

    class CachedChips(torch.utils.data.Dataset):        # = T.ChipDataset reading the cache
        def __init__(self, paths, augment=False):
            self.rows, self.augment = cache.rows(paths), augment

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, i):
            x = torch.from_numpy(np.asarray(cache.x[self.rows[i]]).astype(np.float32))
            y = np.asarray(cache.y[self.rows[i]]).astype(np.int64)
            y = torch.from_numpy(np.where(y == IGNORE, IGNORE, y - 1))
            if self.augment:
                k = int(torch.randint(0, 4, ()))
                x, y = torch.rot90(x, k, (1, 2)), torch.rot90(y, k, (0, 1))
                if torch.rand(()) < 0.5:
                    x, y = x.flip(2), y.flip(1)
            return x.contiguous(), y.contiguous()

    wb = wandb or {}
    tc = T.TrainConfig(**TORCH_MODELS[model], seed=seed, epochs=epochs, workers=0, device=device,
                       wandb=bool(wandb), wandb_project=wb.get("project", "mangrove-embed"),
                       wandb_group=wb.get("group"), wandb_name=wb.get("name"),
                       wandb_notes=wb.get("notes"), wandb_tags=tuple(wb.get("tags", ())))
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    train_paths, val_paths = list(df.path[role == "train"]), list(df.path[role == "val"])
    tests = {r: list(g.path) for r, g in df[role == "test"].groupby("region")}
    orig = T.ChipDataset
    T.ChipDataset = CachedChips
    try:
        res = T.fit(train_paths, val_paths, tests, tc, run_dir, tag, job_type="pooled")
    finally:
        T.ChipDataset = orig
    net, tc2 = T.load_checkpoint(run_dir / f"{tag}.json", cache.x.shape[1], cache.x.shape[-1],
                                 device=device)
    dev = next(net.parameters()).device
    thr = next((m["threshold"] for m in res["test"].values() if "threshold" in m), 0.5)

    @torch.no_grad()
    def prob(rows):
        x = cache.x[rows].astype(np.float32)
        p = net(torch.from_numpy(x).to(dev)).float().softmax(1)
        return (p.argmax(1) == 0).cpu().numpy(), p[:, 0].cpu().numpy()

    per_chip = _per_chip(df, role, cache, prob, thr)
    if not keep_checkpoint:
        (run_dir / f"{tag}_best.pt").unlink(missing_ok=True)
    info = dict(threshold=float(thr),
                best_epoch=res["best_epoch"], val_mangrove_iou=res["val_mangrove_iou"],
                repo_eval={r: m["mangrove_iou"] for r, m in res["test"].items()},
                config={k: v for k, v in asdict(tc).items() if not k.startswith("wandb")})
    return per_chip, info


# ------------------------------------------------------------------ semivariogram
def lag_edges(start_m=10.0, stop_m=400_000.0, per_octave=2):
    """Log-spaced lag bin edges in metres; the last bin is open-ended."""
    n = int(np.ceil(np.log2(stop_m / start_m) * per_octave))
    return np.r_[start_m * 2 ** (np.arange(n + 1) / per_octave), np.inf]


def pair_stats(xy, chip, values, edges):
    """Accumulate semivariogram sums per (chip pair, lag bin).

    xy [n, 2] metres, chip [n] integer chip index (0..n_chips-1), values {name: array}:
      2-D float   unit vectors        -> 1 - cosine similarity  (= half squared distance)
      1-D float   scalar              -> half squared difference
      1-D integer class label         -> 1 if the classes differ (sum of indicator variograms)
    Returns dict(count, dist, <name>...) of arrays [n_chips, n_chips, n_bins] filled for
    chip a <= chip b. Zero-distance pairs (a point with itself) are not counted."""
    order = np.argsort(chip, kind="stable")
    xy, chip = np.asarray(xy, float)[order], np.asarray(chip)[order]
    values = {k: np.asarray(v)[order] for k, v in values.items()}
    nc, nb = int(chip.max()) + 1, len(edges) - 1
    out = {k: np.zeros((nc, nc, nb)) for k in ["count", "dist", *values]}
    starts = np.searchsorted(chip, np.arange(nc + 1))
    for a in range(nc):
        i0, i1 = starts[a], starts[a + 1]
        if i0 == i1:
            continue
        d = np.sqrt(((xy[i0:i1, None, :] - xy[None, i0:, :]) ** 2).sum(-1))     # [m, n_rest]
        b = np.searchsorted(edges, d, side="right") - 1
        ok = (b >= 0) & (b < nb)
        w = np.where(chip[i0:] == a, 0.5, 1.0)[None, :] * ok        # within-chip pairs appear twice
        flat = ((chip[i0:] - a)[None, :] * nb + np.clip(b, 0, nb - 1)).ravel()
        size = (nc - a) * nb

        def acc(name, v):
            out[name][a, a:] += np.bincount(flat, (v * w).ravel(), size).reshape(nc - a, nb)

        acc("count", np.ones_like(d))
        acc("dist", d)
        for k, v in values.items():
            if v.ndim == 2:
                g = 1.0 - v[i0:i1] @ v[i0:].T
            elif np.issubdtype(v.dtype, np.integer):
                g = (v[i0:i1, None] != v[None, i0:]).astype(float)
            else:
                g = 0.5 * (v[i0:i1, None] - v[None, i0:]) ** 2
            acc(k, g)
    return out


def variogram(stats, name, weights=None, min_chip_pairs=30, min_pairs=2000):
    """Semivariogram of one variable from `pair_stats`, optionally with per-chip bootstrap
    weights. -> dict(lag_m, gamma, pairs, chip_pairs, supported, sill). The sill is the
    semivariance over all pairs at every separation, which is the variance of the variable over
    the sampled pixels; `supported` marks lag bins with enough pairs from enough distinct chip
    pairs to be read."""
    c, s, d = stats["count"], stats[name], stats["dist"]
    if weights is not None:
        w = np.asarray(weights, float)
        ww = np.triu(np.outer(w, w), 1) + np.diag(w)        # a resampled chip is not paired with itself
        c, s, d = c * ww[:, :, None], s * ww[:, :, None], d * ww[:, :, None]
    cnt = c.sum((0, 1))
    with np.errstate(invalid="ignore", divide="ignore"):
        gamma = s.sum((0, 1)) / cnt
        lag = d.sum((0, 1)) / cnt
    chip_pairs = (c > 0).sum((0, 1))
    return dict(lag_m=lag, gamma=gamma, pairs=cnt, chip_pairs=chip_pairs,
                supported=(chip_pairs >= min_chip_pairs) & (cnt >= min_pairs),
                sill=float(s.sum() / max(c.sum(), 1e-12)))


def read_range(lag_m, gamma, sill, supported, frac=0.95):
    """Smallest separation at which the semivariogram reaches frac * sill, interpolated linearly
    in log distance between supported lag bins. NaN when it is at that level from the first bin
    (no structure resolved); inf when it never gets there within the supported lags."""
    ok = np.asarray(supported, bool) & np.isfinite(gamma)
    lag, g = np.asarray(lag_m)[ok], np.asarray(gamma)[ok] / sill
    if not len(g) or sill <= 0:
        return float("nan")
    hit = np.flatnonzero(g >= frac)
    if not len(hit):
        return float("inf")
    i = hit[0]
    if i == 0:
        return float("nan")
    t = (frac - g[i - 1]) / (g[i] - g[i - 1])
    return float(np.exp(np.log(lag[i - 1]) + t * (np.log(lag[i]) - np.log(lag[i - 1]))))


def value_at(lag_m, gamma, supported, at_m):
    """Semivariance interpolated (log distance) at a given separation; NaN outside the supported
    lags."""
    ok = np.asarray(supported, bool) & np.isfinite(gamma)
    lag, g = np.asarray(lag_m)[ok], np.asarray(gamma)[ok]
    if not len(g) or at_m < lag[0] or at_m > lag[-1]:
        return float("nan")
    return float(np.interp(np.log(at_m), np.log(lag), g))
