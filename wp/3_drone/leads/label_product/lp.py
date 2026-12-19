"""How much does the benchmark depend on the label product? GMW v3.0 (25 m) against GMW v4.0
(10 m) on the 11 regions' shared chips.

    python -m leads.label_product.lp fetch    # GMW v4.0 tiles over the chips -> data/label_product/
    python -m leads.label_product.lp agree    # results/agreement.csv, v4_only_by_class.csv, shift_check.csv
    python -m leads.label_product.lp loro     # results/runs/*.csv (LORO logreg, train v3|v4 x test v3|v4)
    python -m leads.label_product.lp report > results/tables.md       (run from wp/3_drone)

Alignment. A shared chip is 128 x 128 pixels of 10 m on a UTM grid whose west and north edges are
`x0`, `y1` in `<chips>/<region>/index.csv` (the computePixels grid of mangrove_embed.chips). GMW
v4.0 is 0.0001 degree tiles in EPSG:4326. Each chip pixel takes the v4.0 pixel under its centre
(drone_val.products.sample_nearest); nothing is averaged. A 1 degree cell with no tile in the
release has no mangrove in v4.0. `agree` moves v4.0 by one pixel as a check on this.

Labels. The chips' label `y` is the repo's 11-class label, mangrove (1) = GMW v3.0 extent,
255 = masked ("ambiguous" or outside the coastal zone). The source layers of the other classes
are not on disk and Earth Engine is in restricted mode, so the v4.0 label is built from `y` and
the v4.0 extent alone:
    train label   1 where v4.0 is mangrove; else the v3 label's class if that is 2..11; else 255.
                  Pixels only v3.0 calls mangrove have no known class. Variant `v4` leaves them
                  out of training; variant `v4n` keeps them as a twelfth class, "not mangrove,
                  class unknown", which is what the test truth below says about them.
    test truth    mangrove = v4.0; every other pixel of the pool is not mangrove, including the
                  pixels only v3.0 calls mangrove
The LORO runs use WP1's pixel pools and cached features (read-only), so all four train/test
combinations are scored on the same pixels and the v3/v3 cell is WP1's own experiment. Those
pools hold only pixels the v3 label defines, so v4.0 mangrove on v3-masked pixels is not in them;
`agree` counts it, and `loro --native` redraws pools from the v4.0 label's own valid pixels.

fit_scaler, apply_scaler, logreg_fit, affine_proba and the pool sampler are copied from
wp/1_baselines/baselines (probes.py, pools.py) at commit 7a8e313, so that the protocol is the same.
"""
import argparse
import datetime
import json
import os
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent                 # wp/3_drone/leads/label_product
PKG = HERE.parents[1]                                  # wp/3_drone
RESULTS = HERE / "results"
SHARED_CHIPS = Path("A:/Desktop/AlphaEarth/repo/data/chips")
WP1_POOLS = Path("A:/Desktop/AlphaEarth/wt/wp1/wp/1_baselines/data/pools/chips")
WP1_S2 = Path("A:/Desktop/AlphaEarth/wt/wp1/wp/1_baselines/data/s2")
IGNORE, MANGROVE, PX, PAD = 255, 1, 128, 1
UNKNOWN = 12            # "not mangrove, class unknown": pixels only v3.0 calls mangrove (variant v4n)
VARIANTS = {"v3": "GMW v3.0 labels", "v4": "GMW v4.0 labels, v3-only pixels left out",
            "v4n": "GMW v4.0 labels, v3-only pixels kept as not mangrove"}
FEATURES = {"aef": dict(scale=False, label="AlphaEarth (64)"),
            "s2s1": dict(scale=True, label="S2 + S1 composite (14)")}
SUMMARY_COLUMNS = ["package", "model", "features", "split", "region", "seed", "n_labels",
                   "metric", "value", "commit", "date", "notes"]


def limit_threads(n):
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = str(n)
    import torch
    torch.set_num_threads(n)
    if sys.platform == "win32":
        import ctypes
        k32 = ctypes.windll.kernel32
        k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00004000)   # BELOW_NORMAL


# ------------------------------------------------------------------ chips and v4.0
def read_chip_index(chips_dir, region):
    d = Path(chips_dir) / region
    df = pd.read_csv(d / "index.csv")
    df["path"] = [str(d / f"{c}.npz") for c in df.chip]
    return df[[Path(p).exists() for p in df.path]].reset_index(drop=True)


def regions_of(chips_dir):
    return sorted(p.parent.name for p in Path(chips_dir).glob("*/index.csv"))


def fetch(chips_dir, data_dir):
    """GMW v4.0 on every chip: data/label_product/v4/<region>.npz, g uint8 [n, 130, 130]
    (one pixel of margin), in the order of read_chip_index."""
    from drone_val import products as P
    tiles_dir = Path(data_dir) / "label_product" / "tiles"
    plan, want = {}, set()
    for region in regions_of(chips_dir):
        idx = read_chip_index(chips_dir, region)
        n = PX + 2 * PAD
        cells = [P.degree_cells(*P.lonlat_box(r.crs, r.x0 - 10.0 * PAD, r.y1 + 10.0 * PAD, n, n))
                 for r in idx.itertuples()]
        plan[region] = (idx, cells)
        want |= {P.gmw_name(*c) for cc in cells for c in cc}
    url = P.ZENODO.format(record=P.GMW4["record"], file=P.GMW4["file"])
    have = set(P.fetch_members(url, sorted(want), tiles_dir))
    rows = []
    for region, (idx, cells) in plan.items():
        n = PX + 2 * PAD
        g = np.zeros((len(idx), n, n), np.uint8)
        for i, (r, cc) in enumerate(zip(idx.itertuples(), cells)):
            t = [tiles_dir / P.gmw_name(*c) for c in cc if P.gmw_name(*c) in have]
            g[i] = P.sample_nearest(t, r.crs, r.x0 - 10.0 * PAD, r.y1 + 10.0 * PAD, n, n, fill=0) == 1
        out = Path(data_dir) / "label_product" / "v4" / f"{region}.npz"
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, g=g, chip=idx.chip.values.astype(str))
        names = sorted({P.gmw_name(*c) for cc in cells for c in cc})
        rows.append(dict(region=region, chips=len(idx), tiles_needed=len(names),
                         tiles_in_release=sum(n_ in have for n_ in names),
                         tiles_absent=" ".join(n_ for n_ in names if n_ not in have)))
        print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def load_v4(data_dir, region, pad=False):
    g = np.load(Path(data_dir) / "label_product" / "v4" / f"{region}.npz")["g"]
    return g if pad else g[:, PAD:-PAD, PAD:-PAD]


def load_v3(chips_dir, region):
    return np.stack([np.load(p)["y"] for p in read_chip_index(chips_dir, region).path])


def v4_train_label(y3, g4, v3_only=IGNORE):
    """1 where v4.0 is mangrove; the v3 label's class where it is a non-mangrove class; `v3_only`
    (255 = left out, or UNKNOWN) where only v3.0 says mangrove; 255 where the v3 label is masked."""
    y3, g4 = np.asarray(y3), np.asarray(g4).astype(bool)
    rest = np.where(y3 == MANGROVE, v3_only, y3)
    return np.where(g4, MANGROVE, rest).astype(np.uint8)


def train_label(variant, y3, g4):
    if variant == "v3":
        return np.asarray(y3)
    return v4_train_label(y3, g4, UNKNOWN if variant == "v4n" else IGNORE)


# ------------------------------------------------------------------ agreement
def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else float("nan")


def agreement_row(y3, g4):
    """Counts over one region's chips. y3 [n, H, W] label, g4 [n, H, W] v4.0 extent (0/1)."""
    g = g4.astype(bool)
    valid, m3 = y3 != IGNORE, y3 == MANGROVE
    n = int(valid.sum())
    return dict(pixels=int(y3.size), v3_label_defined=n,
                v3_mangrove=int(m3.sum()), v4_mangrove_defined=int((g & valid).sum()),
                both=int((g & m3).sum()), v3_only=int((m3 & ~g).sum()),
                v4_only_defined=int((g & valid & ~m3).sum()), v4_on_masked=int((g & ~valid).sum()),
                iou_defined=iou(m3, g & valid), iou_all_pixels=iou(m3, g),
                v3_share=float(m3.sum() / max(n, 1)), v4_share=float((g & valid).sum() / max(n, 1)),
                v4_share_of_masked=float((g & ~valid).sum() / max((~valid).sum(), 1)))


def shift_iou(y3, g4pad, max_shift=PAD):
    """IoU of v3 mangrove and v4.0 moved by (dx, dy) pixels, on pixels the v3 label defines."""
    m3, valid = y3 == MANGROVE, y3 != IGNORE
    h, w = y3.shape[1:]
    rows = []
    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            g = g4pad[:, PAD + dy:PAD + dy + h, PAD + dx:PAD + dx + w].astype(bool)
            rows.append(dict(dx_px=dx, dy_px=dy, iou=iou(m3, g & valid)))
    return rows


def agree(chips_dir, data_dir, results=RESULTS):
    from mangrove_embed import CLASS_NAMES
    rows, cls, sh = [], [], []
    for region in regions_of(chips_dir):
        y3, g4 = load_v3(chips_dir, region), load_v4(data_dir, region, pad=True)
        inner = g4[:, PAD:-PAD, PAD:-PAD]
        rows.append(dict(region=region, **agreement_row(y3, inner)))
        only = inner.astype(bool) & (y3 != MANGROVE)
        for v in np.unique(y3[only]):
            cls.append(dict(region=region, v3_label=CLASS_NAMES[v - 1] if v != IGNORE else "masked",
                            pixels=int((y3[only] == v).sum())))
        sh += [dict(region=region, **r) for r in shift_iou(y3, g4)]
    out = dict(agreement=pd.DataFrame(rows), v4_only_by_class=pd.DataFrame(cls), shift_check=pd.DataFrame(sh))
    Path(results).mkdir(parents=True, exist_ok=True)
    for k, df in out.items():
        df.to_csv(Path(results) / f"{k}.csv", index=False, float_format="%.4f")
    return out


# ------------------------------------------------------------------ WP1's protocol (copied)
def region_rng(seed, region, salt=0):
    return np.random.default_rng([seed, zlib.crc32(region.encode()), salt])


def sample_index(labels, n_total, rng):
    """~n_total valid pixels over a list of [H, W] label arrays, proportional to each chip's
    valid-pixel count (mangrove_embed.pixel.sample_pixels draw for draw). -> (chip, flat pixel)."""
    valid = np.array([(y != IGNORE).sum() for y in labels], float)
    if valid.sum() == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    take = np.minimum(np.round(n_total * valid / valid.sum()).astype(int), valid.astype(int))
    ci, pi = [], []
    for c, (y, k) in enumerate(zip(labels, take)):
        if k == 0:
            continue
        ok = np.flatnonzero(y.reshape(-1) != IGNORE)
        ci.append(np.full(k, c, np.int64))
        pi.append(rng.choice(ok, k, replace=False).astype(np.int64))
    return np.concatenate(ci), np.concatenate(pi)


def val_blocks(lon, lat, block_deg, frac, rng):
    bx = np.floor(np.asarray(lon) / block_deg).astype(int)
    by = np.floor(np.asarray(lat) / block_deg).astype(int)
    block = np.array([f"{a}_{b}" for a, b in zip(bx, by)], dtype=object)
    uniq = np.array(sorted(set(block)), dtype=object)
    rng.shuffle(uniq)
    n = max(1, int(round(frac * len(uniq)))) if len(uniq) > 1 else 0
    return np.isin(block, uniq[:n])


def fit_scaler(X):
    X = np.asarray(X, np.float64)
    ok = np.isfinite(X)
    n = ok.sum(0)
    x = np.where(ok, X, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        mu = x.sum(0) / n
        sd = np.sqrt(np.maximum((x * x).sum(0) / n - mu ** 2, 0.0))
    mu = np.where(np.isfinite(mu), mu, 0.0).astype(np.float32)
    sd = np.where(np.isfinite(sd) & (sd > 1e-8), sd, 1.0).astype(np.float32)
    return mu, sd


def apply_scaler(X, mu, sd, scale=True):
    """z-score (or leave as is when scale=False); missing values become the training mean."""
    X = np.array(X, np.float32)
    if scale:
        X = np.nan_to_num((X - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0)
    else:
        bad = ~np.isfinite(X)
        if bad.any():
            X[bad] = np.broadcast_to(mu, X.shape)[bad]
    return X


def logreg_fit(Xtr, ytr, C=1.0, max_iter=300, seed=0):
    """Multinomial logistic regression minimising scikit-learn's objective
    sum(CE) + ||W||^2 / (2C) (intercept unpenalised), full batch L-BFGS, on the CPU."""
    import torch
    torch.manual_seed(seed)
    classes = np.unique(ytr)
    X = torch.as_tensor(Xtr, dtype=torch.float32)
    y = torch.as_tensor(np.searchsorted(classes, ytr), dtype=torch.long)
    n, d = X.shape
    W = torch.zeros(d, len(classes), requires_grad=True)
    b = torch.zeros(len(classes), requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=max_iter, history_size=20,
                            tolerance_grad=1e-6, tolerance_change=1e-10,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = (torch.nn.functional.cross_entropy(X @ W + b, y, reduction="sum")
                + 0.5 / C * (W * W).sum()) / n
        loss.backward()
        return loss

    opt.step(closure)
    return W.detach().numpy(), b.detach().numpy(), classes


def predict(W, b, classes, X, chunk=65536):
    return np.concatenate([classes[(X[lo:lo + chunk] @ W + b).argmax(1)]
                           for lo in range(0, len(X), chunk)]) if len(X) else np.zeros(0, int)


def binary_scores(truth, pred):
    t, p = np.asarray(truth, bool), np.asarray(pred, bool)
    tp, fp, fn, tn = (t & p).sum(), (~t & p).sum(), (t & ~p).sum(), (~t & ~p).sum()
    nan = float("nan")
    rec = tp / (tp + fn) if tp + fn else nan
    return dict(mangrove_iou=float(tp / max(tp + fp + fn, 1)),
                mangrove_precision=float(tp / (tp + fp)) if tp + fp else nan,
                mangrove_recall=float(rec),
                balanced_accuracy=float(0.5 * (rec + tn / (tn + fp))) if tp + fn and tn + fp else nan,
                n=int(t.size), n_pos=int(tp + fn))


# ------------------------------------------------------------------ pools
def wp1_pool(pools_dir, feature, region, seed):
    """WP1's pool of one region and seed: {split: dict(ci, pi, y, X)}."""
    z = np.load(Path(pools_dir) / "index" / f"{region}_s{seed}.npz")
    f = np.load(Path(pools_dir) / feature / f"{region}_s{seed}.npz")
    return {s: dict(ci=z[f"{s}_ci"], pi=z[f"{s}_pi"], y=z[f"{s}_y"], X=f[s].astype(np.float32))
            for s in ("train", "val", "test")}


S2_BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]


def s2s1_features(S):
    """[n, 13] rows of WP1's S2 raster stack (10 bands, VV, VH, DEM; nodata <= -9998) -> [n, 14]:
    10 bands, NDVI, MNDWI, VV, VH (WP1's features.s2_features and the `s2s1` set)."""
    S = np.asarray(S, np.float32)
    S = np.where(S <= -9998.0, np.nan, S)
    b = {k: S[:, i] for i, k in enumerate(S2_BANDS)}
    with np.errstate(divide="ignore", invalid="ignore"):
        idx = np.stack([(b["B8"] - b["B4"]) / (b["B8"] + b["B4"]),
                        (b["B3"] - b["B11"]) / (b["B3"] + b["B11"])], 1)
    idx = np.where(np.isfinite(idx), np.clip(idx, -1, 1), np.nan)
    return np.concatenate([S[:, :10], idx, S[:, 10:12]], 1).astype(np.float32)


def gather(index, ci, pi, feature, s2_dir=WP1_S2, margin=64):
    """Features of chip pixels (chip number, flat pixel) read from the chips themselves (aef) or
    from WP1's Sentinel rasters (s2s1), as WP1's features.chip_features does."""
    d = 64 if feature == "aef" else 13
    X = np.zeros((len(ci), d), np.float32)
    for c in np.unique(ci):
        m = ci == c
        r = index.iloc[c]
        if feature == "aef":
            a = np.load(r.path)["x"].astype(np.float32)
        else:
            a = np.load(Path(s2_dir) / r.region / f"{r.chip}.npz")["x"].astype(np.float32)
            a = a[:, margin:-margin, margin:-margin]
        X[m] = a.reshape(a.shape[0], -1)[:, pi[m]].T
    return X if feature == "aef" else s2s1_features(X)


def native_pool(chips_dir, data_dir, feature, region, seed, n_train=30_000, n_val=3_000,
                n_test=100_000, block_deg=0.1, val_frac=0.15, s2_dir=WP1_S2):
    """A pool drawn the way WP1 draws its pools, but from the pixels the v4.0 label defines
    (so v4.0 mangrove on v3-masked pixels is in it and pixels only v3.0 calls mangrove are not)."""
    index = read_chip_index(chips_dir, region)
    y3, g4 = load_v3(chips_dir, region), load_v4(data_dir, region)
    y4 = v4_train_label(y3, g4)
    is_val = val_blocks(index.lon, index.lat, block_deg, val_frac, region_rng(seed, region))
    sel = {"train": np.flatnonzero(~is_val), "val": np.flatnonzero(is_val), "test": np.arange(len(index))}
    rngs = {"train": region_rng(seed, region, 1), "val": region_rng(seed, region, 2),
            "test": np.random.default_rng(seed + 2)}
    out = {}
    for s, n in (("train", n_train), ("val", n_val), ("test", n_test)):
        ci, pi = sample_index([y4[i] for i in sel[s]], n, rngs[s])
        ci = sel[s][ci] if len(ci) else ci
        out[s] = dict(ci=ci, pi=pi, y=y3.reshape(len(y3), -1)[ci, pi],
                      X=gather(index, ci, pi, feature, s2_dir))
    return out


def pool_v4(data_dir, region, pool):
    """v4.0 extent (bool) at each pixel of a pool split."""
    g = load_v4(data_dir, region)
    g = g.reshape(len(g), -1)
    return {s: g[p["ci"], p["pi"]].astype(bool) for s, p in pool.items()}


# ------------------------------------------------------------------ LORO
def loro_fold(train, test, scale, seed, variants=("v3", "v4")):
    """train: (X, y3, g4) of the training regions; test: (X, y3, g4) of the held-out region.
    y3 may be 255 on pixels the v3 label masks (native pools). Returns rows for the four
    train/test label combinations."""
    Xtr, y3, g4 = train
    Xte, t3, tg = test
    rows = []
    for tl in variants:
        ytr = train_label(tl, y3, g4)
        keep = ytr != IGNORE
        mu, sd = fit_scaler(Xtr[keep])
        W, b, classes = logreg_fit(apply_scaler(Xtr[keep], mu, sd, scale), ytr[keep].astype(int), seed=seed)
        pred = predict(W, b, classes, apply_scaler(Xte, mu, sd, scale)) == MANGROVE
        ok3 = t3 != IGNORE
        for te, truth, m in (("v3", t3 == MANGROVE, ok3), ("v4", tg, np.ones(len(tg), bool))):
            if m.any():
                rows.append(dict(train_labels=tl, test_labels=te, train_px=int(keep.sum()),
                                 **binary_scores(truth[m], pred[m])))
    return rows


def run_job(feature, seed, chips_dir, data_dir, pools_dir=WP1_POOLS, native=False, regions=None,
            holdouts=None, results=RESULTS, wandb=False, s2_dir=WP1_S2, pool_kw=None,
            variants=("v3", "v4")):
    regions = regions or regions_of(chips_dir)
    tag = "native" if native else "wp1"
    sfx = "" if tuple(variants) == ("v3", "v4") else "__" + "_".join(variants)
    path = Path(results) / "runs" / f"loro_{tag}__{feature}__s{seed}{sfx}.csv"
    if path.exists():
        return pd.read_csv(path)
    pools, g4 = {}, {}
    for r in regions:
        pools[r] = (native_pool(chips_dir, data_dir, feature, r, seed, s2_dir=s2_dir, **(pool_kw or {}))
                    if native else wp1_pool(pools_dir, feature, r, seed))
        g4[r] = pool_v4(data_dir, r, pools[r])
    cat = lambda rs, s, k: np.concatenate([pools[r][s][k] for r in rs])
    rows = []
    for h in holdouts or regions:
        tr = [r for r in regions if r != h]
        fold = loro_fold((cat(tr, "train", "X"), cat(tr, "train", "y"), np.concatenate([g4[r]["train"] for r in tr])),
                         (pools[h]["test"]["X"], pools[h]["test"]["y"], g4[h]["test"]),
                         FEATURES[feature]["scale"], seed, variants)
        rows += [dict(pool=tag, features=feature, seed=seed, region=h, **r) for r in fold]
        print(f"[{tag} {feature} s{seed}] {h}: " + "  ".join(
            f"{r['train_labels']}->{r['test_labels']} {r['mangrove_iou']:.3f}" for r in fold), flush=True)
    df = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format="%.5f")
    if wandb:
        log_wandb(df, feature, seed, tag)
    return df


def log_wandb(df, feature, seed, tag):
    """One run per training label product: the 11 held-out fits of a feature set and seed."""
    sys.path.insert(0, str(PKG.parents[1] / "src"))
    from mangrove_embed.wb import log_run
    for tl, g in df.groupby("train_labels"):
        desc = (f"WP3 label-product lead: LORO logistic regression on {feature}, trained on "
                f"{VARIANTS[tl]}, scored against v3 and v4 labels; {tag} pixel pools, seed {seed}")
        summary = {}
        for r in g.itertuples():
            for k in ("mangrove_iou", "mangrove_precision", "mangrove_recall", "balanced_accuracy"):
                summary[f"test_{r.test_labels}/{r.region}/{k}"] = float(getattr(r, k))
        for te, gg in g.groupby("test_labels"):
            summary[f"test_{te}/mean/mangrove_iou"] = float(gg.mangrove_iou.mean())
        try:
            log_run("alphaearth-mangrove-paper", None, "wp3", f"wp3/label_product/{tag}/{feature}/train_{tl}/s{seed}",
                    "label_product_loro",
                    dict(description=desc, features=feature, seed=seed, train_labels=tl, pools=tag,
                         model="logreg", regions=sorted(g.region.unique())),
                    summary, tags=["wp3", "label_product", feature])
        except Exception as e:                      # a W&B outage must not lose a finished job
            print("W&B logging failed:", str(e)[:200], flush=True)


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=HERE, text=True).strip()
    except Exception:
        return ""


def summarize(results=RESULTS):
    """runs/*.csv -> loro_detail.csv (every row) and summary.csv (team columns)."""
    files = sorted((Path(results) / "runs").glob("loro_*.csv"))
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d.to_csv(Path(results) / "loro_detail.csv", index=False, float_format="%.5f")
    rows, commit, date = [], git_commit(), datetime.date.today().isoformat()
    for r in d.itertuples():
        for k in ("mangrove_iou", "mangrove_precision", "mangrove_recall", "balanced_accuracy"):
            rows.append(dict(package="wp3_label_product", model="logreg", features=r.features,
                             split=f"loro_chips_{r.pool}_pools", region=r.region, seed=r.seed,
                             n_labels="max", metric=k, value=getattr(r, k), commit=commit, date=date,
                             notes=f"train_labels=gmw_{r.train_labels}; test_labels=gmw_{r.test_labels}; "
                                   f"n={r.n}; n_pos={r.n_pos}"))
    pd.DataFrame(rows, columns=SUMMARY_COLUMNS).to_csv(Path(results) / "summary.csv", index=False,
                                                       float_format="%.5f")
    return d


# ------------------------------------------------------------------ report
def report(results=RESULTS):
    res = Path(results)
    out = ["# Label product: GMW v3.0 against GMW v4.0 on the benchmark chips", "",
           "Generated by `python -m leads.label_product.lp report`.", ""]
    a = pd.read_csv(res / "agreement.csv")
    out += ["## Agreement of the two extents on the chip pixels", "",
            "Pixels where the v3-based label is defined, except the last two columns.", "",
            "| region | defined pixels | v3.0 mangrove share | v4.0 mangrove share | IoU | v3.0 only | v4.0 only | "
            "v4.0 mangrove on masked pixels | share of masked pixels |", "|---|---|---|---|---|---|---|---|---|"]
    for r in a.itertuples():
        out.append(f"| {r.region} | {r.v3_label_defined:,} | {r.v3_share:.3f} | {r.v4_share:.3f} | {r.iou_defined:.3f} | "
                   f"{r.v3_only:,} | {r.v4_only_defined:,} | {r.v4_on_masked:,} | {r.v4_share_of_masked:.3f} |")
    tot = a.sum(numeric_only=True)
    out.append(f"| all | {int(tot.v3_label_defined):,} | {tot.v3_mangrove / tot.v3_label_defined:.3f} | "
               f"{tot.v4_mangrove_defined / tot.v3_label_defined:.3f} | "
               f"{tot.both / (tot.both + tot.v3_only + tot.v4_only_defined):.3f} | {int(tot.v3_only):,} | "
               f"{int(tot.v4_only_defined):,} | {int(tot.v4_on_masked):,} | |")
    sh = pd.read_csv(res / "shift_check.csv")
    z = sh[(sh.dx_px == 0) & (sh.dy_px == 0)].set_index("region").iou
    best = sh.loc[sh.groupby("region").iou.idxmax()].set_index("region")
    out += ["", "Alignment check (v4.0 moved by one pixel): IoU with no shift / best shift: " +
            "; ".join(f"{r} {z[r]:.3f} / {best.iou[r]:.3f} ({int(best.dx_px[r])}, {int(best.dy_px[r])})" for r in z.index) + ".", ""]
    if (res / "loro_detail.csv").exists():
        d = pd.read_csv(res / "loro_detail.csv")
        for pool, title in (("wp1", "WP1's pixel pools (pixels the v3 label defines), the same pixels in all four cells"),
                            ("native", "Pools redrawn from the pixels the v4.0 label defines")):
            dd = d[d["pool"] == pool]
            if dd.empty:
                continue
            out += [f"## LORO logistic regression, mangrove IoU: {title}", "",
                    "Mean over the held-out regions, ± sd over seeds.", "",
                    "`v4`: v4.0 labels with the pixels only v3.0 calls mangrove left out of training; "
                    "`v4n`: the same pixels kept as not mangrove.", "",
                    "| features | train v3, test v3 | train v4, test v3 | train v4n, test v3 | train v3, test v4 | "
                    "train v4, test v4 | train v4n, test v4 |",
                    "|---|---|---|---|---|---|---|"]
            combos = [("v3", "v3"), ("v4", "v3"), ("v4n", "v3"), ("v3", "v4"), ("v4", "v4"), ("v4n", "v4")]
            for f in FEATURES:
                cells = []
                for tl, te in combos:
                    g = dd[(dd.features == f) & (dd.train_labels == tl) & (dd.test_labels == te)]
                    s = g.groupby("seed").mangrove_iou.mean()
                    cells.append(f"{s.mean():.3f} ± {s.std():.3f}" if len(s) > 1 else f"{s.mean():.3f}" if len(s) else "")
                out.append(f"| {FEATURES[f]['label']} | " + " | ".join(cells) + " |")
            out += ["", "Per held-out region (mean over seeds): IoU, with precision / recall in the last four columns "
                    "for the matched cells.", "",
                    "| region | features | v3→v3 | v4→v3 | v4n→v3 | v3→v4 | v4→v4 | v4n→v4 | v3→v3 P / R | v4→v4 P / R | v4n→v4 P / R |",
                    "|---|---|---|---|---|---|---|---|---|---|---|"]
            for region in sorted(dd.region.unique()):
                for f in FEATURES:
                    g = dd[(dd.region == region) & (dd.features == f)]
                    if g.empty:
                        continue
                    m = g.groupby(["train_labels", "test_labels"])[["mangrove_iou", "mangrove_precision", "mangrove_recall"]].mean()
                    v = lambda tl, te: f"{m.loc[(tl, te), 'mangrove_iou']:.3f}" if (tl, te) in m.index else ""
                    pr = lambda tl, te: (f"{m.loc[(tl, te), 'mangrove_precision']:.2f} / {m.loc[(tl, te), 'mangrove_recall']:.2f}"
                                         if (tl, te) in m.index else "")
                    out.append(f"| {region} | {FEATURES[f]['label']} | " + " | ".join(v(*c) for c in combos)
                               + f" | {pr('v3', 'v3')} | {pr('v4', 'v4')} | {pr('v4n', 'v4')} |")
            out.append("")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=["fetch", "agree", "loro", "summarize", "report"])
    ap.add_argument("--chips-dir", default=str(SHARED_CHIPS))
    ap.add_argument("--data-dir", default=str(PKG / "data"))
    ap.add_argument("--pools-dir", default=str(WP1_POOLS))
    ap.add_argument("--features", nargs="*", default=list(FEATURES))
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--holdouts", nargs="*")
    ap.add_argument("--native", action="store_true", help="pools redrawn from the v4.0 label's pixels")
    ap.add_argument("--variants", nargs="*", default=["v3", "v4"], choices=list(VARIANTS),
                    help="training labels to fit (each run file holds one set of variants)")
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--wandb", action="store_true")
    a = ap.parse_args()
    sys.path.insert(0, str(PKG.parents[1] / "src"))
    if a.step == "fetch":
        RESULTS.mkdir(parents=True, exist_ok=True)
        fetch(a.chips_dir, a.data_dir).to_csv(RESULTS / "tiles.csv", index=False)
    elif a.step == "agree":
        out = agree(a.chips_dir, a.data_dir)
        print(out["agreement"].round(3).to_string(index=False))
    elif a.step == "loro":
        limit_threads(a.threads)
        for f in a.features:
            for s in a.seeds:
                run_job(f, s, a.chips_dir, a.data_dir, a.pools_dir, a.native, holdouts=a.holdouts,
                        wandb=a.wandb, variants=tuple(a.variants))
        summarize()
    elif a.step == "summarize":
        summarize()
    else:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stdout.write(report())


if __name__ == "__main__":
    main()
