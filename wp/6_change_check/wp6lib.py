"""Pure helpers for WP6 (no Earth Engine, no torch): strata, allocation, design-weighted
precision / recall with bootstrap intervals, labeller agreement, tide statistics.
Tested on synthetic data in tests/test_wp6.py."""
import numpy as np
import pandas as pd

M, TF, WATER = 0, 2, 3          # class indices (mangrove_embed.change): mangrove, tidal flat, water
STRATA = ("mangrove_loss", "mangrove_gain", "intertidal_change", "other_change",   # detected change
          "tide_flip", "stable_flagged", "stable_moved", "stable_mangrove", "stable_other")
DETECTED = STRATA[:4]
# pixels per region and stratum (40 per region; shortfalls are handed to the other strata)
ALLOC = dict(mangrove_loss=7, mangrove_gain=5, intertidal_change=5, other_change=5, tide_flip=4,
             stable_flagged=3, stable_moved=3, stable_mangrove=4, stable_other=4)
SUMMARY_COLS = ["package", "model", "features", "split", "region", "seed", "n_labels", "metric",
                "value", "commit", "date", "notes"]


def assign_strata(c0, c1, raw0, raw1, f_next, cos, moved_q=0.05):
    """Stratum index (into STRATA) per pixel.
    c0, c1      classifier class before / after, water already merged into tidal flat
    raw0, raw1  the same without merging (to find tidal flat <-> water flips)
    f_next      forecast class for the after year (from the two years before it)
    cos         cosine similarity of the before / after embeddings
    Detected change (c0 != c1) is split by transition type; pixels without detected change are
    split into tide flips (raw classes swap between tidal flat and water), forecast-flagged
    (forecast class differs from the current class), moved (lowest `moved_q` share of cosine among
    the remaining stable pixels: where a missed change is most likely), stable mangrove, other."""
    c0, c1, raw0, raw1, f_next = (np.asarray(a).astype(int) for a in (c0, c1, raw0, raw1, f_next))
    cos = np.asarray(cos, float)
    s = np.full(c0.shape, -1, int)
    det = c0 != c1
    s[det & (c0 == M)] = 0
    s[det & (c1 == M)] = 1
    s[det & (s < 0) & ((c0 == TF) | (c1 == TF))] = 2
    s[det & (s < 0)] = 3
    tidal = np.isin(raw0, (TF, WATER)) & np.isin(raw1, (TF, WATER)) & (raw0 != raw1)
    s[~det & tidal] = 4
    s[(s < 0) & (f_next != c0)] = 5
    rest = s < 0
    if rest.any():
        s[rest & (cos <= np.quantile(cos[rest], moved_q))] = 6
    s[(s < 0) & (c0 == M)] = 7
    s[s < 0] = 8
    return s


def allocate(avail, alloc=ALLOC):
    """Sample size per stratum for one region: `alloc`, capped by what exists; the shortfall goes
    to the strata that still have pixels, one at a time, in STRATA order (repeated)."""
    n = {k: min(alloc[k], int(avail.get(k, 0))) for k in STRATA}
    short = sum(alloc.values()) - sum(n.values())
    while short > 0:
        room = [k for k in STRATA if avail.get(k, 0) > n[k]]
        if not room:
            break
        for k in room:
            if short == 0:
                break
            n[k] += 1
            short -= 1
    return n


def wilson(k, n, z=1.96):
    """Wilson score interval for a proportion (unweighted)."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def pr_point(pred, truth, w):
    """Design-weighted precision, recall, and the population shares behind them."""
    pred, truth, w = np.asarray(pred, bool), np.asarray(truth, bool), np.asarray(w, float)
    tp, pp, tt = (w * (pred & truth)).sum(), (w * pred).sum(), (w * truth).sum()
    return dict(precision=tp / pp if pp > 0 else np.nan, recall=tp / tt if tt > 0 else np.nan,
                pred_share=pp / w.sum(), true_share=tt / w.sum())


def weighted_pr(df, pred, truth, weight="weight", cell=("region", "stratum"), n_boot=2000, seed=0):
    """Precision and recall of boolean column `pred` against boolean column `truth` for a
    stratified sample: each row stands for `weight` population pixels. 95% intervals from a
    stratified bootstrap (rows resampled with replacement inside every sampling cell).
    -> dict(precision, recall, pred_share, true_share, *_lo, *_hi, n, n_pred, n_true)."""
    out = pr_point(df[pred], df[truth], df[weight])
    out.update(n=len(df), n_pred=int(df[pred].sum()), n_true=int(df[truth].sum()))
    rng = np.random.default_rng(seed)
    groups = [g.index.values for _, g in df.groupby(list(cell), sort=True)]
    p, t, w = df[pred].values.astype(bool), df[truth].values.astype(bool), df[weight].values.astype(float)
    pos = {ix: i for i, ix in enumerate(df.index)}
    groups = [np.array([pos[i] for i in g]) for g in groups]
    boots = {k: [] for k in ("precision", "recall", "true_share")}
    for _ in range(n_boot):
        pick = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        b = pr_point(p[pick], t[pick], w[pick])
        for k in boots:
            boots[k].append(b[k])
    for k, v in boots.items():
        v = np.asarray(v, float)
        v = v[np.isfinite(v)]
        out[f"{k}_lo"], out[f"{k}_hi"] = (np.percentile(v, [2.5, 97.5]) if len(v) else (np.nan, np.nan))
    return out


def weighted_ap(score, truth, w):
    """Average precision with sample weights (sklearn), nan when one class is missing."""
    from sklearn.metrics import average_precision_score
    truth = np.asarray(truth, bool)
    if truth.all() or not truth.any():
        return float("nan")
    return float(average_precision_score(truth, score, sample_weight=w))


def boot_ap_diff(df, a, b, truth, weight="weight", cell=("region", "stratum"), n_boot=2000, seed=0):
    """Weighted AP of score columns a and b, and a stratified-bootstrap 95% interval for each and
    for a - b."""
    rng = np.random.default_rng(seed)
    pos = {ix: i for i, ix in enumerate(df.index)}
    groups = [np.array([pos[i] for i in g.index]) for _, g in df.groupby(list(cell), sort=True)]
    A, B, t, w = df[a].values, df[b].values, df[truth].values.astype(bool), df[weight].values.astype(float)
    rows = []
    for _ in range(n_boot):
        pick = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        rows.append((weighted_ap(A[pick], t[pick], w[pick]), weighted_ap(B[pick], t[pick], w[pick])))
    r = np.array(rows)
    r = r[np.isfinite(r).all(1)]
    q = lambda v: tuple(np.percentile(v, [2.5, 97.5])) if len(v) else (np.nan, np.nan)
    return dict(a=weighted_ap(A, t, w), b=weighted_ap(B, t, w), a_ci=q(r[:, 0]), b_ci=q(r[:, 1]),
                diff_ci=q(r[:, 0] - r[:, 1]), base_rate=float((w * t).sum() / w.sum()))


def cohen_kappa(a, b):
    """Cohen's kappa for two label vectors (any hashable labels)."""
    a, b = np.asarray(a), np.asarray(b)
    cats = sorted(set(a) | set(b), key=str)
    po = float((a == b).mean())
    pe = sum(float((a == c).mean()) * float((b == c).mean()) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def tide_stats(height, weight=None):
    """Summary of tide heights (m) at a set of acquisitions -> dict(mean, p10, p90, std, n).
    weight (e.g. clear-sky fraction of each scene) gives a weighted mean and weighted quantiles."""
    h = np.asarray(height, float)
    w = np.ones_like(h) if weight is None else np.asarray(weight, float)
    ok = np.isfinite(h) & np.isfinite(w) & (w > 0)
    h, w = h[ok], w[ok]
    if not len(h):
        return dict(mean=np.nan, p10=np.nan, p90=np.nan, std=np.nan, n=0)
    o = np.argsort(h)
    cw = (np.cumsum(w[o]) - 0.5 * w[o]) / w.sum()
    mean = float((h * w).sum() / w.sum())
    return dict(mean=mean, p10=float(np.interp(0.1, cw, h[o])), p90=float(np.interp(0.9, cw, h[o])),
                std=float(np.sqrt((w * (h - mean) ** 2).sum() / w.sum())), n=int(len(h)))


def summary_rows(rows, commit, date, package="wp6"):
    """Rows (dicts with model, features, split, region, seed, n_labels, metric, value, notes) ->
    DataFrame with the team's summary.csv columns."""
    df = pd.DataFrame(rows)
    df["package"], df["commit"], df["date"] = package, commit, date
    for c in SUMMARY_COLS:
        if c not in df:
            df[c] = ""
    return df[SUMMARY_COLS]
