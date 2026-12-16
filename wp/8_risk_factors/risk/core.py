"""Pure-numpy analysis of per-pixel monthly index series. No Earth Engine in this file.

Conventions: `x` is float [N, T] (pixels by months, NaN = no clear look), `months` is a list of
"YYYY-MM" strings of length T, consecutive. An event is given by the month it happened in.
"""
import numpy as np


def month_list(start, end):
    """Consecutive "YYYY-MM" strings from start to end, both included."""
    y, m = map(int, start.split("-"))
    y1, m1 = map(int, end.split("-"))
    out = []
    while (y, m) <= (y1, m1):
        out.append(f"{y:04d}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def moy(months):
    return np.array([int(s[5:7]) - 1 for s in months])


def year_of(months):
    return np.array([int(s[:4]) for s in months])


def climatology(x, months, exclude=None):
    """Per-pixel median for each month of the year, [N, 12]. `exclude` is a bool [T] of months
    left out (for example the year after a storm)."""
    m = moy(months)
    keep = np.ones(len(months), bool) if exclude is None else ~np.asarray(exclude)
    out = np.full((x.shape[0], 12), np.nan, np.float32)
    for k in range(12):
        sel = (m == k) & keep
        if sel.any():
            with np.errstate(all="ignore"):
                out[:, k] = _nanmedian(x[:, sel])
    return out


def _nanmedian(a):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(a, axis=1)


def _nanmean(a, axis=1, min_n=1):
    n = np.isfinite(a).sum(axis)
    s = np.nansum(a, axis)
    return np.where(n >= min_n, s / np.maximum(n, 1), np.nan)


def anomaly(x, months, clim=None, exclude=None):
    """x minus the pixel's own month-of-year median."""
    if clim is None:
        clim = climatology(x, months, exclude)
    return x - clim[:, moy(months)]


def annual_mean(a, months, min_months=4):
    """Mean per calendar year, [N, Y]; NaN where a year has fewer than min_months values."""
    yrs = year_of(months)
    years = np.unique(yrs)
    return years, np.stack([_nanmean(a[:, yrs == y], 1, min_months) for y in years], 1)


def theil_sen(y, t, min_n=5, chunk=20000):
    """Median of pairwise slopes per row of y [N, Y] against t [Y]; NaN-aware."""
    t = np.asarray(t, float)
    i, j = np.triu_indices(len(t), 1)
    dt = t[j] - t[i]
    out = np.full(y.shape[0], np.nan, np.float32)
    for s in range(0, y.shape[0], chunk):
        yy = y[s:s + chunk]
        sl = (yy[:, j] - yy[:, i]) / dt
        ok = np.isfinite(yy).sum(1) >= min_n
        out[s:s + chunk] = np.where(ok, _nanmedian(sl), np.nan)
    return out


def _window(months, event_month, lo, hi):
    """Bool [T]: months event+lo .. event+hi (inclusive). Empty if the window leaves the data."""
    k = months.index(event_month)
    sel = np.zeros(len(months), bool)
    if k + lo < 0 or k + hi >= len(months):
        return sel
    sel[k + lo:k + hi + 1] = True
    return sel


WINDOWS = {"pre": (-3, -1), "post": (1, 4), "later": (10, 13)}


def event_effect(x, months, event_month, windows=WINDOWS, clim_gap=13):
    """Per-pixel change in the seasonally adjusted index around an event month.

    The climatology leaves out the event month and the clim_gap months after it. Returns a dict
    with `post` and `later` (window mean anomaly minus pre-window mean anomaly, NaN where a
    window has no clear look) and `pre` (the pre-window mean of the raw index).
    The event month itself is in no window: its monthly median mixes before and after."""
    k = months.index(event_month)
    ex = np.zeros(len(months), bool)
    ex[k:k + clim_gap + 1] = True
    a = anomaly(x, months, exclude=ex)
    pre_sel = _window(months, event_month, *windows["pre"])
    out = {"pre": _nanmean(x[:, pre_sel]) if pre_sel.any() else np.full(len(x), np.nan)}
    pre = _nanmean(a[:, pre_sel]) if pre_sel.any() else np.full(len(x), np.nan)
    for w in ("post", "later"):
        sel = _window(months, event_month, *windows[w])
        out[w] = (_nanmean(a[:, sel]) - pre) if sel.any() else np.full(len(x), np.nan)
    return out


def placebo_months(months, event_month, all_event_months, windows=WINDOWS, guard=(-5, 5)):
    """The event's calendar month in every other year whose pre and post windows lie inside the
    data and that has no listed event within `guard` months (events up to 5 months before or
    after the placebo month would contaminate its windows)."""
    ev = [months.index(e) for e in all_event_months if e in months]
    out = []
    for i, s in enumerate(months):
        if s[5:] != event_month[5:] or s == event_month:
            continue
        if i + windows["pre"][0] < 0 or i + windows["post"][1] >= len(months):
            continue
        if any(guard[0] <= e - i <= guard[1] for e in ev):
            continue
        out.append(s)
    return out


def recovery(x, months, event_month, tol=0.05, run=3, pre=WINDOWS["pre"]):
    """Months until the seasonally adjusted index is back within `tol` of its pre-event level
    for `run` consecutive observed months. Returns (months_to_recover [N], observed_months):
    NaN = not recovered within the record. Only meaningful for pixels that dropped."""
    k = months.index(event_month)
    ex = np.zeros(len(months), bool)
    ex[k:] = True                                   # climatology from before the event only
    a = anomaly(x, months, exclude=ex)
    level = _nanmean(a[:, _window(months, event_month, *pre)])
    after = a[:, k + 1:] - level[:, None]
    ok = after >= -tol
    seen = np.isfinite(after)
    out = np.full(len(x), np.nan, np.float32)
    streak = np.zeros(len(x), int)
    for j in range(after.shape[1]):
        streak = np.where(seen[:, j], np.where(ok[:, j], streak + 1, 0), streak)
        hit = (streak >= run) & np.isnan(out)
        out[hit] = j + 1
    return out, after.shape[1]


def block_ids(lon, lat, deg=0.01):
    """Integer id of the deg x deg cell each point falls in (0.01 deg is about 1 km)."""
    a = np.floor(np.asarray(lon) / deg).astype(np.int64)
    b = np.floor(np.asarray(lat) / deg).astype(np.int64)
    return np.unique(np.stack([a, b], 1), axis=0, return_inverse=True)[1].ravel()


def block_bootstrap(stat, blocks, n_boot=500, seed=0, alpha=0.05):
    """Percentile interval of stat(index_array) when whole spatial blocks are resampled.
    Returns (estimate, lo, hi). Neighbouring pixels are not independent; blocks are."""
    blocks = np.asarray(blocks)
    idx = np.arange(len(blocks))
    est = stat(idx)
    uniq = np.unique(blocks)
    if len(uniq) < 2:
        return est, np.nan, np.nan
    members = [idx[blocks == u] for u in uniq]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        vals.append(stat(np.concatenate([members[p] for p in pick])))
    lo, hi = np.nanpercentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return est, float(lo), float(hi)


def med(v):
    return lambda i: float(np.nanmedian(v[i])) if np.isfinite(v[i]).any() else np.nan


def share(mask, valid=None):
    """Percent of valid pixels where mask is true, as a bootstrap statistic."""
    valid = np.ones(len(mask), bool) if valid is None else valid

    def f(i):
        n = valid[i].sum()
        return float(100 * (mask[i] & valid[i]).sum() / n) if n else np.nan
    return f


def cosine_distance(a, b):
    num = (a * b).sum(-1)
    den = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    return 1 - num / np.where(den > 0, den, np.nan)


def linear_cover(index, bare, full):
    """Two-endmember cover estimate: 0 at the bare value, 1 at the full-canopy value."""
    return np.clip((index - bare) / (full - bare), 0, 1)


def best_threshold(score, truth):
    """Threshold on `score` that maximises IoU against bool `truth`. Returns (threshold, iou)."""
    ok = np.isfinite(score)
    s, t = score[ok], truth[ok]
    best = (np.nan, -1.0)
    for q in np.unique(np.round(np.quantile(s, np.linspace(0.02, 0.98, 97)), 3)):
        p = s >= q
        union = (p | t).sum()
        iou = (p & t).sum() / union if union else 0.0
        if iou > best[1]:
            best = (float(q), float(iou))
    return best


def binary_scores(pred, truth):
    tp, fp, fn = (pred & truth).sum(), (pred & ~truth).sum(), (~pred & truth).sum()
    return dict(iou=tp / max(tp + fp + fn, 1), precision=tp / max(tp + fp, 1),
                recall=tp / max(tp + fn, 1))
