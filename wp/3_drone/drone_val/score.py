"""Step 5: score the maps and the 2020 training labels against the drone fractions.

Truth: fractional cover of the drone classes per 10 m pixel (aggregate.py), only on pixels fully
covered by labelled drone pixels. A pixel is positive for a class when its fraction >= t, for
t in 0.3, 0.5, 0.7. Prediction: the model's argmax class on the site's flight-year embedding
(models are trained on 2020 labels and embeddings and applied to that year unchanged).

Masks (both documented in README.md; every table also has the unmasked rows)
  stable         mangrove only: the reference map (pooled logreg, seed 0) gives the same
                 mangrove / not-mangrove answer in every one of the site's stable_years
  no_intertidal  water only: drops pixels that JRC calls seasonal water (1-9 months), that
                 GWL_FCS30 calls tidal flat in the flight year, or that the 2020 label calls
                 tidal flat or seasonal water

Outputs in results/ (aggregate metrics only):
  summary.csv            team format, primary masks, flight-year embedding
  iou_by_threshold.csv   mean and sd over seeds of every metric, all masks and embedding years
  detail.csv             the per-seed rows behind it
  fraction_mae.csv       fraction-cover MAE and bias per site and class
  narrow_roads.csv       built-up detection on narrow vs wide road pixels
  attribution.csv        model error vs label error for mangrove
  confusion.csv          drone dominant class vs label / predicted class
  shift_check.csv        registration check: agreement vs a shift of the map by whole pixels
  per_chunk.csv          mangrove IoU per chunk (site heterogeneity)
  scored_pixels.csv      how many 10 m pixels each mask keeps

    python -m drone_val.score
"""
import argparse
import datetime
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .aggregate import ROAD, fractions, full_cover
from .common import (DRONE_CLASSES, HERE, SUMMARY_COLUMNS, TARGETS, THRESHOLDS, binary_metrics,
                    load_config)

sys.path.insert(0, str(HERE.parents[1] / "src"))
MODEL_NAMES = ["mangrove", "salt_marsh", "tidal_flat", "water", "seasonal_water", "built_up",
               "barren", "coastal_forest", "cropland", "herbaceous_wetland", "other_land"]
IGNORE = 255
REFERENCE = ("pooled", "logreg", 0)   # map that defines the "stable" mask
PRIMARY_MASK = {"mangrove": "stable", "water": "no_intertidal"}


# ------------------------------------------------------------------ data
def load_site(data_dir, site, cfg):
    """Scored pixels of one site as flat arrays (dict). Cells covered by two chunks are kept once.
    Also returns the per-chunk 2-D pieces for the registration check."""
    s = cfg["sites"][site]
    pad = cfg["pad_px"]
    years = sorted(set(s["stable_years"]) | {s["year"], cfg["label_year"]})
    cols = {k: [] for k in ["chunk", "x", "y", "frac", "narrow", "aux_keys"]}
    emb = {y: [] for y in years}
    aux = {}
    pieces, seen = [], set()
    for f in sorted((Path(data_dir) / "agg" / site).glob("*.npz")):
        agg = dict(np.load(f))
        full = full_cover(agg)
        h, w = full.shape
        xs = agg["x0"] + 10.0 * np.arange(w)
        ys = agg["y1"] - 10.0 * np.arange(h)
        X, Y = np.meshgrid(xs, ys)
        new = np.array([(x, y) not in seen for x, y in zip(X[full], Y[full])], bool)
        seen.update(zip(X[full][new], Y[full][new]))
        keep = full.copy()
        keep[full] = new
        fr = fractions(agg)
        a = np.load(Path(data_dir) / "ee" / site / f"{f.stem}_aux.npz")
        inner = (slice(pad, pad + h), slice(pad, pad + w))
        e = {y: np.load(Path(data_dir) / "ee" / site / f"{f.stem}_emb{y}.npz") for y in years}
        keep &= np.all([e[y]["valid"][inner] for y in years], 0)
        cols["chunk"].append(np.full(keep.sum(), f.stem))
        cols["x"].append(X[keep]); cols["y"].append(Y[keep])
        cols["frac"].append(fr[:, keep].T)
        cols["narrow"].append((agg["narrow"] / np.maximum(agg["n_px"], 1))[keep])
        for y in years:
            emb[y].append(e[y]["x"][(slice(None),) + inner][:, keep].T.astype(np.float32))
        for k in a.files:
            aux.setdefault(k, []).append(a[k][inner][keep])
        pieces.append(dict(chunk=f.stem, keep=keep, frac=fr, pad=pad,
                           emb=e[s["year"]]["x"].astype(np.float32)))
    out = dict(chunk=np.concatenate(cols["chunk"]), x=np.concatenate(cols["x"]),
               y=np.concatenate(cols["y"]), frac=np.concatenate(cols["frac"]),
               narrow=np.concatenate(cols["narrow"]),
               emb={y: np.concatenate(v) for y, v in emb.items()},
               aux={k: np.concatenate(v) for k, v in aux.items()}, pieces=pieces)
    return out


def intertidal(aux, label_year=2020):
    gwl = next(v for k, v in aux.items() if k.startswith("gwl"))
    lab = aux[f"class{label_year}"]
    seas = aux["seasonality"]
    return ((seas >= 1) & (seas <= 9)) | (gwl == 187) | np.isin(lab, (3, 5))


def knn_proba_gpu(model, X, batch=1024):
    """predict_proba of a fitted cosine KNeighborsClassifier (uniform weights) on the GPU: the same
    votes as scikit-learn, without its all-core brute-force search."""
    import torch
    dev = "cuda"
    T = torch.nn.functional.normalize(torch.as_tensor(np.asarray(model._fit_X), dtype=torch.float32,
                                                      device=dev), dim=1)
    y = torch.as_tensor(np.asarray(model._y), device=dev).long()
    k, nc = model.n_neighbors, len(model.classes_)
    out = []
    for i in range(0, len(X), batch):
        q = torch.nn.functional.normalize(torch.as_tensor(X[i:i + batch], dtype=torch.float32,
                                                          device=dev), dim=1)
        idx = (q @ T.T).topk(k, dim=1).indices
        out.append(torch.nn.functional.one_hot(y[idx], nc).float().mean(1).cpu().numpy())
    return np.concatenate(out)


def model_proba(model, X):
    from sklearn.neighbors import KNeighborsClassifier
    if isinstance(model, KNeighborsClassifier) and model.metric == "cosine" and model.weights == "uniform":
        try:
            import torch
            if torch.cuda.is_available():
                return knn_proba_gpu(model, X)
        except ImportError:
            pass
        model.set_params(n_jobs=3)
    return model.predict_proba(X)


def predict(bundle, X):
    """(argmax class [N], proba [N, 11] in class order 1..11)."""
    p = model_proba(bundle["model"], X)
    full = np.zeros((len(X), len(MODEL_NAMES)), np.float32)
    full[:, np.asarray(bundle["classes"]) - 1] = p
    return full.argmax(1) + 1, full


def target_truth(frac, target):
    return frac[:, list(TARGETS[target]["drone"])].sum(1)


# ------------------------------------------------------------------ scoring
def score_map(pred_class, proba, frac, masks, tuned=None):
    """Rows of metrics for one map on one site. pred_class [N] in 1..11 (255 = no label),
    proba [N, 11] or None, masks {name: bool [N]}; tuned = (p_mangrove, threshold) or None."""
    rows = []
    known = pred_class != IGNORE
    for target, spec in TARGETS.items():
        f = target_truth(frac, target)
        hard = np.isin(pred_class, spec["model"])
        variants = [("all", masks["all"])]
        if target in PRIMARY_MASK:
            variants.append((PRIMARY_MASK[target], masks[PRIMARY_MASK[target]]))
        for mname, m in variants:
            m = m & known
            if not m.any():
                continue
            decisions = [("argmax", hard)]
            if target == "mangrove" and tuned is not None:
                decisions.append(("tuned", tuned[0] >= tuned[1]))
            for dname, d in decisions:
                for t in THRESHOLDS:
                    b = binary_metrics(f[m] >= t, d[m])
                    rows.append(dict(target=target, mask=mname, decision=dname, threshold=t, **b))
            mae = dict(target=target, mask=mname, decision="fraction", threshold=np.nan,
                       n=int(m.sum()), mean_drone_frac=float(f[m].mean()),
                       mae_hard=float(np.abs(hard[m] - f[m]).mean()),
                       bias_hard=float(hard[m].mean() - f[m].mean()))
            if proba is not None:
                p = proba[:, np.asarray(spec["model"]) - 1].sum(1)
                mae.update(mae_prob=float(np.abs(p[m] - f[m]).mean()),
                           bias_prob=float(p[m].mean() - f[m].mean()))
            rows.append(mae)
    return rows


def narrow_road_rows(pred_class, frac, narrow):
    """Built-up detection rate on pixels whose road cover is mostly narrow vs mostly wide road."""
    built = pred_class == 6
    known = pred_class != IGNORE
    road = frac[:, ROAD]
    is_narrow = narrow >= 0.5 * road
    rows = []
    for t in (0.1,) + THRESHOLDS:
        for g, sel in (("narrow", is_narrow), ("wide", ~is_narrow)):
            m = known & (road >= t) & sel
            rows.append(dict(group=g, min_road_frac=t, n=int(m.sum()),
                             mean_road_frac=float(road[m].mean()) if m.any() else np.nan,
                             built_up_rate=float(built[m].mean()) if m.any() else np.nan))
    m = known & (frac[:, [6, ROAD]].sum(1) < 0.01)
    rows.append(dict(group="no_road_or_building", min_road_frac=0.0, n=int(m.sum()),
                     mean_road_frac=float(road[m].mean()) if m.any() else np.nan,
                     built_up_rate=float(built[m].mean()) if m.any() else np.nan))
    return rows


def attribution(model_class, label_class, frac, mask, t=0.5):
    """Mangrove: who is wrong where, on pixels where the label is defined."""
    m = mask & (label_class != IGNORE)
    d = target_truth(frac, "mangrove")[m] >= t
    lab, mod = label_class[m] == 1, model_class[m] == 1
    lab_wrong, mod_wrong = lab != d, mod != d
    n = lambda a: int(a.sum())
    return dict(threshold=t, n=int(m.sum()), n_drone_mangrove=n(d),
                model_iou_vs_drone=binary_metrics(d, mod)["iou"],
                label_iou_vs_drone=binary_metrics(d, lab)["iou"],
                model_iou_vs_label=binary_metrics(lab, mod)["iou"],
                label_wrong=n(lab_wrong), model_wrong=n(mod_wrong),
                both_wrong=n(lab_wrong & mod_wrong),
                model_right_label_wrong=n(lab_wrong & ~mod_wrong),
                model_wrong_label_right=n(~lab_wrong & mod_wrong),
                label_false_mangrove=n(lab & ~d), label_missed_mangrove=n(~lab & d),
                model_false_mangrove=n(mod & ~d), model_missed_mangrove=n(~mod & d))


def confusion_rows(pred_class, frac, mask):
    """Drone dominant class (fraction >= 0.5, else 'mixed') vs map class."""
    dom = np.where(frac[:, 1:].max(1) >= 0.5, frac[:, 1:].argmax(1) + 1, 0)
    rows = []
    for dv in range(0, 9):
        for pv in list(range(1, 12)) + [IGNORE]:
            n = int((mask & (dom == dv) & (pred_class == pv)).sum())
            if n:
                rows.append(dict(drone_class=DRONE_CLASSES.get(dv, "mixed"),
                                 map_class=MODEL_NAMES[pv - 1] if pv != IGNORE else "masked", n=n))
    return rows


def shift_rows(pieces, bundle, max_shift=2, t=0.5):
    """Mangrove IoU between drone (frac >= t) and the map moved by (dx, dy) whole pixels."""
    tp = np.zeros((2 * max_shift + 1,) * 2); un = np.zeros_like(tp)
    for pc in pieces:
        c, hp, wp = pc["emb"].shape
        cls, _ = predict(bundle, pc["emb"].reshape(c, -1).T)
        pred = (cls == 1).reshape(hp, wp)
        pad = pc["pad"]
        h, w = pc["keep"].shape
        truth = np.nan_to_num(pc["frac"][1]) >= t
        for i, dy in enumerate(range(-max_shift, max_shift + 1)):
            for j, dx in enumerate(range(-max_shift, max_shift + 1)):
                p = pred[pad + dy:pad + dy + h, pad + dx:pad + dx + w]
                k = pc["keep"]
                tp[i, j] += (p & truth & k).sum(); un[i, j] += ((p | truth) & k).sum()
    return [dict(dx_px=dx, dy_px=dy, mangrove_iou=float(tp[i, j] / max(un[i, j], 1)))
            for i, dy in enumerate(range(-max_shift, max_shift + 1))
            for j, dx in enumerate(range(-max_shift, max_shift + 1))]


# ------------------------------------------------------------------ driver
def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=HERE,
                                       text=True).strip()
    except Exception:
        return ""


def summarise(detail):
    keys = ["site", "source", "split", "model", "emb_year", "target", "mask", "decision", "threshold"]
    val = [c for c in ["iou", "precision", "recall", "balanced_accuracy", "mae_hard", "mae_prob",
                       "bias_hard", "bias_prob", "mean_drone_frac"] if c in detail]
    g = detail.groupby(keys, dropna=False)
    out = g[val].mean().add_suffix("_mean").join(g[val].std().add_suffix("_sd"))
    out["n_seeds"] = g.size()
    out = out.join(g[["n", "n_pos"]].first())
    return out.reset_index()


def to_summary(detail, commit, date):
    """Team-format rows: primary masks, flight-year embedding (or the label rows)."""
    prim = detail[(detail["mask"] == detail["target"].map(PRIMARY_MASK).fillna("all"))
                  & detail["primary_year"]]
    rows = []
    for r in prim.itertuples():
        base = dict(package="wp3_drone", model=r.model, features=r.features, split=r.split,
                    region=r.site, seed="" if pd.isna(r.seed) else int(r.seed), n_labels=r.n,
                    commit=commit, date=date)
        note = f"mask={r.mask}; truth=drone fraction"
        if r.decision == "fraction":
            for m in ("mae_hard", "mae_prob"):
                v = getattr(r, m, np.nan)
                if not pd.isna(v):
                    rows.append(dict(base, metric=f"{r.target}_frac_{m}", value=v, notes=note))
        else:
            sfx = "" if r.decision == "argmax" else "_tuned"
            note_t = f"{note}>={r.threshold}; decision={r.decision}; n_pos={r.n_pos}"
            rows.append(dict(base, metric=f"{r.target}_iou{sfx}_f{r.threshold}", value=r.iou,
                             notes=note_t))
            if r.decision == "argmax":
                rows.append(dict(base, metric=f"{r.target}_balanced_accuracy_f{r.threshold}",
                                 value=r.balanced_accuracy, notes=note_t))
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def run(cfg, data_dir, results_dir, models=None, sites=None, write=True):
    """models: {(split, name, seed): bundle}; default loads data/models/*.joblib."""
    data_dir, results_dir = Path(data_dir), Path(results_dir)
    if models is None:
        import joblib
        models = {}
        for f in sorted((data_dir / "models").glob("*.joblib")):
            b = joblib.load(f)
            split = f"holdout_{b['holdout']}" if b["holdout"] else "pooled"
            models[(split, b["name"], b["seed"])] = b
    if REFERENCE not in models:
        raise SystemExit(f"reference model {REFERENCE} missing: run train_models.py first")
    ly = cfg["label_year"]
    T = {k: [] for k in ["detail", "narrow", "attr", "conf", "shift", "chunk", "px"]}
    for site in sites or list(cfg["sites"]):
        s = cfg["sites"][site]
        if not (data_dir / "agg" / site).exists():
            continue
        d = load_site(data_dir, site, cfg)
        n = len(d["x"])
        ref = np.stack([predict(models[REFERENCE], d["emb"][y])[0] == 1 for y in s["stable_years"]])
        tidal = intertidal(d["aux"], ly)
        masks = dict(all=np.ones(n, bool), stable=ref.min(0) == ref.max(0), no_intertidal=~tidal)
        lab = {y: d["aux"][f"class{y}"].astype(int) for y in (ly, s["year"])
               if f"class{y}" in d["aux"]}
        for mk, m in masks.items():
            T["px"].append(dict(site=site, mask=mk, n=int(m.sum()), share=float(m.mean()),
                                **{f"labels_{y}_defined": int((m & (l != IGNORE)).sum())
                                   for y, l in lab.items()}))
        tag = dict(site=site)
        # --- the training labels themselves
        for y, l in lab.items():
            src = dict(tag, source="labels", split="none", model=f"labels_{y}", seed=np.nan,
                       emb_year=y, features="global_products", primary_year=True)
            T["detail"] += [dict(src, **r) for r in score_map(l, None, d["frac"], masks)]
            T["narrow"] += [dict(src, **r) for r in narrow_road_rows(l, d["frac"], d["narrow"])]
            T["conf"] += [dict(src, **r) for r in confusion_rows(l, d["frac"], masks["all"])]
            for c in np.unique(d["chunk"]):
                cm = (d["chunk"] == c) & (l != IGNORE)
                b = binary_metrics(target_truth(d["frac"], "mangrove")[cm] >= 0.5, l[cm] == 1)
                T["chunk"].append(dict(src, chunk=c, **b))
        # --- the models
        wanted = {f"holdout_{s['holdout']}", "pooled"}
        for (split, name, seed), b in sorted(models.items()):
            if split not in wanted:
                continue
            for y in sorted({s["year"], ly} | set(s.get("extra_years", []))):
                cls, proba = predict(b, d["emb"][y])
                src = dict(tag, source="model", split=split, model=name, seed=seed, emb_year=y,
                           features=f"alphaearth_{y}", primary_year=y == s["year"])
                T["detail"] += [dict(src, **r) for r in score_map(
                    cls, proba, d["frac"], masks, tuned=(proba[:, 0], b["threshold"]))]
                if y != s["year"]:
                    continue
                T["narrow"] += [dict(src, **r) for r in narrow_road_rows(cls, d["frac"], d["narrow"])]
                for t in THRESHOLDS:
                    T["attr"].append(dict(src, **attribution(cls, lab[ly], d["frac"], masks["all"], t)))
                if seed == 0 and name == "logreg":
                    T["conf"] += [dict(src, **r) for r in confusion_rows(cls, d["frac"], masks["all"])]
                    T["shift"] += [dict(src, **r) for r in shift_rows(d["pieces"], b)]
                for c in np.unique(d["chunk"]):
                    cm = d["chunk"] == c
                    bm = binary_metrics(target_truth(d["frac"], "mangrove")[cm] >= 0.5, cls[cm] == 1)
                    T["chunk"].append(dict(src, chunk=c, **bm))
    detail = pd.DataFrame(T["detail"])
    out = dict(detail=detail, iou_by_threshold=summarise(detail),
               fraction_mae=summarise(detail[detail.decision == "fraction"]).dropna(axis=1, how="all"),
               narrow_roads=pd.DataFrame(T["narrow"]), attribution=pd.DataFrame(T["attr"]),
               confusion=pd.DataFrame(T["conf"]), shift_check=pd.DataFrame(T["shift"]),
               per_chunk=pd.DataFrame(T["chunk"]), scored_pixels=pd.DataFrame(T["px"]),
               summary=to_summary(detail, git_commit(), datetime.date.today().isoformat()))
    out["iou_by_threshold"] = out["iou_by_threshold"][out["iou_by_threshold"].decision != "fraction"] \
        .dropna(axis=1, how="all")
    if write:
        results_dir.mkdir(parents=True, exist_ok=True)
        for k, df in out.items():
            df.drop(columns=["primary_year"], errors="ignore").to_csv(
                results_dir / f"{k}.csv", index=False, float_format="%.4f")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config")
    ap.add_argument("--data-dir")
    ap.add_argument("--results-dir")
    a = ap.parse_args()
    cfg = load_config(a.config)
    out = run(cfg, a.data_dir or HERE / cfg["data_dir"], a.results_dir or HERE / cfg["results_dir"])
    t = out["iou_by_threshold"]
    show = t[(t.emb_year.isin([cfg["sites"][s]["year"] for s in cfg["sites"]]) | (t.source == "labels"))
             & (t.decision == "argmax")]
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        print(show[["site", "split", "model", "target", "mask", "threshold", "iou_mean", "iou_sd",
                    "n", "n_pos"]].to_string(index=False))


if __name__ == "__main__":
    main()
