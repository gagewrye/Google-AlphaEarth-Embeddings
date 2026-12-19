"""Lead: retrain with mangrove labels restricted to pixels a canopy signal supports.

Canopy signal: NDVI of the 2020 Sentinel-2 annual median (Cloud Score+ masked) on the shared chip
grids, pulled by WP1 (read-only). It is global and independent of the drone data.

Steps (each a subcommand; run in this order):
  sample     per seed, draw training / validation / region-test pixels from the shared chips
             with their NDVI and MNDWI -> data/canopy/samples_s<seed>.npz
  threshold  fix the NDVI threshold from training-region labels only (seed 0 training pixels):
             the value that best separates label-mangrove pixels from label water, tidal flat,
             seasonal water and barren pixels (maximum Youden J) -> results/canopy/threshold.json.
             No drone label is read. Run and commit this before `run`.
  run        fit logreg and the regularized MLP for every label variant and split, score against
             the drone canopy target and against the original extent labels -> results/canopy/*.csv

Label variants
  original        the 2020 labels as they are
  mask@t          label-mangrove pixels with NDVI < t are dropped from training
  relabel@t       those pixels become water (MNDWI > 0) or tidal flat (otherwise)
Pixels with no NDVI (no clear Sentinel-2 observation) keep their label.

    python -m drone_val.canopy sample|threshold|run [--s2-dir DIR] [--chips-dir DIR]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .common import HERE, binary_metrics, load_config

sys.path.insert(0, str(HERE.parents[1] / "src"))
IGNORE = 255
MANGROVE, TIDAL_FLAT, WATER = 1, 3, 4
NON_VEG = (3, 4, 5, 7)          # tidal flat, water, seasonal water, barren
B3, B4, B8, B11 = 1, 2, 6, 8    # positions in WP1's S2 stack (B2,B3,B4,B5,B6,B7,B8,B8A,B11,B12,...)
S2_MARGIN = 64
SENSITIVITY = (0.3, 0.4, 0.5)   # other thresholds reported separately (0.3: a common
                                # sparse-vegetation cut-off)


# ------------------------------------------------------------------ pure helpers
def indices(s2, margin=S2_MARGIN):
    """(ndvi, mndwi) [H, W] from a WP1 S2 stack [bands, H + 2m, W + 2m]; NaN where no data."""
    x = s2[:, margin:s2.shape[1] - margin, margin:s2.shape[2] - margin].astype(np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        ndvi = (x[B8] - x[B4]) / (x[B8] + x[B4])
        mndwi = (x[B3] - x[B11]) / (x[B3] + x[B11])
    bad = ~np.isfinite(x[[B3, B4, B8, B11]]).all(0) | (x[B8] + x[B4] <= 0) | (x[B3] + x[B11] <= 0)
    ndvi[bad] = np.nan
    mndwi[bad] = np.nan
    return ndvi, mndwi


def youden_threshold(ndvi, y, grid=np.round(np.arange(0.0, 0.81, 0.01), 2)):
    """NDVI cut that best separates label mangrove from label non-vegetated classes."""
    ok = np.isfinite(ndvi)
    pos, neg = ndvi[ok & (y == MANGROVE)], ndvi[ok & np.isin(y, NON_VEG)]
    j = np.array([(pos >= t).mean() - (neg >= t).mean() for t in grid])
    return float(grid[j.argmax()]), float(j.max())


def apply_variant(y, ndvi, mndwi, variant):
    """Training labels under a variant ('original', 'mask@0.4', 'relabel@0.4'); 255 = dropped."""
    if variant == "original":
        return y.copy()
    kind, t = variant.split("@")
    fail = (y == MANGROVE) & (ndvi < float(t))      # NaN NDVI never fails
    out = y.copy()
    if kind == "mask":
        out[fail] = IGNORE
    elif kind == "relabel":
        out[fail] = np.where(np.nan_to_num(mndwi[fail], nan=-1.0) > 0, WATER, TIDAL_FLAT)
    else:
        raise ValueError(variant)
    return out


def region_val_blocks(df, frac, seed):
    """Validation chips: a share of each region's blocks, drawn independently per region."""
    val = np.zeros(len(df), bool)
    for r, g in df.groupby("region"):
        rng = np.random.default_rng([seed, sum(map(ord, r))])
        blocks = np.array(sorted(g.block.unique()), dtype=object)
        rng.shuffle(blocks)
        n = max(1, int(round(frac * len(blocks)))) if len(blocks) > 1 else 0
        val |= (df.region == r).values & df.block.isin(set(blocks[:n])).values
    return val


def draw(paths, s2_paths, n_total, rng):
    """~n_total labelled pixels, uniform over the chips' valid pixels: X, y, ndvi, mndwi."""
    ys = [np.load(p)["y"] for p in paths]
    valid = np.array([(y != IGNORE).sum() for y in ys], float)
    if valid.sum() == 0:
        return np.zeros((0, 64), np.float16), np.zeros(0, np.uint8), np.zeros(0, np.float32), np.zeros(0, np.float32)
    take = np.minimum(np.round(n_total * valid / valid.sum()).astype(int), valid.astype(int))
    X, Y, N, M = [], [], [], []
    for p, s, y, k in zip(paths, s2_paths, ys, take):
        if k == 0:
            continue
        i = rng.choice(np.flatnonzero(y.reshape(-1) != IGNORE), k, replace=False)
        x = np.load(p)["x"]
        nd, mn = indices(np.load(s)["x"]) if Path(s).exists() else (np.full(y.shape, np.nan, np.float32),) * 2
        X.append(x.reshape(x.shape[0], -1)[:, i].T)
        Y.append(y.reshape(-1)[i]); N.append(nd.reshape(-1)[i]); M.append(mn.reshape(-1)[i])
    return np.concatenate(X), np.concatenate(Y), np.concatenate(N), np.concatenate(M)


# ------------------------------------------------------------------ models
class TorchMLP:
    """Regularized pixel MLP: 64 -> 128 -> 64 -> classes with BatchNorm and dropout 0.1 (the
    README's 'MLP 128-64 + BatchNorm + dropout 0.1'), trained on sampled pixels."""

    def __init__(self, seed=0, epochs=30, lr=1e-3, batch=2048, dropout=0.1):
        self.seed, self.epochs, self.lr, self.batch, self.dropout = seed, epochs, lr, batch, dropout

    def fit(self, X, y):
        import torch
        from torch import nn
        torch.manual_seed(self.seed)
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.classes_ = np.unique(y)
        yi = torch.as_tensor(np.searchsorted(self.classes_, y), device=self.dev)
        Xt = torch.as_tensor(np.asarray(X, np.float32), device=self.dev)
        layers, c = [], X.shape[1]
        for h in (128, 64):
            layers += [nn.Linear(c, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(self.dropout)]
            c = h
        self.net = nn.Sequential(*layers, nn.Linear(c, len(self.classes_))).to(self.dev)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, self.lr * 3, total_steps=self.epochs * (-(-len(Xt) // self.batch)))
        g = torch.Generator(device=self.dev).manual_seed(self.seed)
        for _ in range(self.epochs):
            self.net.train()
            perm = torch.randperm(len(Xt), device=self.dev, generator=g)
            for i in range(0, len(Xt), self.batch):
                b = perm[i:i + self.batch]
                if len(b) < 2:
                    continue
                loss = nn.functional.cross_entropy(self.net(Xt[b]), yi[b])
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        self.net.eval()
        return self

    def predict_proba(self, X):
        import torch
        out = []
        with torch.no_grad():
            for i in range(0, len(X), 65536):
                xb = torch.as_tensor(np.asarray(X[i:i + 65536], np.float32), device=self.dev)
                out.append(torch.softmax(self.net(xb), 1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, len(self.classes_)), np.float32)


def make(name, seed):
    if name == "logreg":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(max_iter=3000)
    if name == "mlp_bn_do":
        return TorchMLP(seed)
    raise ValueError(name)


def fit_bundle(name, seed, X, y, holdout):
    keep = y != IGNORE
    m = make(name, seed).fit(np.asarray(X[keep], np.float32), y[keep])
    return dict(model=m, classes=[int(c) for c in m.classes_], threshold=0.5, name=name, seed=seed,
                holdout=holdout)


# ------------------------------------------------------------------ steps
def step_sample(cfg, chips, s2_dir, out_dir):
    from mangrove_embed.pixel import load_index
    df = load_index(chips, cfg["block_deg"])
    df["s2"] = [str(Path(s2_dir) / r / f"{c}.npz") for r, c in zip(df.region, df.chip)]
    holdouts = sorted({s["holdout"] for s in cfg["sites"].values()})
    out_dir.mkdir(parents=True, exist_ok=True)
    for seed in cfg["seeds"]:
        dst = out_dir / f"samples_s{seed}.npz"
        if dst.exists():
            continue
        val = region_val_blocks(df, cfg["val_frac"], seed)
        parts = []
        for k, r in enumerate(sorted(df.region.unique())):
            g = (df.region == r).values
            rng = np.random.default_rng([seed, k])
            jobs = [("train", g & ~val, cfg["n_train_per_region"]),
                    ("val", g & val, cfg["n_val"] // df.region.nunique())]
            if r in holdouts:
                jobs.append(("test", g, cfg["n_test"]))
            for role, sel, n in jobs:
                X, y, nd, mn = draw(list(df.path[sel]), list(df.s2[sel]), n, rng)
                parts.append((X, y, nd, mn, np.full(len(y), r), np.full(len(y), role)))
            print(f"seed {seed} {r} done", flush=True)
        X, y, nd, mn, reg, role = (np.concatenate([p[i] for p in parts]) for i in range(6))
        np.savez(dst, X=X.astype(np.float16), y=y, ndvi=nd, mndwi=mn, region=reg, role=role)


def load_samples(out_dir, seed):
    return dict(np.load(out_dir / f"samples_s{seed}.npz"))


def step_threshold(cfg, out_dir, res_dir):
    d = load_samples(out_dir, 0)
    tr = d["role"] == "train"
    t, j = youden_threshold(d["ndvi"][tr], d["y"][tr])
    rows = []
    for r in sorted(set(d["region"])):
        m = tr & (d["region"] == r) & (d["y"] == MANGROVE)
        nd = d["ndvi"][m]
        row = dict(region=r, label_mangrove_px=int(m.sum()), no_ndvi=float(np.isnan(nd).mean()),
                   median_ndvi=float(np.nanmedian(nd)) if m.any() else np.nan)
        for tt in sorted({t, *SENSITIVITY}):
            row[f"fail@{tt}"] = float((nd < tt).mean()) if m.any() else np.nan
        rows.append(row)
    res_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(res_dir / "label_effect.csv", index=False, float_format="%.4f")
    info = dict(ndvi_threshold=t, youden_j=j, sensitivity_thresholds=list(SENSITIVITY),
                rule="max Youden J between label mangrove and label tidal flat / water / seasonal "
                     "water / barren, seed-0 training pixels of all 11 regions; no drone data",
                canopy_signal="NDVI, Sentinel-2 SR 2020 annual median, Cloud Score+ >= 0.6 (WP1 pull)")
    (res_dir / "threshold.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))
    print(pd.DataFrame(rows).round(3).to_string(index=False))


def step_run(cfg, data_dir, out_dir, res_dir, wandb=True):
    import joblib
    from . import score
    info = json.loads((res_dir / "threshold.json").read_text())
    t0 = info["ndvi_threshold"]
    main = ["original", f"mask@{t0}", f"relabel@{t0}"]
    sens = [f"mask@{t}" for t in info["sensitivity_thresholds"]]
    ref = joblib.load(data_dir / "models" / "pooled_logreg_s0.joblib")
    sites = {s: score.load_site(data_dir, s, cfg) for s in cfg["sites"] if (data_dir / "agg" / s).exists()}
    holdouts = sorted({s["holdout"] for s in cfg["sites"].values()})
    rows, ext = [], []
    for seed in cfg["seeds"]:
        d = load_samples(out_dir, seed)
        X = d["X"].astype(np.float32)
        for holdout in holdouts + [None]:
            split = f"holdout_{holdout}" if holdout else "pooled"
            tr = (d["role"] == "train") & (d["region"] != (holdout or ""))
            for variant in main + sens:
                y = apply_variant(d["y"], d["ndvi"], d["mndwi"], variant)
                for name in ("logreg", "mlp_bn_do"):
                    b = fit_bundle(name, seed, X[tr], y[tr], holdout)
                    tag = dict(split=split, model=name, seed=seed, variant=variant,
                               train_px=int((y[tr] != IGNORE).sum()))
                    # extent target: the ORIGINAL 2020 labels of the region's chips
                    if holdout:
                        sel = (d["role"] == "test") & (d["region"] == holdout)
                    else:
                        sel = d["role"] == "val"
                    cls, _ = score.predict(b, X[sel])
                    e = binary_metrics(d["y"][sel] == MANGROVE, cls == MANGROVE)
                    ext.append(dict(tag, test_on=holdout or "validation_blocks", **e))
                    # canopy target: drone fractions at the sites
                    for site, sd in sites.items():
                        s = cfg["sites"][site]
                        if holdout and s["holdout"] != holdout:
                            continue
                        refm = np.stack([score.predict(ref, sd["emb"][yy])[0] == 1 for yy in s["stable_years"]])
                        masks = dict(all=np.ones(len(sd["x"]), bool), stable=refm.min(0) == refm.max(0),
                                     no_intertidal=~score.intertidal(sd["aux"], cfg["label_year"]))
                        cls, proba = score.predict(b, sd["emb"][s["year"]])
                        lab = sd["aux"][f"class{cfg['label_year']}"].astype(int)
                        ok = lab != IGNORE
                        site_ext = binary_metrics(lab[ok] == 1, cls[ok] == 1)["iou"]
                        for r in score.score_map(cls, proba, sd["frac"], masks):
                            if r["target"] in ("mangrove", "water"):
                                rows.append(dict(tag, site=site, site_extent_iou=site_ext, **r))
                    print(f"[{split} {name} s{seed} {variant}] extent IoU {e['iou']:.3f}", flush=True)
        pd.DataFrame(rows).to_csv(res_dir / "canopy_detail.csv", index=False, float_format="%.4f")
        pd.DataFrame(ext).to_csv(res_dir / "extent_detail.csv", index=False, float_format="%.4f")
    if wandb:
        from mangrove_embed.wb import log_run
        e = pd.DataFrame(ext)
        c = pd.DataFrame(rows)
        c = c[(c.target == "mangrove") & (c["mask"] == "stable") & (c.threshold == 0.5)]
        for (split, name, seed, variant), g in e.groupby(["split", "model", "seed", "variant"]):
            cc = c[(c.split == split) & (c.model == name) & (c.seed == seed) & (c.variant == variant)]
            summ = {"extent/mangrove_iou": float(g.iou.iloc[0])}
            summ.update({f"canopy/{r.site}/mangrove_iou": float(r.iou) for r in cc.itertuples()})
            log_run(cfg["wandb_project"], None, cfg["wandb_group"],
                    f"wp3_canopy_{split}_{name}_{variant}_s{seed}", "train",
                    dict(model=name, seed=seed, split=split, label_variant=variant,
                         description="WP3 lead: does restricting mangrove labels to NDVI-supported "
                                     "pixels close the gap to drone canopy labels?"),
                    summ, tags=["wp3", "canopy-lead", name])


def step_report(cfg, res_dir):
    """Markdown tables for the lead (reads only CSVs in results/)."""
    from .report import md, pm
    sys.stdout.reconfigure(encoding="utf-8")
    info = json.loads((res_dir / "threshold.json").read_text())
    t0 = info["ndvi_threshold"]
    main = ["original", f"mask@{t0}", f"relabel@{t0}"]
    res = res_dir.parent
    print("## A. Existing models against both targets (drone-scored pixels where the 2020 label is defined; fraction 0.5; mean over seeds)\n")
    at = pd.read_csv(res / "attribution.csv")
    at = at[at.threshold == 0.5]
    g = at.groupby(["site", "split", "model"]).agg(
        pixels=("n", "first"), extent_iou=("model_iou_vs_label", "mean"), extent_sd=("model_iou_vs_label", "std"),
        canopy_iou=("model_iou_vs_drone", "mean"), canopy_sd=("model_iou_vs_drone", "std"),
        extent_label_vs_canopy=("label_iou_vs_drone", "first")).reset_index()
    g["extent IoU (2020 label)"] = pm(g.extent_iou, g.extent_sd)
    g["canopy IoU (drone)"] = pm(g.canopy_iou, g.canopy_sd)
    print(md(g[["site", "split", "model", "pixels", "extent IoU (2020 label)", "canopy IoU (drone)",
                "extent_label_vs_canopy"]]), "\n")
    c = pd.read_csv(res_dir / "canopy_detail.csv")
    e = pd.read_csv(res_dir / "extent_detail.csv")
    key = ["split", "model", "variant"]
    ee = e.groupby(key).agg(extent_iou=("iou", "mean"), extent_sd=("iou", "std"),
                            extent_recall=("recall", "mean"), extent_precision=("precision", "mean")).reset_index()
    m = c[(c.target == "mangrove") & (c.threshold == 0.5) & (c.decision == "argmax")]
    def table(variants, mask):
        mm = m[(m["mask"] == mask) & m.variant.isin(variants)]
        g = mm.groupby(["site"] + key).agg(canopy_iou=("iou", "mean"), canopy_sd=("iou", "std"),
                                           precision=("precision", "mean"), recall=("recall", "mean"),
                                           site_extent_iou=("site_extent_iou", "mean")).reset_index()
        g = g.merge(ee, on=key)
        g["canopy IoU"] = pm(g.canopy_iou, g.canopy_sd)
        g["extent IoU, region chips"] = pm(g.extent_iou, g.extent_sd)
        g["variant"] = pd.Categorical(g.variant, variants, ordered=True)
        g = g.sort_values(["site", "split", "model", "variant"])
        return md(g[["site", "split", "model", "variant", "canopy IoU", "precision", "recall",
                     "extent IoU, region chips", "extent_recall", "site_extent_iou"]])
    print(f"## B. Canopy-supported labels, NDVI threshold {t0} fixed in advance (mangrove; canopy = drone fraction >= 0.5, stable mask; mean ± sd over seeds)\n")
    print(table(main, "stable"), "\n")
    print("## B2. Same, without the stable mask\n")
    print(table(main, "all"), "\n")
    print("## C. Sensitivity to the NDVI threshold (mask variant; NOT used to choose the threshold)\n")
    sv = ["original"] + [f"mask@{t}" for t in sorted({t0, *info["sensitivity_thresholds"]})]
    print(table(sv, "stable"), "\n")
    print("## D. Water against drone water (no_intertidal mask, fraction 0.5)\n")
    w = c[(c.target == "water") & (c.threshold == 0.5) & (c["mask"] == "no_intertidal") & c.variant.isin(main)]
    g = w.groupby(["site"] + key).agg(iou=("iou", "mean"), sd=("iou", "std"), recall=("recall", "mean")).reset_index()
    g["water IoU"] = pm(g.iou, g.sd)
    print(md(g[["site", "split", "model", "variant", "water IoU", "recall"]]), "\n")
    print("## E. Share of label-mangrove training pixels failing the NDVI test, per region\n")
    print(md(pd.read_csv(res_dir / "label_effect.csv")), "\n")
    f = c[(c.target == "mangrove") & (c.decision == "fraction") & (c["mask"] == "stable") & c.variant.isin(main)]
    g = f.groupby(["site"] + key).agg(mae_prob=("mae_prob", "mean"), bias_prob=("bias_prob", "mean")).reset_index()
    print("## F. Mangrove fraction-cover MAE and bias (stable mask)\n")
    print(md(g), "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=["sample", "threshold", "run", "report"])
    ap.add_argument("--config")
    ap.add_argument("--chips-dir")
    ap.add_argument("--s2-dir", default="A:/Desktop/AlphaEarth/wt/wp1/wp/1_baselines/data/s2")
    ap.add_argument("--no-wandb", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    try:
        import torch
        torch.set_num_threads(3)
    except ImportError:
        pass
    data_dir = HERE / cfg["data_dir"]
    out_dir, res_dir = data_dir / "canopy", HERE / cfg["results_dir"] / "canopy"
    if a.step == "sample":
        step_sample(cfg, a.chips_dir or str(Path(cfg["shared_data_dir"]) / "chips"), a.s2_dir, out_dir)
    elif a.step == "threshold":
        step_threshold(cfg, out_dir, res_dir)
    elif a.step == "report":
        step_report(cfg, res_dir)
    else:
        step_run(cfg, data_dir, out_dir, res_dir, wandb=not a.no_wandb)


if __name__ == "__main__":
    main()
