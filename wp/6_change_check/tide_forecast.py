"""Rerun the change forecast with a tide control.

Same protocol as `mangrove change --labels logreg --history 2` (change.run): logistic-regression
maps for 2017-2025 are the targets (water merged into tidal flat), a per-pixel MLP on the two
prior years' embeddings forecasts next year's class, 0.1 degree blocks, test = 20% of blocks,
epoch chosen on validation change AP, change AP on the test year. The pieces are imported from
mangrove_embed.change; only the forecaster's input changes.

Variants (same pixels, same split, same seeds):
  persistence   1 - P(this year's class) from this year's map (change.run's classify_current)
  none          next_class on embeddings only: reproduces the CLI baseline
  tide_all      + tide covariates (tide_covariate.py) of the two input years and the target year,
                over all acquisitions: usable for a real forecast (tides and orbits are known)
  tide_clear    + the same weighted by each optical scene's clear share: what the years actually
                saw. For the target year this is hindsight, so it is an upper bound.
  placebo       tide_clear with the years shuffled inside each block: keeps what the covariate
                says about the place (tidal range, latitude) and destroys the tide stage per year.
                A gain that survives here is not a tide-stage effect.
  persist_cal   MLP on this year's class probabilities only (a calibrated persistence)
  persist_tide  persist_cal + tide_clear covariates: persistence with the tide control

Scores per variant, seed and test year (test blocks): change_ap; change_ap_dry (pixels whose
class is tidal_flat_water in either year removed: change that cannot be a flat / water / other
flicker); durable_ap; mangrove loss and gain AP; per region as well. Also written: the detected
change rate per block and year pair next to the shift in tide mix (tide_vs_change.csv).

--key results/sample/key.csv additionally scores the blind-sample pixels with every variant
(seed 0, test year 2025) -> key_scores.csv.

usage: python tide_forecast.py [--seeds 0 1 2] [--test-years 2023 2024 2025] [--wandb]
"""
import argparse
import json
import logging
import subprocess
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from mangrove_embed.change import (IGNORE, MANGROVE, N_CLASSES, TIDAL_FLAT, WATER, ChangeConfig, TideMerged, _ap,
                                   _device, fit_logreg_readout, fit_model, load_series, pairs, predict, score, trunk)
from mangrove_embed.seg.train import add_blocks, load_index, split_blocks
from mangrove_embed.temporal import LABEL_YEARS

from wp6lib import summary_rows

HERE = Path(__file__).resolve().parent
log = logging.getLogger("tide_forecast")
VARIANTS = ("none", "tide_all", "tide_clear", "placebo", "persist_cal", "persist_tide")
STATS = ("mean", "p10", "p90")
DESCRIBE = dict(
    none="next_class forecaster on two years of embeddings, no tide input (baseline)",
    tide_all="forecaster + tide-stage covariates over all acquisitions (input years and target year)",
    tide_clear="forecaster + clear-sky-weighted tide covariates (target year in hindsight: upper bound)",
    placebo="forecaster + tide covariates with years shuffled within block (place kept, tide stage destroyed)",
    persist_cal="MLP on this year's class probabilities only (calibrated persistence)",
    persist_tide="MLP on this year's class probabilities + clear-sky tide covariates (persistence with tide control)")


def feature_cols(kind):
    """Covariate columns of tide_features.csv for one year. Radar has no cloud weighting."""
    return [f"{kind}_opt_{s}" for s in STATS] + [f"all_sar_{s}" for s in STATS]


def tide_tensor(feats, blocks, years, kind, shuffle_seed=None):
    """tide_features.csv rows -> float32 [n_blocks, T, 6] for `blocks` (order kept) and `years`,
    0 where a block-year has no value, plus the static log tidal std [n_blocks, 1].
    shuffle_seed: permute the years independently inside every block (placebo)."""
    cols = feature_cols(kind)
    f = feats.set_index(["block", "year"])
    out = np.zeros((len(blocks), len(years), len(cols)), np.float32)
    for bi, b in enumerate(blocks):
        for ti, y in enumerate(years):
            if (b, y) in f.index:
                out[bi, ti] = np.nan_to_num(f.loc[(b, y), cols].values.astype(np.float32))
    if shuffle_seed is not None:
        rng = np.random.default_rng(shuffle_seed)
        for bi in range(len(blocks)):
            p = rng.permutation(len(years))
            while len(years) > 1 and (p == np.arange(len(years))).any():   # every year gets another year's tide
                p = rng.permutation(len(years))
            out[bi] = out[bi, p]
    sig = feats.drop_duplicates("block").set_index("block").sigma.reindex(blocks).values
    static = np.log(np.clip(np.nan_to_num(sig, nan=1.0), 0.05, None)).astype(np.float32)[:, None]
    return out, static


class CovForecaster(nn.Module):
    """change.Forecaster's class head with optional extra inputs. Input = [embeddings of the last
    k years (if emb)] + [this year's class probabilities (if n_prob)] + [covariates (if n_cov)]."""
    def __init__(self, k, hidden, dropout, emb=True, n_prob=0, n_cov=0):
        super().__init__()
        self.body, c = trunk((64 * k if emb else 0) + n_prob + n_cov, hidden, dropout)
        self.cls = nn.Linear(c, N_CLASSES)

    def forward(self, parts):
        return self.cls(self.body(torch.cat([p.flatten(1) for p in parts], 1)))


def dry_ap(tgt, prev, p_change):
    """Change AP after removing pixels that are tidal_flat_water in either year."""
    v = (tgt != IGNORE) & (prev != IGNORE) & (tgt != TIDAL_FLAT) & (prev != TIDAL_FLAT)
    return _ap((tgt != prev)[v], p_change[v]), float((tgt != prev)[v].mean()) if v.any() else float("nan")


def run_one(a, seed, test_year, feats, wandb_on, key=None):
    cc = ChangeConfig(temporal_dir=a.temporal, history=2, test_year=test_year, labels="logreg", seed=seed)
    torch.manual_seed(seed); np.random.seed(seed)
    device, k = _device(cc), cc.history
    df = add_blocks(load_index(cc.temporal_dir), cc.block_deg)
    test_chip = split_blocks(df, 0.2, seed + 1)
    val_chip = np.zeros(len(df), bool)
    val_chip[~test_chip] = split_blocks(df[~test_chip].reset_index(drop=True), cc.val_frac, seed)
    x, y, chip, years = load_series(cc, df)
    years = [int(v) for v in years]
    col = {yr: j for j, yr in enumerate(years)}
    split = np.where(test_chip[chip], 2, np.where(val_chip[chip], 1, 0))
    rows = {s: np.flatnonzero(split == i) for i, s in enumerate(("train", "val", "test"))}
    jt = col[test_year]
    X = torch.from_numpy(x).to(device)
    bs = cc.batch_size

    # targets: the frozen logistic-regression map of every pixel and year (as change.run, labels="logreg")
    gmw = [col[yr] for yr in LABEL_YEARS if yr in col]
    lin, lr_info = fit_logreg_readout(x, y, pairs(y, rows["train"], gmw, 0), cc, device)
    readout = TideMerged(lin).eval()
    Y = torch.zeros(y.shape, dtype=torch.int64, device=device)
    for j in range(len(years)):
        Y[:, j] = torch.cat([readout(X[b, j].float()).argmax(1) for b in torch.arange(len(y), device=device).split(bs)])
    yc = Y.cpu().numpy().astype(np.uint8)
    targets = [j for j, yr in enumerate(years) if yr < test_year]
    tr = torch.from_numpy(pairs(yc, rows["train"], targets, k)).to(device)
    va = torch.from_numpy(pairs(yc, rows["val"], targets, k)).to(device)
    te_np = pairs(yc, rows["test"], [jt], k)
    te = torch.from_numpy(te_np).to(device)
    tgt, prev = yc[te_np[:, 0], jt], yc[te_np[:, 0], jt - 1]
    nxt = yc[te_np[:, 0], jt + 1] if jt + 1 < len(years) else None
    region = df.region.values[chip[te_np[:, 0]]]
    blocks = sorted(df.block.unique())
    b_of_px = torch.from_numpy(pd.Series(range(len(blocks)), index=blocks).loc[df.block.values[chip]].values).to(device)

    tide = {}
    for name, (kind, shuf) in dict(tide_all=("all", None), tide_clear=("clear", None), placebo=("clear", 1000 + seed)).items():
        t, s = tide_tensor(feats, blocks, years, kind, shuf)
        tide[name] = (torch.from_numpy(t).to(device), torch.from_numpy(s).to(device))
    tide["persist_tide"] = tide["tide_clear"]

    def cov(name, P):
        """Covariates of pairs P [B, 2]: the block's tide summary for the two input years and the
        target year, and its log tidal std."""
        t, s = tide[name]
        b, j = b_of_px[P[:, 0]], P[:, 1]
        return torch.cat([t[b, j - 2], t[b, j - 1], t[b, j], s[b]], 1)

    @torch.no_grad()
    def probs_now(P):
        return readout(X[P[:, 0], P[:, 1] - 1].float()).softmax(1)

    def inputs(name, P):
        parts = []
        if not name.startswith("persist"):
            c = P[:, 1][:, None] - k + torch.arange(k, device=device)
            parts.append(X[P[:, 0][:, None], c].float())
        else:
            parts.append(probs_now(P))
        if name in tide:
            parts.append(cov(name, P))
        return parts

    prev_idx = torch.from_numpy(prev.astype(np.int64)).to(device)
    va_prev, va_tgt = Y[va[:, 0], va[:, 1] - 1], Y[va[:, 0], va[:, 1]]
    va_changed = (va_prev != va_tgt).cpu().numpy()
    tr_prev, tr_tgt = Y[tr[:, 0], tr[:, 1] - 1], Y[tr[:, 0], tr[:, 1]]

    def outputs(logits):
        prob = logits.float().softmax(1)
        stay = prob.gather(1, prev_idx[:, None])[:, 0]
        return prob.argmax(1).cpu().numpy(), prob[:, MANGROVE].cpu().numpy(), (1 - stay).cpu().numpy(), prob.cpu().numpy()

    results, key_scores = [], {}
    kx = None
    if key is not None:                                   # blind-sample pixels: embeddings from their chips
        kx = key_embeddings(key, df, years).to(device)     # [n, T, 64]
        kb = key[["region", "chip"]].merge(df[["region", "chip", "block"]], on=["region", "chip"], how="left").block
        key_b = torch.from_numpy(pd.Series(range(len(blocks)), index=blocks).loc[kb.values].values).to(device)

    def record(name, pred, pm, pc, probs, info):
        for r in ["all"] + sorted(set(region)):
            sel = slice(None) if r == "all" else region == r
            s = score(pred[sel], tgt[sel], prev[sel], pm[sel], pc[sel], probs[sel], None if nxt is None else nxt[sel])
            s["change_ap_dry"], s["dry_rate"] = dry_ap(tgt[sel], prev[sel], pc[sel])
            results.append(dict(variant=name, seed=seed, test_year=test_year, region=r, **s, **(info if r == "all" else {})))
        top = results[-1 - len(set(region))]
        log.info("%s s%d y%d: change AP %.4f (dry %.4f), loss AP %.4f", name, seed, test_year, top["change_ap"],
                 top["change_ap_dry"], top.get("loss_ap", float("nan")))
        if wandb_on:
            from mangrove_embed.wb import log_run
            log_run("alphaearth-mangrove-paper", None, "wp6", f"tide_{name}_y{test_year}_s{seed}", "change-forecast",
                    dict(variant=name, seed=seed, test_year=test_year, history=k, labels="logreg",
                         description=DESCRIBE.get(name, "this year's map as the forecast (persistence)")),
                    {f"test/{m}": top[m] for m in ("change_ap", "change_ap_dry", "durable_ap", "loss_ap", "gain_ap",
                                                   "mangrove_iou", "changed_frac") if m in top and top[m] == top[m]},
                    tags=["wp6", "tide-control"])

    with torch.no_grad():
        logits = torch.cat([readout(X[te[b, 0], te[b, 1] - 1].float()) for b in torch.arange(len(te)).split(bs)])
    record("persistence", *outputs(logits), {})
    for name in a.variants:
        torch.manual_seed(seed)
        n_in = inputs(name, tr[:2])
        net = CovForecaster(k, cc.hidden, cc.dropout, emb=not name.startswith("persist"),
                            n_prob=N_CLASSES if name.startswith("persist") else 0,
                            n_cov=n_in[-1].shape[1] if name in tide else 0).to(device)

        def loss_fn(b, net=net, name=name):
            return F.cross_entropy(net(inputs(name, tr[b])), tr_tgt[b])

        def val_fn(net=net, name=name):
            lg = predict(lambda b: (net(inputs(name, va[b])),), len(va), bs)[0]
            stay = lg.float().softmax(1).gather(1, va_prev[:, None])[:, 0]
            return _ap(va_changed, (1 - stay).cpu().numpy())

        t0 = time.time()
        info = fit_model(net, len(tr), loss_fn, val_fn, cc, device, f"{name} y{test_year} s{seed}", "change AP")
        lg = predict(lambda b: (net(inputs(name, te[b])),), len(te), bs)[0]
        record(name, *outputs(lg), dict(best_val=info["best_val"], seconds=round(time.time() - t0, 1)))
        if kx is not None:
            with torch.no_grad():
                j = torch.full((len(kx),), jt, device=device)
                parts = []
                p_now = readout(kx[:, jt - 1].float()).softmax(1)
                parts.append(p_now if name.startswith("persist") else kx[:, jt - k:jt].float())
                if name in tide:
                    t, s = tide[name]
                    parts.append(torch.cat([t[key_b, j - 2], t[key_b, j - 1], t[key_b, j], s[key_b]], 1))
                prob = net(parts).float().softmax(1)
                key_scores[name] = (1 - prob.gather(1, p_now.argmax(1)[:, None])[:, 0]).cpu().numpy()
                key_scores["persistence"] = (1 - p_now.max(1).values).cpu().numpy()

    # detected change per block and year pair, for tide_vs_change (all pixels of the block)
    tvc = None
    if a.tide_vs_change and seed == a.seeds[0] and test_year == a.test_years[-1]:
        raw = torch.zeros(y.shape, dtype=torch.int64, device=device)
        with torch.no_grad():
            for j in range(len(years)):
                raw[:, j] = torch.cat([lin(X[b, j].float()).argmax(1) for b in torch.arange(len(y), device=device).split(bs)])
        raw = raw.cpu().numpy()
        bidx = b_of_px.cpu().numpy()
        recs = []
        for j in range(1, len(years)):
            ch = yc[:, j] != yc[:, j - 1]
            flip = (raw[:, j] != raw[:, j - 1]) & np.isin(raw[:, j], (TIDAL_FLAT, WATER)) & np.isin(raw[:, j - 1], (TIDAL_FLAT, WATER))
            inter = ch & ((yc[:, j] == TIDAL_FLAT) | (yc[:, j - 1] == TIDAL_FLAT))
            mloss = (yc[:, j - 1] == MANGROVE) & (yc[:, j] != MANGROVE)
            d = pd.DataFrame(dict(b=bidx, ch=ch, flip=flip, inter=inter, dry=ch & ~inter, mloss=mloss,
                                  tf_prev=np.isin(raw[:, j - 1], (TIDAL_FLAT, WATER))))
            g = d.groupby("b").mean()
            g["px"] = d.groupby("b").size()
            g["block"] = [blocks[i] for i in g.index]
            g["year"] = years[j]
            recs.append(g.reset_index(drop=True))
        tvc = pd.concat(recs, ignore_index=True)
    del X, Y
    torch.cuda.empty_cache()
    return pd.DataFrame(results), key_scores, tvc


def key_embeddings(key, df, years):
    """Embeddings [n, T, 64] of the blind-sample pixels, read from their temporal chips."""
    path = df.set_index(["region", "chip"]).path
    out = torch.zeros(len(key), len(years), 64)
    for (region, chip), g in key.groupby(["region", "chip"]):
        x = np.load(path.loc[(region, chip)])["x"]
        out[g.index.values] = torch.from_numpy(x[:, :, g.row.values, g.col.values].astype(np.float32)).permute(2, 0, 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--temporal", default=str(HERE / "data/temporal"))
    ap.add_argument("--features", default=str(HERE / "results/tide/tide_features.csv"))
    ap.add_argument("--out", default=str(HERE / "results/tide_forecast"))
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--test-years", nargs="*", type=int, default=[2023, 2024, 2025])
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    ap.add_argument("--key", help="blind-sample key.csv: also score its pixels (seed 0, last test year)")
    ap.add_argument("--no-tide-vs-change", dest="tide_vs_change", action="store_false")
    ap.add_argument("--wandb", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    feats = pd.read_csv(a.features)
    key = None
    if a.key:
        key = pd.read_csv(a.key)
    runs = []
    for seed in a.seeds:
        for ty in a.test_years:
            use_key = key if (key is not None and seed == 0 and ty == a.test_years[-1]) else None
            res, ks, tvc = run_one(a, seed, ty, feats, a.wandb, use_key)
            runs.append(res)
            pd.concat(runs).to_csv(out / "runs.csv", index=False)
            if ks:
                pd.DataFrame(dict(id=key.id, **ks)).round(6).to_csv(out / "key_scores.csv", index=False)
            if tvc is not None:
                f = feats.sort_values(["block", "year"]).copy()
                for c in ("clear_opt_mean", "clear_opt_p10", "clear_opt_p90", "all_opt_mean", "all_sar_mean"):
                    f[f"d_{c}"] = f.groupby("block")[c].diff()
                tvc.merge(f[["block", "year", "region", "sigma"] + [c for c in f if c.startswith("d_")]],
                          on=["block", "year"]).round(5).to_csv(out / "tide_vs_change.csv", index=False)
    runs = pd.concat(runs)
    top = runs[runs.region == "all"]
    metrics = ["change_ap", "change_ap_dry", "durable_ap", "loss_ap", "gain_ap"]
    agg = top.groupby(["variant", "test_year"])[metrics].agg(["mean", "std"]).round(4)
    agg.to_csv(out / "by_year.csv")
    overall = top.groupby("variant")[metrics + ["changed_frac", "dry_rate"]].mean().round(4)
    overall.to_csv(out / "overall.csv")
    print(overall.to_string())
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=HERE).stdout.strip()
    feat_name = {"none": "alphaearth 2 prior years", "persistence": "alphaearth this year",
                 "persist_cal": "class probabilities this year",
                 "persist_tide": "class probabilities this year + tide covariates"}
    rows = []
    for r in runs.to_dict("records"):
        v = r["variant"]
        model = ("persistence (this year's map)" if v == "persistence" else
                 f"probabilities MLP ({v})" if v.startswith("persist_") else f"next_class MLP ({v})")
        for m in ("change_ap", "change_ap_dry", "loss_ap", "gain_ap"):
            if r.get(m) == r.get(m) and r.get(m) is not None:
                rows.append(dict(model=model, features=feat_name.get(v, f"alphaearth 2 prior years + {v} covariates"),
                                 split=f"pooled 0.1 deg blocks, forecast {r['test_year']}", region=r["region"],
                                 seed=r["seed"], n_labels="", metric=m, value=round(float(r[m]), 5),
                                 notes="targets: logreg maps, water+tidal flat merged"))
    summary_rows(rows, commit, date.today().isoformat()).to_csv(out / "summary_rows.csv", index=False)
    (out / "run.json").write_text(json.dumps(dict(seeds=a.seeds, test_years=a.test_years, variants=a.variants,
                                                  commit=commit, date=date.today().isoformat()), indent=1))


if __name__ == "__main__":
    main()
