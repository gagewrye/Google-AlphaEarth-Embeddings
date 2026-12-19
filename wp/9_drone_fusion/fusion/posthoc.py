"""Post hoc fusion: does the network need to be fused at all?

The trained drone-only U-Net and the satellite-only logistic regression (noref.py, 10 m) are
combined per 0.1 m pixel without training any fused network. z_d = the drone model's mangrove
logit, z_s = the logistic regression's logit for the 10 m cell the pixel falls in (the 10 m map
painted onto the drone grid).

  drone         z_d > 0                         (reproduces the drone-only run)
  satellite     z_s > 0                         (the no-drone reference on the same tiles)
  product       z_d + z_s > 0                   product of the two probabilities' odds; nothing fitted
  fitted        a z_d + b z_s + c > 0           a, b, c from a logistic regression on pixels of the
                                                training sites only (each site weighted equally)

Site held out, seeds 0-2 (the drone-only checkpoints of the main runs), AlphaEarth and
Sentinel-2. Same test tiles as train.py. Note that `fitted` sees the drone model on tiles it was
trained on, where it is more confident than on a new site, so its weights favour the drone model.

Writes results/posthoc.csv (pixel-count metrics per split, site, seed, satellite input and rule).

    python -m fusion.posthoc
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .common import IGNORE, counts_to_metrics, load_config
from .data import Tiles, finish
from .model import build
from .noref import cell_table, design, fit_logreg
from .train import make_splits

RULES = ["drone", "satellite", "product", "fitted"]


def cell_of(meta, grid, row, col, n):
    """Raster row and column index of each of the tile's n pixel rows / columns (nearest 10 m cell)."""
    off = np.arange(n) + 0.5
    ix = np.floor((meta["left"] + (col + off) * meta["res"] - grid["x0"]) / grid["cell"]).astype(int)
    iy = np.floor((grid["y1"] - (meta["top"] - (row + off) * meta["res"])) / grid["cell"]).astype(int)
    return iy, ix


def combine(zd, zs, coef=(1.0, 1.0, 0.0)):
    return {"drone": zd > 0, "satellite": zs > 0, "product": zd + zs > 0, "fitted": coef[0] * zd + coef[1] * zs + coef[2] > 0}


@torch.no_grad()
def logits(model, ds, sat, device, batch=16, workers=4):
    """Yields (site names, y [B,H,W], z_d, z_s) per batch; sat = {chunk: logit raster tensor on device}."""
    model.eval()
    for x, y, _, _, idx in DataLoader(ds, batch_size=batch, num_workers=workers, shuffle=False):
        with torch.autocast("cuda", enabled=device.type == "cuda"):
            zd = model(finish(x.to(device), False), torch.zeros(len(x), 0, 1, 1, device=device))[:, 0].float()
        zs = torch.empty_like(zd)
        for b, i in enumerate(idx):
            c, t = ds.index[int(i)]
            r = sat[c]
            iy, ix = cell_of(ds.meta[c], ds.grid[c], *ds.pos[c][t], zd.shape[-1])
            iy = torch.as_tensor(iy.clip(0, r.shape[0] - 1), device=device)
            ix = torch.as_tensor(ix.clip(0, r.shape[1] - 1), device=device)
            zs[b] = r[iy][:, ix]
        yield [ds.site_of(int(i)) for i in idx], y.to(device).long(), zd, zs


def main():
    from sklearn.linear_model import LogisticRegression
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config")
    ap.add_argument("--fit-tiles", type=int, default=6, help="training tiles per chunk used to fit the combination weights")
    ap.add_argument("--no-wandb", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    torch.set_num_threads(1)
    data, res = Path(cfg["data_dir"]), Path(cfg["results_dir"])
    chunks = json.loads((data / "chunks.json").read_text())
    site = {c["name"]: c["site"] for c in chunks}
    tabs = {c["name"]: cell_table(data, c, cfg, 500) for c in chunks}
    device = torch.device("cuda")
    rows = []
    for split, (train, test) in make_splits(chunks, cfg).items():
        if not split.startswith("loso"):
            continue
        sat = {}
        for feats in ("ae", "s2"):
            lr = fit_logreg(tabs, site, train, [feats])
            for n in train + test:
                r = tabs[n]["rasters"][(feats, "flight")]
                z = lr.decision_function(r.reshape(r.shape[0], -1).T).reshape(r.shape[1:])
                sat[(feats, n)] = torch.as_tensor(z, dtype=torch.float32, device=device)
        test_ds = Tiles(data, test, [], None, {}, False, max_per_chunk=cfg["eval_tiles_per_chunk"])
        fit_ds = Tiles(data, train, [], None, {}, False, max_per_chunk=a.fit_tiles)
        for ds in (test_ds, fit_ds):
            ds.grid = {c: tabs[c]["grid"] for c in ds.roots}
        for seed in cfg["seeds"]:
            model = build("resnet18", 0, "bottleneck", False).to(device)
            model.load_state_dict(torch.load(data / "ckpt" / f"resnet18_drone_{split}_s{seed}.pt", map_location=device, weights_only=True))
            summary = {}
            for feats in ("ae", "s2"):
                s_f = {c: sat[(feats, c)] for c in train + test}
                F, Y, S = [], [], []
                for sites, y, zd, zs in logits(model, fit_ds, s_f, device, cfg["batch"], cfg["workers"]):
                    sub = (slice(None), slice(4, None, 8), slice(4, None, 8))
                    yy, d, s = y[sub], zd[sub], zs[sub]
                    for b, st in enumerate(sites):
                        ok = yy[b] != IGNORE
                        F.append(torch.stack([d[b][ok], s[b][ok]], 1).cpu().numpy())
                        Y.append((yy[b][ok] == 1).cpu().numpy())
                        S += [st] * int(ok.sum())
                F, Y, S = np.concatenate(F), np.concatenate(Y), np.array(S)
                w = np.zeros(len(Y))
                for st in np.unique(S):
                    w[S == st] = 1 / (S == st).sum()
                comb = LogisticRegression(C=1e3, max_iter=1000).fit(F, Y, sample_weight=w * len(w))
                coef = (float(comb.coef_[0, 0]), float(comb.coef_[0, 1]), float(comb.intercept_[0]))
                cnt = {}
                for sites, y, zd, zs in logits(model, test_ds, s_f, device, cfg["batch"], cfg["workers"]):
                    pred = combine(zd, zs, coef)
                    for st in set(sites):
                        m = torch.tensor([b == st for b in sites], device=device)
                        yy = y[m]
                        v, g = yy != IGNORE, yy == 1
                        for rule in RULES:
                            p = pred[rule][m]
                            c = torch.stack([(p & g & v).sum(), (p & ~g & v).sum(), (~p & g & v).sum(), (~p & ~g & v).sum()])
                            cnt[(st, rule)] = cnt.get((st, rule), 0) + c.cpu().numpy()
                for (st, rule), c in cnt.items():
                    rows.append(dict(split=split, site=st, seed=seed, input=feats, rule=rule, weight_drone=coef[0], weight_satellite=coef[1],
                                     intercept=coef[2], fit_pixels=len(Y), **counts_to_metrics(*c)))
                    summary[f"test/{st}/{feats}/{rule}/mangrove_iou"] = rows[-1]["mangrove_iou"]
                print(split, seed, feats, {k.split("/")[-2]: round(v, 4) for k, v in summary.items() if f"/{feats}/" in k},
                      [round(v, 3) for v in coef], flush=True)
            if not a.no_wandb:
                import wandb
                run = wandb.init(project=cfg["wandb_project"], group=cfg["wandb_group"], name=f"posthoc_fusion_{split}_s{seed}",
                                 notes=f"WP9 post hoc fusion: the drone-only U-Net's logit combined with the 10 m satellite-only logistic "
                                       f"regression's logit (product rule and a combination fitted on training sites), no fused network trained; "
                                       f"split {split}, drone-only checkpoint of seed {seed}.",
                                 config=dict(task="posthoc_fusion", split=split, seed=seed, fit_tiles_per_chunk=a.fit_tiles))
                run.summary.update(summary)
                run.finish()
            pd.DataFrame(rows).round(5).to_csv(res / "posthoc.csv", index=False)


if __name__ == "__main__":
    main()
