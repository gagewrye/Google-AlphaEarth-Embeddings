"""Lead 1: the change report's confirmed loss at the drone sites, split by drone canopy cover.

Uses the change report's classifier (models/change_logreg_k2.pt) and its own rule, called
unchanged (mangrove_embed.report.change_maps): mangrove in both 2017 and 2018, not mangrove in
both 2024 and 2025, confirmed = 8-connected patch of at least 50 pixels (0.5 ha), on a window
around each site's drone chunks padded so patches are not cut. Writes aggregate tables only:

  results/leads/confirmed_loss_by_canopy.csv   loss cells per site, definition and canopy class
  results/leads/confirmed_loss_patches.csv     every confirmed patch that touches drone cells
  results/leads/confirmed_loss_windows.csv     hectares per site window

    python -m risk.lead_patch
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import core as C
from . import polite
from .pull import HERE, load_config

CANOPY_BINS = [(-1, 0.05, "canopy < 5%"), (0.05, 0.5, "canopy 5-50%"), (0.5, 0.9, "canopy 50-90%"),
               (0.9, 1.01, "canopy > 90%")]


def classify_window(bundle, emb):
    """[H, W, 64] embeddings for one year -> class index [H, W] (255 = no data)."""
    from mangrove_embed.report import NONE
    h, w, _ = emb.shape
    flat = emb.reshape(-1, 64).astype(np.float32)
    ok = np.isfinite(flat).all(1) & (np.abs(flat).sum(1) > 0)
    cls = np.full(h * w, NONE, np.uint8)
    if ok.any():
        cls[ok] = bundle.classify(flat[ok]).argmax(1).astype(np.uint8)
    return cls.reshape(h, w)


def loss_by_group(t, group_col, labels):
    """Rows per loss definition and group: cells mangrove before, cells lost, the group's share
    of that definition's loss, and the loss rate inside the group."""
    rows = []
    defs = {"confirmed loss (patch >= 0.5 ha)": t.loss_conf, "edge loss (smaller patches)": t.loss & ~t.loss_conf,
            "all pixel-level loss": t.loss}
    for name, m in defs.items():
        total = int(m.sum())
        for lab in labels:
            g = t[group_col] == lab
            nb, nl = int((t.before & g).sum()), int((m & g).sum())
            rows.append(dict(definition=name, group=lab, cells_mangrove_2017_18=nb, cells_lost=nl,
                             share_of_loss_pct=100 * nl / total if total else np.nan,
                             loss_rate_pct=100 * nl / nb if nb else np.nan))
    return rows


def canopy_group(canopy):
    out = np.full(len(canopy), "", object)
    for lo, hi, lab in CANOPY_BINS:
        out[(canopy > lo) & (canopy <= hi)] = lab
    return out


def main():
    polite()
    cfg = load_config()
    data, res = HERE / cfg["data_dir"], HERE / cfg["results_dir"] / "leads"
    res.mkdir(parents=True, exist_ok=True)
    from mangrove_embed.deploy import Bundle
    from mangrove_embed.report import HA, M, change_maps
    from .drone_check import BARE, MANGROVE, WATER, load_site
    bundle = Bundle.load(str((HERE / cfg["leads"]["bundle"]).resolve()), "cpu")
    thr = json.load(open(HERE / cfg["results_dir"] / "drone_threshold.json"))["per_site"]
    by, patches, windows = [], [], []
    for site in cfg["drone"]["sites"]:
        embs = [np.load(data / "patch" / site / f"emb_{y}.npz") for y in (2017, 2018, 2024, 2025)]
        x0, y1 = float(embs[0]["x0"]), float(embs[0]["y1"])
        cls = np.stack([classify_window(bundle, e["x"]) for e in embs])[None]
        cm = change_maps(cls)
        d = load_site(cfg, site, data)
        col = np.floor((d["pts"].x.values - x0) / 10).astype(int)
        row = np.floor((y1 - d["pts"].y.values) / 10).astype(int)
        ndvi, months = d["ndvi"], d["months"]
        yr = C.year_of(months)
        t = pd.DataFrame(dict(
            before=cm["before"][0][row, col], loss=cm["loss"][0][row, col], loss_conf=cm["loss_conf"][0][row, col],
            gain=cm["gain"][0][row, col], gain_conf=cm["gain_conf"][0][row, col],
            patch=cm["loss_lab"][0][row, col], canopy=d["frac"][:, MANGROVE], water=d["frac"][:, WATER],
            bare=d["frac"][:, BARE], ndvi_2017_18=C._nanmean(ndvi[:, yr <= 2018], 1, 8),
            ndvi_last24=C._nanmean(ndvi[:, -24:], 1, 8)))
        t["canopy_group"] = canopy_group(t.canopy.values)
        own = thr[site]["own"]
        t["s2_group"] = np.where(t.ndvi_2017_18 >= own, f"NDVI 2017-18 >= site threshold",
                                 f"NDVI 2017-18 < site threshold")
        for r in loss_by_group(t, "canopy_group", [b[2] for b in CANOPY_BINS]):
            by.append(dict(site=site, split="drone canopy at flight date", **r))
        for r in loss_by_group(t, "s2_group", sorted(t.s2_group.unique())):
            by.append(dict(site=site, split=f"Sentinel-2 NDVI 2017-18 (threshold {own:.2f})", **r))
        sizes = np.bincount(cm["loss_lab"][0].ravel())
        for pid, g in t[t.patch > 0].groupby("patch"):
            patches.append(dict(site=site, patch_px_in_window=int(sizes[pid]), drone_cells=len(g),
                                canopy_mean=g.canopy.mean(), cells_canopy_lt5_pct=100 * (g.canopy < .05).mean(),
                                cells_canopy_ge50_pct=100 * (g.canopy >= .5).mean(),
                                water_mean=g.water.mean(), bare_mean=g.bare.mean(),
                                ndvi_2017_18=g.ndvi_2017_18.median(), ndvi_last24=g.ndvi_last24.median()))
        windows.append(dict(
            site=site, window_px=int(cm["ok"][0].sum()), mangrove_2017_18_ha=float(cm["before"].sum() * HA),
            loss_confirmed_ha=float(cm["loss_conf"].sum() * HA),
            loss_edge_ha=float((cm["loss"].sum() - cm["loss_conf"].sum()) * HA),
            gain_confirmed_ha=float(cm["gain_conf"].sum() * HA),
            gain_edge_ha=float((cm["gain"].sum() - cm["gain_conf"].sum()) * HA),
            drone_cells=len(t), drone_cells_mangrove_2017_18=int(t.before.sum()),
            drone_cells_mapped_mangrove_canopy_lt5_pct=float(100 * (t.before & (t.canopy < .05)).sum() / max(t.before.sum(), 1)),
            drone_cells_loss_confirmed=int(t.loss_conf.sum()), drone_cells_loss_edge=int((t.loss & ~t.loss_conf).sum()),
            drone_cells_gain_confirmed=int(t.gain_conf.sum()),
            gain_confirmed_canopy_ge50_pct=float(100 * (t.canopy[t.gain_conf] >= .5).mean()) if t.gain_conf.any() else np.nan))
    pd.DataFrame(by).round(3).to_csv(res / "confirmed_loss_by_canopy.csv", index=False)
    pd.DataFrame(patches).round(3).to_csv(res / "confirmed_loss_patches.csv", index=False)
    pd.DataFrame(windows).round(3).to_csv(res / "confirmed_loss_windows.csv", index=False)
    print(pd.DataFrame(windows).T.to_string())


if __name__ == "__main__":
    main()
