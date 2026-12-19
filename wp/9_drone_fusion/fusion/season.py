"""Why does the off-season Sentinel-2 composite score differently from the flight-date one?

Per site and window (flight-month window of the flight year, off-season window), on the 10 m cells
with drone labels: clear observations per pixel, mean reflectance and indices over mangrove cells
(drone canopy >= 50%) and other cells, the share of cells that look like water (MNDWI > 0, a
tide proxy), how well NDVI alone separates mangrove from the rest (AUC), and how far the site's
feature means sit from the training sites' flight-window means (in training sd units), which is
what a model trained on the other sites sees.

Writes results/season.csv.

    python -m fusion.season
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import load_config
from .fetch_ee import s2_windows
from .noref import cell_table

NAMES = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12", "NDVI", "NDWI", "MNDWI"]


def auc(score, pos):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(pos, score)) if 0 < pos.sum() < len(pos) else np.nan


def main():
    cfg = load_config()
    data = Path(cfg["data_dir"])
    chunks = json.loads((data / "chunks.json").read_text())
    tabs = {c["name"]: cell_table(data, c, cfg, 500) for c in chunks}
    feats, labs, nobs = {}, {}, {}
    for site, s in cfg["sites"].items():
        names = [c["name"] for c in chunks if c["site"] == site]
        for tag in ("flight", "off"):
            feats[(site, tag)] = np.concatenate([tabs[n]["rasters"][("s2", tag)][:, tabs[n]["keep"]].T for n in names])
            t = str(s["year"]) if tag == "flight" else "off"
            nobs[(site, tag)] = np.concatenate([np.load(data / "ee" / f"{n}_s2_{t}.npz")["n"][tabs[n]["keep"]] for n in names])
        labs[site] = np.concatenate([(tabs[n]["man"] >= tabs[n]["non"])[tabs[n]["keep"]] for n in names])
    rows = []
    for site, s in cfg["sites"].items():
        others = np.concatenate([feats[(o, "flight")] for o in cfg["sites"] if o != site])
        mu, sd = others.mean(0), others.std(0) + 1e-6
        win = s2_windows(s)
        for tag in ("flight", "off"):
            X, y = feats[(site, tag)], labs[site]
            z = (X.mean(0) - mu) / sd
            rows.append(dict(site=site, window=tag, start=win[str(s["year"]) if tag == "flight" else "off"][0],
                             end=win[str(s["year"]) if tag == "flight" else "off"][1], cells=len(X),
                             clear_obs_median=float(np.median(nobs[(site, tag)])), clear_obs_min=int(nobs[(site, tag)].min()),
                             water_share=float((X[:, 12] > 0).mean()),
                             ndvi_mangrove=float(X[y, 10].mean()), ndvi_other=float(X[~y, 10].mean()),
                             nir_mangrove=float(X[y, 6].mean()), nir_other=float(X[~y, 6].mean()),
                             swir1_other=float(X[~y, 8].mean()), ndvi_auc=auc(X[:, 10], y),
                             shift_from_training_sites_rms=float(np.sqrt((z ** 2).mean())),
                             shift_ndvi=float(z[10]), shift_nir=float(z[6]), shift_blue=float(z[0])))
    df = pd.DataFrame(rows)
    df.round(4).to_csv(Path(cfg["results_dir"]) / "season.csv", index=False)
    with pd.option_context("display.width", 250):
        print(df.round(3).T.to_string())


if __name__ == "__main__":
    main()
