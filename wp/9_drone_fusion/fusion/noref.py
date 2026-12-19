"""No-drone reference: logistic regression on the 10 m satellite inputs alone, scored at 0.1 m.

Same splits as the drone runs. A 10 m cell is a training example when at least min_px of its
0.1 m pixels are labelled; its target is "mangrove on at least half of the labelled pixels" and its
weight the labelled share. A predicted cell paints all of its 0.1 m pixels, so the confusion
counts are sums of drone-label pixels and the metrics are the same ones as the drone models'.
(It is scored on every labelled pixel of the held-out chunks; the drone models on a tile subset.)

Because the satellite input is this model's only input, it also gives the clean reading of how
much each input loses when it is misplaced or taken from another year:
  shift:<dx>,<dy>   input read 1 or 2 pixels off, four directions
  date:<tag>        input from another year, or the off-season Sentinel-2 composite
  shuffle           input of a random other cell of the same test set

Logistic regression (lbfgs) has no seed; one row per split, seed column 0.
Writes results/noref.csv.

    python -m fusion.noref
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .align import Chunk10
from .common import counts_to_metrics, load_config
from .data import s2_features
from .train import DATE_TAGS, SHIFT_DIRS, make_splits

FEATURES = {"s2": ["s2"], "ae": ["ae"], "both": ["s2", "ae"]}


def shifted(r, dx, dy):
    """Raster read dx pixels east and dy pixels north of the true position (edges repeat)."""
    h, w = r.shape[1:]
    yy = np.clip(np.arange(h) - dy, 0, h - 1)
    xx = np.clip(np.arange(w) + dx, 0, w - 1)
    return r[:, yy][:, :, xx]


def load_raster(data, name, inp, tag, year):
    t = str(year) if tag == "flight" else "off" if tag == "off" else str(year + int(tag))
    p = Path(data) / "ee" / (f"{name}_ae{t}.npz" if inp == "ae" else f"{name}_s2_{t}.npz")
    if not p.exists() or (inp == "ae" and tag == "off"):
        return None, None
    z = np.load(p)
    x = z["x"].astype(np.float32)
    return (s2_features(x) if inp == "s2" else x), dict(x0=float(z["x0"]), y1=float(z["y1"]), cell=float(z["cell"]))


def cell_table(data, c, cfg, min_px):
    """Per chunk: rasters by (input, tag), labelled-pixel counts (man, non) per 10 m cell, keep mask."""
    year = cfg["sites"][c["site"]]["year"]
    rasters, grid = {}, None
    for inp in ("s2", "ae"):
        for tag in ["flight"] + DATE_TAGS:
            r, g = load_raster(data, c["name"], inp, tag, year)
            if r is not None:
                rasters[(inp, tag)], grid = r, g
    ch = Chunk10(np.load(Path(data) / "agg" / f"{c['name']}.npz"), grid, rasters[("ae", "flight")].shape[1:])
    man, non = ch.at("man"), ch.at("non")
    return dict(rasters=rasters, man=man, non=non, keep=(man + non) >= min_px, grid=grid)


def design(tab, feats, spec=None):
    """[n_cells, C] features of the kept cells; spec = {input: (tag, (dx, dy))}. None if a raster is missing."""
    out = []
    for inp in feats:
        tag, (dx, dy) = (spec or {}).get(inp, ("flight", (0, 0)))
        if (inp, tag) not in tab["rasters"]:
            return None
        out.append(shifted(tab["rasters"][(inp, tag)], dx, dy)[:, tab["keep"]].T)
    return np.concatenate(out, 1)


def variants(feats, shift_px):
    out = [("base", {})]
    for m in shift_px:
        out += [(f"shift:{dx * m},{dy * m}", {i: ("flight", (dx * m, dy * m)) for i in feats}) for dx, dy in SHIFT_DIRS]
    out += [(f"date:{t}", {i: (t, (0, 0)) for i in feats if not (i == "ae" and t == "off")}) for t in DATE_TAGS]
    return [(n, s) for n, s in out if s or n == "base"]


def fit_logreg(tabs, site, train, feats, max_train=200000):
    """The satellite-only classifier of one split: standardised logistic regression on the training chunks' cells."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X = np.concatenate([design(tabs[n], feats) for n in train])
    man = np.concatenate([tabs[n]["man"][tabs[n]["keep"]] for n in train])
    non = np.concatenate([tabs[n]["non"][tabs[n]["keep"]] for n in train])
    w = (man + non) / 1e4                                   # equal weight per training site, as in the drone runs' sampler
    s = np.concatenate([[site[n]] * int(tabs[n]["keep"].sum()) for n in train])
    for k in np.unique(s):
        w[s == k] /= w[s == k].sum()
    if len(X) > max_train:
        keep = np.random.default_rng(0).choice(len(X), max_train, replace=False)
        X, man, non, w = X[keep], man[keep], non[keep], w[keep]
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    model.fit(X, man >= non, logisticregression__sample_weight=w * len(w))
    return model


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config")
    ap.add_argument("--min-px", type=int, default=500, help="labelled 0.1 m pixels a cell needs (of 10,000)")
    ap.add_argument("--max-train", type=int, default=200000)
    a = ap.parse_args()
    cfg = load_config(a.config)
    data = Path(cfg["data_dir"])
    chunks = json.loads((data / "chunks.json").read_text())
    tabs = {c["name"]: cell_table(data, c, cfg, a.min_px) for c in chunks}
    site = {c["name"]: c["site"] for c in chunks}
    rows = []
    for split, (train, test) in make_splits(chunks, cfg).items():
        for fname, feats in FEATURES.items():
            model = fit_logreg(tabs, site, train, feats, a.max_train)
            for vname, spec in variants(feats, cfg["shift_px"]) + [("shuffle", "shuffle")]:
                per = {}
                for n in test:
                    Xt = design(tabs[n], feats, None if spec == "shuffle" else spec)
                    if Xt is None:
                        continue
                    per.setdefault(site[n], []).append((Xt, tabs[n]["man"][tabs[n]["keep"]], tabs[n]["non"][tabs[n]["keep"]]))
                total = np.zeros(4)
                for st, parts in per.items():
                    Xt, m, q = (np.concatenate([p[i] for p in parts]) for i in range(3))
                    if spec == "shuffle":
                        Xt = Xt[np.random.default_rng(1).permutation(len(Xt))]
                    p = model.predict(Xt)
                    cnt = np.array([m[p].sum(), q[p].sum(), m[~p].sum(), q[~p].sum()])
                    total += cnt
                    rows.append(dict(split=split, features=fname, site=st, variant=vname, n_cells=len(Xt),
                                     **counts_to_metrics(*cnt)))
                if len(per) > 1 and vname in ("base", "shuffle"):
                    rows.append(dict(split=split, features=fname, site="overall", variant=vname, **counts_to_metrics(*total)))
            print(split, fname, {r["site"]: round(r["mangrove_iou"], 3) for r in rows
                                 if r["split"] == split and r["features"] == fname and r["variant"] == "base"}, flush=True)
    out = Path(cfg["results_dir"]) / "noref.csv"
    pd.DataFrame(rows).round(4).to_csv(out, index=False)
    print("->", out)


if __name__ == "__main__":
    main()
