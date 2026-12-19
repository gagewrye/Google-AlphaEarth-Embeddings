"""Lead: is the gap between the released embeddings and the paper caused by our own choices?

    python -m aef_eval.lead_checks pull     # Earth Engine: neighbouring-year embeddings (3 workers, cached)
    python -m aef_eval.lead_checks years    # results/lead_year_sensitivity.csv
    python -m aef_eval.lead_checks openet   # results/lead_openet_month.csv
    python -m aef_eval.lead_checks aster    # results/lead_aster.csv, google_reported_mae.csv

years   Google's three probes at the max trial, with every row's embedding taken from the
        calendar year before or after the one the main run used. Base and shifted scores are
        computed on the same rows and the same training draws (seed 0, at most 50 draws).
openet  What the annual embedding can recover of monthly evapotranspiration once the label's
        month is supplied as a feature. Not a reproduction: the paper's embeddings summarised the
        label month itself.
aster   Mean absolute error beside the bars of the paper's Figure S18, and the least-squares
        probe with and without an intercept.
"""
from __future__ import annotations

import argparse
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from . import probes
from .datasets import FIRST_YEAR, LAST_YEAR, SPECS, attach_embeddings, load_points, max_trial
from .run_eval import draw_indices, one_repeat

YEAR_SETS = ("canada_crops_coarse", "canada_crops_fine", "lucas_lc", "ethiopia_crops", "aster_ged",
             "lcmap_lu", "lcmap_luc")
SHIFTS = (-1, 1)
LUCAS_TEST_ROWS = 20000     # lucas_lc has 191,569 test rows; a fixed random subset keeps pulls small
MAX_DRAWS = 50
GOOGLE = ("knn1", "knn3", "linear")


def year_cols(name):
    return ["year_before", "year_after"] if SPECS[name].task == "change" else ["year"]


def lead_points(root, name):
    """Rows used for the year check: everything, except a fixed test subset for lucas_lc."""
    df = load_points(root, name)
    if name == "lucas_lc":
        test = df.index[df.split == "test"].to_numpy()
        keep = np.random.default_rng(0).choice(test, LUCAS_TEST_ROWS, replace=False)
        df = df.loc[np.sort(np.r_[df.index[df.split == "train"].to_numpy(), keep])].reset_index(drop=True)
    return df


def shifted(df, name, shift):
    out = df.copy()
    for c in year_cols(name):
        out[c] = out[c] + shift
    return out


def shift_requests(root, names=YEAR_SETS):
    out = []
    for name in names:
        df = lead_points(root, name)
        for s in SHIFTS:
            d = shifted(df, name, s)
            for c in year_cols(name):
                out.append(pd.DataFrame({"x": d.x, "y": d.y, "year": d[c]}))
    req = pd.concat(out, ignore_index=True).drop_duplicates()
    return req[req.year.between(FIRST_YEAR, LAST_YEAR)].reset_index(drop=True)


def load_all_embeddings(main, lead_dir):
    parts = [pd.read_parquet(main)] + [pd.read_parquet(f) for f in sorted(Path(lead_dir, "cache").glob("*.parquet"))]
    return pd.concat(parts, ignore_index=True).drop_duplicates(["x", "y", "year"])


def run_years(root, emb, figures, names=YEAR_SETS):
    google = pd.read_csv(figures).set_index(["dataset", "model"]).value
    rows = []
    for name in names:
        spec = SPECS[name]
        task = "regression" if spec.task == "regression" else "classification"
        df = lead_points(root, name)
        n, reps = max_trial(root, name)
        for s in SHIFTS:
            # rows that have an embedding in both the base year and the shifted year
            ok = np.ones(len(df), bool)
            for d in (df, shifted(df, name, s)):
                _, kept = attach_embeddings(d, emb, spec.task)
                ok &= df.row.isin(kept.row).to_numpy()
            if ok.sum() < 0.2 * len(df):
                rows.append(dict(dataset=name, shift=s, note="shifted year is outside 2017-2025 for most rows"))
                continue
            sub = df[ok].reset_index(drop=True)
            scores = {}
            for tag, d in (("base", sub), ("shifted", shifted(sub, name, s))):
                X, kept = attach_embeddings(d, emb, spec.task)
                assert len(kept) == len(sub)
                tr, te = (kept.split == "train").to_numpy(), (kept.split == "test").to_numpy()
                y = kept.label.to_numpy(dtype="float64" if task == "regression" else "int64")
                strata = kept.partition.to_numpy() if task == "regression" else y
                rng = np.random.default_rng([0, zlib.crc32(name.encode()), n])
                res = []
                for _ in range(min(reps, MAX_DRAWS)):
                    i = draw_indices(strata[tr], n, rng)
                    res.append(one_repeat(task, X[tr][i], y[tr][i], X[te], y[te], set(GOOGLE), 0, False)[0])
                scores[tag] = pd.DataFrame(res).mean()
            for m in GOOGLE:
                g = google.get((name, m), np.nan)
                rows.append(dict(dataset=name, shift=s, model=m, rows_used=int(ok.sum()), rows_all=len(df),
                                 n_test=int((sub.split == "test").sum()), draws=min(reps, MAX_DRAWS),
                                 base=scores["base"][m], shifted=scores["shifted"][m],
                                 delta=scores["shifted"][m] - scores["base"][m], google=g,
                                 gap_base=scores["base"][m] - g, gap_shifted=scores["shifted"][m] - g))
            print(name, s, {m: (round(scores["base"][m], 3), round(scores["shifted"][m], 3)) for m in GOOGLE}, flush=True)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------- OpenET
def _harmonics(month):
    a = 2 * np.pi * (np.asarray(month) - 1) / 12
    return np.column_stack([np.ones(len(a)), np.sin(a), np.cos(a), np.sin(2 * a), np.cos(2 * a)])


def run_openet(root, emb):
    X, df = attach_embeddings(load_points(root, "openet_ensemble"), emb, "regression")
    X = X.astype("float64")
    month = pd.to_datetime(df.valid_time_start_ms, unit="ms").dt.month.to_numpy()
    y = df.label.to_numpy("float64")
    tr, te = (df.split == "train").to_numpy(), (df.split == "test").to_numpy()
    onehot = (month[:, None] == np.arange(1, 13)[None, :]).astype("float64")
    H = _harmonics(month)
    inter = (X[:, :, None] * H[:, None, :]).reshape(len(X), -1)        # embedding x seasonal harmonics
    rows = []

    def add(name, features, pred, note=""):
        rows.append(dict(model=name, features=features, r2=probes.r2_score(y[te], pred),
                         mae=float(np.abs(pred - y[te]).mean()), n_train=int(tr.sum()),
                         n_test=int(te.sum()), note=note))

    def lstsq(F):
        return probes.LeastSquares("regression").fit(F[tr], y[tr]).predict(F[te])

    def ridge(F):
        m, info = probes.fit_ridge_cv(F[tr], y[tr], 0)
        return m.predict(F[te]), f"alpha/n={info['C']:g}"

    nbr = probes.knn_neighbors(X[tr], X[te], 3)
    add("knn3", "embedding", probes.knn_vote(y[tr][nbr], 3, "regression"), "Google's probe, main run")
    add("linear_lstsq", "embedding", lstsq(X), "Google's probe, main run")
    add("linear_lstsq", "month one-hot", lstsq(onehot), "month climatology of the training labels; no embedding")
    add("linear_lstsq", "embedding + month one-hot", lstsq(np.hstack([X, onehot])))
    p, note = ridge(np.hstack([X, onehot]))
    add("ridge_cv", "embedding + month one-hot", p, note)
    p, note = ridge(np.hstack([inter, onehot]))
    add("ridge_cv", "embedding x seasonal harmonics + month one-hot", p, note)
    # kNN among training rows of the same month
    pred = np.empty(te.sum())
    mtr, mte = month[tr], month[te]
    for mth in range(1, 13):
        a, b = mtr == mth, mte == mth
        if b.any():
            nb = probes.knn_neighbors(X[tr][a], X[te][b], 3)
            pred[b] = probes.knn_vote(y[tr][a][nb], 3, "regression")
    add("knn3", "embedding, neighbours from the same month", pred)
    return pd.DataFrame(rows)


# -------------------------------------------------------------------------------- ASTER
MAE_PANELS = ("Figure S18", ["knn1", "knn3", "linear"],
              [("aster_ged", 0.15, 0.05), ("openet_ensemble", 300.0, 100.0)])


def run_aster(root, emb, figdir, figures):
    from .read_figures import FIG_URL, read_figure
    from .repro_checks import linear_no_intercept
    mae_fig = pd.DataFrame(read_figure(Path(figdir) / "regression-mae_aef.png", MAE_PANELS[1], MAE_PANELS[2]))
    mae_fig["figure"], mae_fig["source"] = MAE_PANELS[0], FIG_URL + "regression-mae_aef.png"
    gm = mae_fig.set_index(["dataset", "model"]).value
    gr = pd.read_csv(figures).set_index(["dataset", "model"]).value
    rows = []
    for name in ("aster_ged", "openet_ensemble"):
        X, df = attach_embeddings(load_points(root, name), emb, "regression")
        tr, te = (df.split == "train").to_numpy(), (df.split == "test").to_numpy()
        y = df.label.to_numpy("float64")
        nbr = probes.knn_neighbors(X[tr], X[te], 3)
        preds = {"knn1": probes.knn_vote(y[tr][nbr], 1, "regression"),
                 "knn3": probes.knn_vote(y[tr][nbr], 3, "regression"),
                 "linear": probes.LeastSquares("regression").fit(X[tr], y[tr]).predict(X[te]),
                 "linear_no_intercept": linear_no_intercept("regression", X[tr], y[tr], X[te])}
        for m, p in preds.items():
            g = "linear" if m == "linear_no_intercept" else m
            rows.append(dict(dataset=name, model=m, ours_r2=probes.r2_score(y[te], p),
                             google_r2=gr.get((name, g), np.nan), ours_mae=float(np.abs(p - y[te]).mean()),
                             google_mae=gm.get((name, g), np.nan)))
    return pd.DataFrame(rows), mae_fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["pull", "years", "openet", "aster"])
    ap.add_argument("--root", default="data/zenodo_16585402/extracted/evaluation")
    ap.add_argument("--embeddings", default="data/embeddings/embeddings.parquet")
    ap.add_argument("--lead-dir", default="data/embeddings_lead")
    ap.add_argument("--figdir", default="data/paper_figures")
    ap.add_argument("--figures", default="google_reported_figures.csv")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out)
    if a.step == "pull":
        import logging
        from .sample_embeddings import run_requests
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
        main_emb = pd.read_parquet(a.embeddings, columns=["x", "y", "year"])
        req = shift_requests(a.root).merge(main_emb, how="left", indicator=True)
        req = req[req._merge == "left_only"][["x", "y", "year"]].reset_index(drop=True)
        logging.info("%d point-years to pull", len(req))
        run_requests(req, a.lead_dir, workers=3)
    elif a.step == "years":
        run_years(a.root, load_all_embeddings(a.embeddings, a.lead_dir), a.figures).to_csv(
            out / "lead_year_sensitivity.csv", index=False)
    elif a.step == "openet":
        df = run_openet(a.root, pd.read_parquet(a.embeddings))
        df.to_csv(out / "lead_openet_month.csv", index=False)
        print(df.round(4).to_string())
    else:
        df, fig = run_aster(a.root, pd.read_parquet(a.embeddings), a.figdir, a.figures)
        fig.to_csv("google_reported_mae.csv", index=False)
        df.to_csv(out / "lead_aster.csv", index=False)
        print(df.round(4).to_string())


if __name__ == "__main__":
    main()
