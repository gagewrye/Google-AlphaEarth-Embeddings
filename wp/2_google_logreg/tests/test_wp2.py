"""Synthetic-data tests for WP2 (no Earth Engine, no downloads)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aef_eval import datasets, probes, run_eval, sample_embeddings  # noqa: E402
from aef_eval.datasets import BANDS  # noqa: E402

MS = {y: int(pd.Timestamp(f"{y}-01-01").value // 10**6) for y in range(2017, 2024)}


def blobs(n_classes, n_per, rng, sep=4.0):
    centers = rng.normal(size=(n_classes, 64)) * sep / 8
    y = np.repeat(np.arange(n_classes), n_per)
    X = centers[y] + rng.normal(size=(len(y), 64))
    return (X / np.linalg.norm(X, axis=1, keepdims=True)).astype("float32"), y


def test_midpoint_year():
    assert datasets.midpoint_year([MS[2019]], [MS[2020]])[0] == 2019          # Jan-1 to Jan-1
    d = int(pd.Timestamp("2018-10-09").value // 10**6)
    assert datasets.midpoint_year([d], [d])[0] == 2018                         # single date
    s, e = (int(pd.Timestamp(t).value // 10**6) for t in ("2017-09-01", "2018-09-01"))
    assert datasets.midpoint_year([s], [e])[0] == 2018                         # 12 months, centred


def test_utm_and_batches():
    assert sample_embeddings.utm_epsg([-100.0, 20.0, 179.99], [40.0, -25.0, 0.0]).tolist() == \
        [32614, 32734, 32660]
    req = pd.DataFrame({"x": np.linspace(-101, -99, 25), "y": 40.0, "year": [2019] * 10 + [2020] * 15})
    b = sample_embeddings.plan_batches(req, batch=10)
    assert sorted(len(v) for v in b.values()) == [5, 10, 10]
    assert sum(len(v) for v in b.values()) == 25
    assert list(b) == list(sample_embeddings.plan_batches(req.sample(frac=1, random_state=0), 10))


def test_balanced_accuracy_and_r2():
    assert probes.balanced_accuracy([0, 0, 0, 1], [0, 0, 0, 0]) == 0.5
    assert probes.balanced_accuracy([0, 0, 1, 1], [0, 1, 1, 1]) == 0.75
    assert probes.r2_score([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == 1.0
    assert probes.r2_score([1.0, 2.0, 3.0], [2.0, 2.0, 2.0]) == 0.0


def test_knn_matches_sklearn_and_tie_break():
    from sklearn.neighbors import KNeighborsClassifier
    rng = np.random.default_rng(0)
    X, y = blobs(2, 60, rng)        # two classes: k=3 can never tie, so sklearn must agree
    Xte, _ = blobs(2, 40, rng)
    nbr = probes.knn_neighbors(X, Xte, 3, chunk=17)
    for k in (1, 3):
        ref = KNeighborsClassifier(n_neighbors=k).fit(X, y).predict(Xte)
        assert (probes.knn_vote(y[nbr], k, "classification") == ref).all()
    lab = np.array([[2, 0, 1], [1, 0, 0], [5, 5, 3]])   # three-way tie -> nearest neighbour
    assert probes.knn_vote(lab, 3, "classification").tolist() == [2, 0, 5]
    assert probes.knn_vote(lab.astype(float), 3, "regression").tolist() == [1.0, 1 / 3, 13 / 3]


def test_least_squares_matches_ridge_limit():
    from sklearn.linear_model import Ridge, RidgeClassifier
    rng = np.random.default_rng(1)
    X, y = blobs(4, 80, rng)
    Xte, _ = blobs(4, 50, rng)
    ours = probes.LeastSquares("classification").fit(X, y).predict(Xte)
    assert (ours == RidgeClassifier(alpha=1e-10).fit(X, y).predict(Xte)).mean() > 0.99
    t = X @ rng.normal(size=64) + 0.01 * rng.normal(size=len(X))
    ours = probes.LeastSquares("regression").fit(X, t).predict(Xte)
    assert np.allclose(ours, Ridge(alpha=1e-10).fit(X, t).predict(Xte), atol=1e-4)
    # fewer samples than features: interpolates the training targets
    m = probes.LeastSquares("classification").fit(X[::40], y[::40])
    assert (m.predict(X[::40]) == y[::40]).all()


def test_tuned_probe_uses_training_labels_only():
    rng = np.random.default_rng(2)
    X, y = blobs(3, 10, rng)
    m, info = probes.fit_logreg_cv(X, y, seed=0)
    assert info["cv_folds"] == 5 and info["C"] in probes.C_GRID[info["scale"]]
    assert info["class_weight"] == "none"      # balanced labels: the weight sweep is a no-op
    assert probes.balanced_accuracy(y, m.predict(X)) > 0.8
    # one label per class: CV is impossible, fixed setting is used
    m1, info1 = probes.fit_logreg_cv(X[::10], y[::10], seed=0)
    assert info1["cv_folds"] == 0 and info1["C"] == probes.C_NO_CV and info1["scale"] == "raw"
    # imbalanced labels: both class-weight options are actually scored
    keep = np.r_[0:10, 10:14, 20:23]
    _, info2 = probes.fit_logreg_cv(X[keep], y[keep], seed=0)
    assert info2["cv_folds"] == 3 and info2["class_weight"] in ("none", "balanced")
    t = X @ rng.normal(size=64)
    r, infor = probes.fit_ridge_cv(X, t, seed=0)
    assert infor["C"] in probes.RIDGE_GRID and probes.r2_score(t, r.predict(X)) > 0.5


def test_draw_indices_balanced_and_deterministic():
    strata = np.array([0] * 50 + [1] * 7 + [2] * 20)
    a = run_eval.draw_indices(strata, 10, np.random.default_rng(3))
    assert np.bincount(strata[a]).tolist() == [10, 7, 10] and len(set(a)) == len(a)
    assert (a == run_eval.draw_indices(strata, 10, np.random.default_rng(3))).all()


def test_change_dot_product():
    rng = np.random.default_rng(4)
    a = rng.normal(size=(200, 64))
    b = a.copy()
    y = np.r_[np.zeros(100, int), np.ones(100, int)]
    b[100:] = rng.normal(size=(100, 64))        # changed rows get an unrelated "after" embedding
    s, thr, d = probes.change_dot_product(np.hstack([a, b]), y)
    assert s > 0.95 and d[:100].max() < 1e-9


def _write_eval(root, name, df, n_max, reps_max, change=False):
    spec = datasets.SPECS[name]
    p = Path(root) / spec.path
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False)
    pre = "change_" if change else ""
    mt = "classification" if spec.task != "regression" else "regression"
    groups = []
    for n, r in ((1, 4), (10, 3), (n_max, reps_max)):
        for model, cfg in (("knn", {"k": 1}), ("knn", {"k": 3}), ("linear", None)):
            if n == 1 and cfg == {"k": 3}:
                continue
            g = {"id": f"{name}_{n}", "repeats_n": r, "samples_n": n, "model_type": pre + model,
                 "metrics_type": mt}
            if cfg:
                g["model_config"] = cfg
            groups.append(g)
    (p.parent / (p.stem + "_trial_groups.json")).write_text(json.dumps(groups))


@pytest.fixture()
def synthetic_root(tmp_path):
    """Three tiny evaluations in the released file layout plus matching embeddings."""
    rng = np.random.default_rng(5)
    emb_rows = []

    def points(X, year):
        x = rng.uniform(-100, -90, len(X)).round(6)
        yy = rng.uniform(30, 40, len(X)).round(6)
        e = pd.DataFrame(X, columns=BANDS)
        e.insert(0, "year", year)
        e.insert(0, "y", yy)
        e.insert(0, "x", x)
        emb_rows.append(e)
        return x, yy

    # classification, imbalanced train split (like canada_crops_coarse)
    X, y = blobs(3, 60, rng)
    x, yy = points(X, 2019)
    split = np.where(rng.random(len(y)) < 0.5, "train", "test")
    split[np.flatnonzero(y == 2)[15:]] = "test"            # class 2 has only 15 train rows
    split[np.flatnonzero(y == 2)[:15]] = "train"
    _write_eval(tmp_path, "canada_crops_coarse", pd.DataFrame({
        "x": x, "y": yy, "label": y, "split": split,
        "valid_time_start_ms": MS[2019], "valid_time_end_ms": MS[2020]}), 15, 3)
    # regression with partition bins
    Xr, _ = blobs(1, 300, rng)
    t = Xr @ rng.normal(size=64) * 10
    x, yy = points(Xr, 2017)
    part = pd.qcut(t, 5, labels=False)
    split = np.array(["test"] * len(t), dtype=object)
    for b in range(5):
        split[np.flatnonzero(part == b)[:20]] = "train"
    _write_eval(tmp_path, "aster_ged", pd.DataFrame({
        "x": x, "y": yy, "label": t, "partition": part, "split": split,
        "valid_time_start_ms": MS[2017], "valid_time_end_ms": MS[2018]}), 20, 1)
    # change detection: before/after years at the same point; two rows have no embedding
    Xb, _ = blobs(1, 160, rng)
    yc = np.r_[np.zeros(80, int), np.ones(80, int)]
    Xa = Xb + 0.02 * rng.normal(size=Xb.shape).astype("float32")
    Xa[80:] = blobs(1, 80, rng)[0]
    x, yy = points(Xb, 2018)
    e = pd.DataFrame(Xa, columns=BANDS)
    e.insert(0, "year", 2019), e.insert(0, "y", yy), e.insert(0, "x", x)
    e.loc[:1, BANDS] = np.nan
    emb_rows.append(e)
    split = np.array((["train"] * 30 + ["test"] * 50) * 2)
    _write_eval(tmp_path, "lcmap_lcc", pd.DataFrame({
        "x": x, "y": yy, "label": yc, "split": split,
        "valid_time_start_before_ms": MS[2018], "valid_time_end_before_ms": MS[2019],
        "valid_time_start_after_ms": MS[2019], "valid_time_end_after_ms": MS[2020]}), 30, 1,
        change=True)
    return tmp_path, pd.concat(emb_rows, ignore_index=True)


def test_run_dataset_end_to_end(synthetic_root):
    root, emb = synthetic_root
    req = datasets.point_requests(root, ["canada_crops_coarse", "aster_ged", "lcmap_lcc"])
    assert len(req) == 180 + 300 + 2 * 160

    c = run_eval.run_dataset("canada_crops_coarse", root, emb, seeds=[0, 1])
    assert set(c.model) == {"knn1", "knn3", "linear", "tuned", "tuned_full_split"}
    assert not ((c.model == "knn3") & (c.n_per_class == 1)).any()
    top = c[(c.n_per_class == 15) & (c.model != "tuned_full_split")]
    assert (top.repeats == 3).all() and (top.n_train == 45).all() and top.value.min() > 0.7
    assert c[c.model == "tuned_full_split"].n_train.iloc[0] > 45
    one = c[(c.n_per_class == 1) & (c.model == "tuned")]
    assert (one.cv_folds == 0).all()                       # one label per class: no CV
    assert c.value.between(0, 1).all()
    a, b = (c[(c.seed == s) & (c.n_per_class == 10)].value.to_numpy() for s in (0, 1))
    assert not np.allclose(a, b)                           # seeds draw different labels

    r = run_eval.run_dataset("aster_ged", root, emb, seeds=[0])
    full = r[r.n_per_class == 20]
    assert (full.n_train == 100).all() and full.boot_std.notna().all()
    assert full.set_index("model").value["tuned"] > 0.5 and (r.metric == "r2").all()

    ch = run_eval.run_dataset("lcmap_lcc", root, emb, seeds=[0])
    assert ch.n_rows_dropped.iloc[0] == 2                  # rows without an embedding are dropped
    assert ch[ch.model == "dot_product"].value.iloc[0] > 0.9
    assert ch[(ch.model == "tuned") & (ch.n_per_class == 30)].value.iloc[0] > 0.9


def test_tables_and_summary(synthetic_root, tmp_path):
    from aef_eval import make_tables
    root, emb = synthetic_root
    per = tmp_path / "per_dataset"
    per.mkdir()
    for name in ("canada_crops_coarse", "aster_ged", "lcmap_lcc"):
        df = run_eval.run_dataset(name, root, emb, seeds=[0, 1])
        df["commit"], df["date"] = "abc1234", "2026-12-16"
        df.to_csv(per / f"{name}.csv", index=False)
    trials = make_tables.load_trials(per)
    s = make_tables.summary(trials)
    assert list(s.columns) == make_tables.SUMMARY_COLS and len(s) == len(trials)
    assert set(s.metric) == {"balanced_accuracy", "r2"} and (s.package == "wp2").all()
    assert "ridge_cv" in set(s.model) and "logreg_cv" in set(s.model)
    agg = make_tables.over_seeds(trials)
    fig = pd.DataFrame([dict(dataset=d, model=m, value=0.5) for d in ("canada_crops_coarse", "aster_ged", "lcmap_lcc")
                        for m in ("knn1", "knn3", "linear", "dot_product")])
    printed = pd.DataFrame({"dataset": ["aster_ged"], "model": ["best"], "value": [0.72]})
    tm = make_tables.table_max(agg, fig, printed)
    assert len(tm) == 3 and tm.tuned.notna().all() and tm.tuned_minus_ours_best_sd.notna().all()
    assert tm.set_index("dataset").tuned_full_split.notna()["canada_crops_coarse"]
    tl = make_tables.table_lowshot(agg)
    assert len(tl) == 6 and set(tl.n_per_class) == {1, 10}
    assert "canada_crops_coarse" in make_tables.md_max(tm) and "aster_ged" in make_tables.md_lowshot(tl)


def test_lead_year_shift_and_openet_month(synthetic_root, tmp_path):
    from aef_eval import lead_checks
    root, emb = synthetic_root
    names = ("canada_crops_coarse", "aster_ged")
    req = lead_checks.shift_requests(root, names)
    assert set(req.year) == {2018, 2020} | {2018}          # 2019 +-1; 2017 + 1 (2016 is out of range)
    # neighbouring-year embeddings: same vectors plus noise for 2018/2020
    rng = np.random.default_rng(6)
    extra = []
    for y in (2018, 2020):
        e = emb[emb.year.isin([2017, 2019])].copy()
        e = e[e.year + (1 if y == 2018 else 1) == y] if y == 2020 else e[e.year == 2017].assign(year=2018)
        e = e.assign(year=y)
        e[BANDS] = e[BANDS].to_numpy() + 0.01 * rng.normal(size=(len(e), 64)).astype("float32")
        extra.append(e)
    e = emb[emb.year == 2019].assign(year=2018)
    allemb = pd.concat([emb] + extra + [e], ignore_index=True).drop_duplicates(["x", "y", "year"])
    fig = pd.DataFrame([dict(dataset=d, model=m, value=0.5) for d in names for m in ("knn1", "knn3", "linear")])
    fig.to_csv(tmp_path / "fig.csv", index=False)
    out = lead_checks.run_years(root, allemb, tmp_path / "fig.csv", names=names)
    got = out.dropna(subset=["model"])
    assert set(got.dataset) == set(names) and (got.delta.abs() < 0.2).all()
    assert out[(out.dataset == "aster_ged") & (out["shift"] == -1)].note.notna().all()

    # OpenET-like task: the label depends on the month and on the embedding
    n = 600
    X = blobs(1, n, rng)[0]
    month = rng.integers(1, 13, n)
    y = 50 + 40 * np.sin(2 * np.pi * (month - 1) / 12) + 100 * X[:, 0] + rng.normal(size=n)
    x, yy = rng.uniform(-110, -100, n).round(6), rng.uniform(35, 45, n).round(6)
    start = np.array([int(pd.Timestamp(f"2020-{m:02d}-01").value // 10**6) for m in month])
    p = Path(root) / datasets.SPECS["openet_ensemble"].path
    p.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"x": x, "y": yy, "label": y, "partition": 0, "split": np.where(np.arange(n) < 300, "train", "test"),
                  "valid_time_start_ms": start, "valid_time_end_ms": start + 86400000 * 28}).to_csv(p, index=False)
    e = pd.DataFrame(X, columns=BANDS)
    e.insert(0, "year", 2020), e.insert(0, "y", yy), e.insert(0, "x", x)
    r = lead_checks.run_openet(root, e).set_index(["model", "features"]).r2
    assert r[("ridge_cv", "embedding + month one-hot")] > r[("linear_lstsq", "embedding")] + 0.1
    assert r[("ridge_cv", "embedding + month one-hot")] > 0.8
