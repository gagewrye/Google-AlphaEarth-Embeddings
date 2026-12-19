"""Papua local-labels lead on synthetic chips (CPU only)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import papua_labels as pl  # noqa: E402


def _chips(root, regions=("a", "b", "papua"), n=8, px=16, seed=0):
    """Mangrove disc on water, plus a coastal-forest band. In 'papua' the forest embedding sits
    next to mangrove, so models trained elsewhere confuse the two."""
    rng = np.random.default_rng(seed)
    dirs = rng.normal(size=(11, 64))
    for ri, r in enumerate(regions):
        d = root / r
        d.mkdir(parents=True)
        dd = dirs.copy()
        if r == "papua":
            dd[7] = dirs[0] + 0.6 * rng.normal(size=64)
        rows = []
        for i in range(n):
            yy, xx = np.mgrid[:px, :px]
            cx, cy = rng.integers(4, px - 4, 2)
            y = np.where((xx - cx) ** 2 + (yy - cy) ** 2 < 16, 1, 4).astype(np.uint8)
            y[-4:] = 8
            y[:1] = 255
            cls = np.where(y == 255, 4, y) - 1
            x = dd[cls].transpose(2, 0, 1) + rng.normal(size=(64, px, px)) * 0.3
            x = (x / np.linalg.norm(x, axis=0, keepdims=True)).astype(np.float16)
            np.savez_compressed(d / f"chip_{i:04d}.npz", x=x, y=y)
            rows.append(dict(chip=f"chip_{i:04d}", kind="mangrove", x0=0, y1=0,
                             lon=ri * 10 + i * 0.2 + 0.05, lat=0.05, region=r, crs="EPSG:32601"))
        pd.DataFrame(rows).to_csv(d / "index.csv", index=False)


def test_nested_order_is_nested_and_balanced():
    y = np.array([1] * 50 + [8] * 50 + [4] * 3)
    o = pl.nested_order(y, [1, 8, 4], 40, np.random.default_rng(0))
    assert len(set(o)) == 40
    assert (y[o[:6]] == 1).sum() == 2 and (y[o[:6]] == 8).sum() == 2 and (y[o[:6]] == 4).sum() == 2
    assert (y[o] == 4).sum() == 3 and abs((y[o] == 1).sum() - (y[o] == 8).sum()) <= 1
    assert set(y[pl.nested_order(y, [1, 8], 20, np.random.default_rng(0))]) == {1, 8}


def test_knn_pool_matches_sklearn():
    from sklearn.neighbors import KNeighborsClassifier
    rng = np.random.default_rng(0)
    Xp, yp = rng.normal(size=(300, 8)).astype(np.float32), rng.integers(1, 5, 300)
    Xl, yl = rng.normal(size=(20, 8)).astype(np.float32), rng.integers(1, 5, 20)
    Xte = rng.normal(size=(100, 8)).astype(np.float32)
    k = pl.KNNPool(Xp, yp, Xte)
    ref = lambda X, y: KNeighborsClassifier(5, metric="cosine").fit(X, y).predict(Xte)  # noqa: E731
    assert (k.predict() == ref(Xp, yp)).all()
    both = k.predict(np.arange(100), Xl, yl)
    assert (both == ref(np.concatenate([Xp, Xl]), np.concatenate([yp, yl]))).mean() >= 0.99
    assert (k.predict(np.arange(10, 20), Xl, yl) == both[10:20]).all()


def test_scores_from_confusion():
    y = np.array([1, 1, 1, 8, 8, 4])
    pred = np.array([1, 1, 8, 1, 8, 4])
    s = pl.scores(pl.confusion(y, pred))
    assert s["mangrove_iou"] == pytest.approx(2 / 4) and s["coastal_forest_iou"] == pytest.approx(1 / 3)
    assert s["mangrove_precision"] == pytest.approx(2 / 3) and s["forest_called_mangrove"] == 0.5
    assert s["balanced_accuracy"] == pytest.approx((2 / 3 + 2 / 3) / 2)


def test_run_and_summarize(tmp_path):
    pytest.importorskip("torch")
    _chips(tmp_path / "chips")
    out = tmp_path / "out"
    kw = dict(draws=2, ns=(10, 40), n_test=1500, pool_per_region=400, epochs=3, min_steps=30,
              batch=128)
    assert pl.run(tmp_path / "chips", out, seeds=(0, 1), **kw) == 2
    assert pl.run(tmp_path / "chips", out, seeds=(0, 1), **kw) == 0
    df = pl.load(out)
    assert len(df) == 2 * 2 * 3 * 2 * 3          # seeds x draws x models x draw types x n
    assert (df.min_label_test_km >= pl.BUFFER_KM).all() and (df.label_chips == 3).all()
    mf = df[(df.draw_type == "mangrove_forest") & (df.n == 40)]
    assert (mf.local_mangrove + mf.local_forest == 40).all() and (mf.local_mangrove == 20).all()
    z = df[df.n == 0]
    a = z[z.draw_type == "stratified"].mangrove_iou.values
    assert np.allclose(a, z[z.draw_type == "mangrove_forest"].mangrove_iou.values)
    # local labels help logistic regression on the shifted forest class
    lr = df[df.model == "logreg"].groupby("n").mangrove_iou.mean()
    assert lr[40] > lr[0]
    s = pl.summary_frame(df, "abc", "2026-12-17")
    assert list(s.columns) == pl.SUMMARY_COLS and len(s) == 2 * 3 * 2 * 3 * len(pl.METRICS)
    c = pl.curve(df)
    assert (c.repeats == 4).all()
    # confusion is only kept for n in CM_AT; with ns=(10, 40) that is n = 0
    cf = pl.confusion_frame(out)
    assert set(cf.n) == {0} and np.allclose(cf.filter(like="pred_").sum(1), 1)
    assert "Confusion at n = 0" in pl.tables_md(df, cf)
