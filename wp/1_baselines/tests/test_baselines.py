"""Synthetic-data tests for the WP1 baseline harness (no Earth Engine, no model weights)."""
import json

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from baselines import SUMMARY_COLUMNS  # noqa: E402
from baselines import ee_features as E  # noqa: E402
from baselines import features as F  # noqa: E402
from baselines import harness as H  # noqa: E402
from baselines import pools as P  # noqa: E402
from baselines import probes as M  # noqa: E402


def synthetic_chips(root, regions=("a", "b", "c", "d"), n=8, px=32, seed=0):
    """Chips in the shared layout: classes 1 (disc) and 4 (background) separable in the
    embedding, with a per-region shift; a strip of ignore pixels."""
    rng = np.random.default_rng(seed)
    dirs = rng.normal(size=(11, 64))
    for ri, r in enumerate(regions):
        d = root / "chips" / r
        d.mkdir(parents=True)
        shift = rng.normal(size=64) * 0.3
        rows = []
        for i in range(n):
            yy, xx = np.mgrid[:px, :px]
            cx, cy = rng.integers(0, px, 2)
            y = np.where((xx - cx) ** 2 + (yy - cy) ** 2 < (px // 3) ** 2, 1, 4).astype(np.uint8)
            y[:2] = 255
            cls = np.where(y == 255, 4, y) - 1
            x = dirs[cls].transpose(2, 0, 1) + shift[:, None, None] + rng.normal(size=(64, px, px)) * 0.5
            x = (x / np.linalg.norm(x, axis=0, keepdims=True)).astype(np.float16)
            np.savez_compressed(d / f"chip_{i:04d}.npz", x=x, y=y)
            rows.append(dict(chip=f"chip_{i:04d}", kind="mangrove", x0=500000 + 1000 * i,
                             y1=2000000, lon=ri * 10 + i * 0.2, lat=i * 0.2, region=r,
                             crs="EPSG:32601"))
        pd.DataFrame(rows).to_csv(d / "index.csv", index=False)
    return root


# ------------------------------------------------------------------ pools
def test_sample_index_matches_compare_pixel(tmp_path):
    from mangrove_embed.pixel import sample_pixels
    synthetic_chips(tmp_path)
    index = P.read_chip_index(tmp_path / "chips", "a")
    labels = [np.load(p)["y"] for p in index.path]
    ci, pi = P.sample_index(labels, 500, np.random.default_rng(7))
    X, Y = sample_pixels(list(index.path), 500, 7)
    mine = np.stack([np.load(index.path[c])["x"].reshape(64, -1)[:, p] for c, p in zip(ci, pi)])
    assert np.array_equal(mine.astype(np.float32), X)
    assert np.array_equal([labels[c].reshape(-1)[p] for c, p in zip(ci, pi)], Y)


def test_chip_pool_splits_are_disjoint_by_chip(tmp_path):
    synthetic_chips(tmp_path)
    pool, index = P.build_chip_pool(tmp_path / "chips", "b", 0, n_train=400, n_val=100,
                                    n_test=600, block_deg=0.3)
    assert not set(pool["train"]["ci"]) & set(pool["val"]["ci"])
    assert set(pool["test"]["ci"]) == set(range(len(index)))
    assert (pool["test"]["y"] != 255).all() and set(pool["test"]["y"]) <= {1, 4}
    assert abs(len(pool["test"]["y"]) - 600) < 10
    # pixel coordinates: pixel (0, 0) of chip 0 is half a pixel inside the corner
    lon, lat = P.pixel_lonlat(index.iloc[0], np.array([0]), px=32)
    from pyproj import Transformer
    x, y = Transformer.from_crs("EPSG:4326", "EPSG:32601", always_xy=True).transform(lon, lat)
    assert abs(x[0] - 500005) < 1e-3 and abs(y[0] - 1999995) < 1e-3


# ------------------------------------------------------------------ grids and transforms
def test_grids():
    g = E.chip_grid(1000, 5000, "EPSG:32601", margin=64)
    assert g["dimensions"] == {"width": 256, "height": 256}
    assert g["affineTransform"]["translateX"] == 360 and g["affineTransform"]["translateY"] == 5640
    h = E.centred_grid(1000, 5000, "EPSG:32601")
    t = h["affineTransform"]
    assert t["translateX"] + 112 * 30 == 1000 + 640 and t["translateY"] - 112 * 30 == 5000 - 640
    # the chip corner sits 2720 m inside the HLS patch, as features.TOKEN_GEOM assumes
    assert 1000 - t["translateX"] == 2720


def test_feature_transforms():
    xy = F.xy_encode([0, 90], [0, 30])
    assert np.allclose(xy[0], [0, 1, 0, 1]) and np.allclose(xy[1], [0.5, np.sqrt(3) / 2, 1, 0], atol=1e-6)
    b = np.full((1, 10), 0.1, np.float32)
    b[0, 6], b[0, 2], b[0, 1], b[0, 8] = 0.5, 0.1, 0.2, 0.05      # B8, B4, B3, B11
    f = F.s2_features(b)
    assert f.shape == (1, 12)
    assert np.isclose(f[0, 10], 0.4 / 0.6) and np.isclose(f[0, 11], 0.15 / 0.25)
    assert np.isnan(F.nan_nodata(np.array([E.NODATA, 1.0]))[0])


def test_interp_tokens_reproduces_a_linear_field():
    h = w = 5
    rr, cc = np.mgrid[:h, :w]
    tok = np.stack([2.0 * rr + 3.0 * cc, rr - cc], -1)
    u_r, u_c = np.array([0.0, 1.25, 3.9, 4.0]), np.array([0.0, 2.5, 0.1, 4.0])
    out = F.interp_tokens(tok, u_r, u_c)
    assert np.allclose(out[:, 0], 2 * u_r + 3 * u_c, atol=1e-5)
    assert np.allclose(out[:, 1], u_r - u_c, atol=1e-5)
    # chip pixels stay inside the stored token crops
    for name, n in (("clay", 18), ("prithvi", 4)):
        ur, uc = F.token_coords(np.array([0, 128 * 128 - 1]), name)
        assert ur.min() > 0 and ur.max() < n - 1 and uc.min() > 0 and uc.max() < n - 1


# ------------------------------------------------------------------ probes
def _blobs(n=600, d=8, k=3, seed=0, sep=3.0):
    rng = np.random.default_rng(seed)
    y = rng.integers(1, k + 1, n)
    centers = rng.normal(size=(k + 1, d)) * sep
    return (centers[y] + rng.normal(size=(n, d))).astype(np.float32), y


def test_knn_matches_sklearn():
    from sklearn.neighbors import KNeighborsClassifier
    X, y = _blobs(sep=1.0)
    Xt, _ = _blobs(n=200, seed=1, sep=1.0)
    pred = M.knn_predict(X, y, Xt, (1, 3), chunk_mb=1)
    assert np.array_equal(pred[1], KNeighborsClassifier(1).fit(X, y).predict(Xt))
    # k=3 can only differ from sklearn on three-way ties, where we take the nearest neighbour
    sk = KNeighborsClassifier(3).fit(X, y)
    three_way = sk.predict_proba(Xt).max(1) < 0.5
    assert np.array_equal(pred[3][~three_way], sk.predict(Xt)[~three_way])
    assert np.array_equal(pred[3][three_way], pred[1][three_way])


def test_linear_probe_is_least_squares():
    X, y = _blobs()
    for n in (len(X), 5):                       # over- and under-determined
        W, classes = M.linear_fit(X[:n], y[:n])
        A = np.c_[X[:n], np.ones(n)].astype(np.float64)
        T = np.where(y[:n, None] == classes[None], 1.0, -1.0)
        ref = np.linalg.lstsq(A, T, rcond=None)[0]
        assert np.allclose(A @ W.numpy(), A @ ref, atol=1e-3)
    assert (M.linear_predict(X, y, X) == y).mean() > 0.95


def test_logreg_matches_sklearn():
    from sklearn.linear_model import LogisticRegression
    X, y = _blobs(sep=0.7)
    W, b, classes = M.logreg_fit(X, y)
    sk = LogisticRegression(max_iter=3000).fit(X, y)
    assert np.abs(M.affine_proba(W, b, X) - sk.predict_proba(X)).max() < 5e-3


def test_mlp_and_metrics():
    X, y = _blobs(n=2000)
    net, classes = M.mlp_fit(X[:1500], y[:1500], X[1500:], y[1500:], epochs=10, batch=128)
    pred = classes[M.mlp_proba(net, X[1500:]).argmax(1)]
    assert (pred == y[1500:]).mean() > 0.95
    m = M.class_metrics(np.array([1, 1, 4, 4, 4]), np.array([1, 4, 4, 4, 1]))
    assert np.isclose(m["mangrove_iou"], 1 / 3)
    assert np.isclose(m["balanced_accuracy"], 0.5 * (1 / 2 + 2 / 3))
    assert np.isclose(m["balanced_accuracy_11class"], 0.5 * (1 / 2 + 2 / 3))
    iou, thr = M.tuned_iou(np.array([1, 1, 0, 0], bool), np.array([.9, .4, .3, .1]),
                           np.array([1, 0], bool), np.array([.45, .2]))
    assert iou == 1.0 and thr == 0.4      # ties go to the threshold nearest 0.5
    idx = M.few_shot_index(np.array([1, 1, 1, 4, 4, 7]), 2, np.random.default_rng(0))
    assert len(idx) == 5


def test_scaler_handles_missing():
    X = np.array([[1.0, np.nan], [3.0, 2.0]], np.float32)
    mu, sd = M.fit_scaler(X)
    Z = M.apply_scaler(X.copy(), mu, sd)                 # scaling is in place
    assert np.allclose(Z[:, 0], [-1, 1]) and Z[0, 1] == 0
    assert np.allclose(M.apply_scaler(X.copy(), mu, sd, scale=False), [[1, 2], [3, 2]])


# ------------------------------------------------------------------ models that need no weights
def test_mosaiks_and_prithvi_shapes():
    from baselines import embed
    w = embed.mosaiks_weights(n=8)
    f = embed.mosaiks_map(torch.randn(10, 40, 40), w, pool=5)
    assert f.shape == (16, 40, 40) and (f >= 0).all()
    hls = np.random.rand(18, 224, 224).astype(np.float32)
    hls[0, :5] = E.NODATA
    x = embed.prithvi_input(hls, np.zeros(6, np.float32), np.ones(6, np.float32))
    assert x.shape == (6, 3, 224, 224) and np.allclose(x[0, 0, :5], 0.0001)
    assert np.allclose(x[1, 2], hls[13] * 10000, rtol=1e-5)       # band 1 of frame 2
    t, ll = embed.clay_time_latlon(np.array([0.0, 90.0]), np.array([0.0, 30.0]))
    assert t.shape == (2, 4) and np.allclose(ll[1], [0.5, np.sqrt(3) / 2, 1, 0], atol=1e-6)


# ------------------------------------------------------------------ end to end
def test_pipeline_end_to_end(tmp_path):
    shared = synthetic_chips(tmp_path / "shared")
    own, out = tmp_path / "own", tmp_path / "results"
    H.build_pools("chips", [0], own=own, shared=shared, n_train=300, n_val=60, n_test=400,
                  block_deg=0.3)
    H.extract_features("chips", ["aef", "xy"], [0], own=own, shared=shared)
    res = {}
    for name in ("aef", "xy"):
        df = H.run_job("chips", name, 0, own=own, shared=shared, out=out, shots={1: 3, 10: 2})
        assert list(df.columns) == SUMMARY_COLUMNS
        assert set(df.region) == {"a", "b", "c", "d"} and set(df.split) == {"loro_chips"}
        assert {"knn1", "knn3", "linear", "logreg", "mlp"} == set(df.model)
        assert set(df.n_labels.astype(str)) == {"1", "10", "max"}
        res[name] = df[df.metric == "mangrove_iou"].groupby(["model", "n_labels"]).value.mean()
    assert res["aef"]["logreg", "max"] > 0.8 > res["xy"]["logreg", "max"]
    assert res["aef"]["knn1", 10] > res["xy"]["knn1", 10]
    summary = H.summarize(out)
    assert len(summary) == sum(len(pd.read_csv(f)) for f in (out / "runs").glob("*.csv"))
    assert (out / "summary.csv").exists()
    from baselines import table
    text = table.build(out / "summary.csv", out / "table.md")
    assert "AlphaEarth (64)" in text and "XY (4)" in text and "kNN k=1 @10" in text


def test_ridge_probe_beats_least_squares_when_labels_match_dimension(tmp_path):
    # 3 classes x 10 labels = 30 training points in 28 dimensions: least squares nearly
    # interpolates and overfits, ridge with a leave-one-out penalty does not
    X, y = _blobs(n=3000, d=28, sep=0.6, seed=3)
    i = M.few_shot_index(y[:1000], 10, np.random.default_rng(0))
    pred, c = M.ridge_predict(X[i], y[i], X[1000:])
    ls = M.linear_predict(X[i], y[i], X[1000:])
    assert c in M.RIDGE_GRID
    assert (pred == y[1000:]).mean() > (ls == y[1000:]).mean() + 0.05
    # one label per class: fixed penalty, still a valid classifier
    j = M.few_shot_index(y[:1000], 1, np.random.default_rng(0))
    pred1, c1 = M.ridge_predict(X[j], y[j], X[1000:])
    assert c1 == M.RIDGE_FIXED and (pred1 == y[1000:]).mean() > 0.4
    # the job writes summary rows
    shared = synthetic_chips(tmp_path / "shared")
    own = tmp_path / "own"
    H.build_pools("chips", [0], own=own, shared=shared, n_train=300, n_val=60, n_test=400,
                  block_deg=0.3)
    H.extract_features("chips", ["aef"], [0], own=own, shared=shared)
    df = H.run_ridge_job("chips", "aef", 0, own=own, shared=shared, out=tmp_path / "r",
                         shots={1: 2, 10: 2})
    assert list(df.columns) == SUMMARY_COLUMNS and set(df.model) == {"ridge"}
    assert (tmp_path / "r" / "runs" / "loro_chips_ridge__aef__s0.csv").exists()


def test_lead_fcn11_report(tmp_path):
    from baselines import lead_fcn11 as L
    rng = np.random.default_rng(0)
    for name, base in (("aef", 0.80), ("s2s1", 0.82)):
        for seed in (0, 1):
            d = tmp_path / "fcn" / name / f"loro_fcn_s{seed}"
            d.mkdir(parents=True)
            for region in ("a", "b", "papua"):
                m = dict(mangrove_iou=base + rng.normal() * 0.01, mangrove_recall=0.9,
                         mangrove_precision=0.9, mangrove_px=1000, valid_px=3000,
                         mangrove_iou_tuned=base)
                (d / f"holdout_{region}.json").write_text(json.dumps(
                    dict(best_epoch=3, model_info=dict(params=123), test={region: m})))
    text = L.report(tmp_path)
    s = pd.read_csv(tmp_path / "summary.csv")
    assert list(s.columns) == SUMMARY_COLUMNS and set(s.features) == {"aef", "s2s1"}
    p = L.paired(s, "aef", "s2s1")
    assert len(p) == 3 and (p.seeds == 2).all() and abs(p["diff"].mean() - 0.02) < 0.02
    assert "exceeds twice its seed sd in" in text and p.sd.notna().all()
    assert "papua *" in text and "| AlphaEarth (64 ch) | 123 |" in text
    # balanced accuracy from precision/recall/pixel counts: recall 0.9, 100 false positives of 2000
    ba = s[s.metric == "balanced_accuracy"].value.iloc[0]
    assert abs(ba - 0.5 * (0.9 + 1 - 100 / 2000)) < 1e-6
