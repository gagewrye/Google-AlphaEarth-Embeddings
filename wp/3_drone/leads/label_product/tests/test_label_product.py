"""Synthetic tests for the label-product lead (no shared chips, no WP1 data, no network)."""
import numpy as np
import pandas as pd
import pytest

from drone_val import refit_v4
from leads.label_product import lp


def test_v4_label_and_agreement_counts():
    y3 = np.array([[[1, 1, 4, 4, 255, 255, 6, 1]]], np.uint8)
    g4 = np.array([[[1, 0, 1, 0, 1, 0, 0, 1]]], np.uint8)
    assert lp.v4_train_label(y3, g4).tolist() == [[[1, 255, 1, 4, 1, 255, 6, 1]]]
    assert lp.train_label("v4n", y3, g4).tolist() == [[[1, 12, 1, 4, 1, 255, 6, 1]]]
    assert lp.train_label("v3", y3, g4) is not None and (lp.train_label("v3", y3, g4) == y3).all()
    a = lp.agreement_row(y3, g4)
    assert (a["v3_label_defined"], a["v3_mangrove"], a["both"], a["v3_only"]) == (6, 3, 2, 1)
    assert (a["v4_only_defined"], a["v4_on_masked"], a["v4_mangrove_defined"]) == (1, 1, 3)
    assert a["iou_defined"] == pytest.approx(2 / 4) and a["iou_all_pixels"] == pytest.approx(2 / 5)
    assert a["v3_share"] == pytest.approx(0.5) and a["v4_share_of_masked"] == pytest.approx(0.5)


def test_shift_check_finds_a_one_pixel_offset():
    rng = np.random.default_rng(0)
    g = np.zeros((3, 22, 22), np.uint8)
    g[:, 5:15, 4:12] = 1
    g[:, rng.integers(0, 22, 40), rng.integers(0, 22, 40)] = 1
    y3 = np.where(g[:, 1:-1, 2:], 1, 4).astype(np.uint8)       # v3 = v4 seen one pixel to the east
    rows = pd.DataFrame(lp.shift_iou(y3, g))
    best = rows.loc[rows.iou.idxmax()]
    assert (best.dx_px, best.dy_px, best.iou) == (1, 0, 1.0)
    assert rows[(rows.dx_px == 0) & (rows.dy_px == 0)].iou.iloc[0] < 1.0


def make_chips(root, regions, n=6, px=16, seed=0, v4_shift=True):
    """Chips whose embedding encodes the v4 class: v4 mangrove is a subset of v3 mangrove, plus
    some v4 mangrove on v3-masked pixels. Returns the per-region v4 arrays (with lp.PAD margin)."""
    rng = np.random.default_rng(seed)
    centers = {1: rng.normal(size=64), 4: rng.normal(size=64), 6: rng.normal(size=64), 0: rng.normal(size=64)}
    for r, lon in regions:
        d = root / "chips" / r
        d.mkdir(parents=True)
        rows, gs = [], []
        for i in range(n):
            y = rng.choice([1, 4, 6, 255], size=(px, px)).astype(np.uint8)
            g = (y == 1) & (rng.random((px, px)) < 0.7)            # v3-only where this is False
            g |= (y == 255) & (rng.random((px, px)) < 0.5)         # v4 mangrove on masked pixels
            kind = np.where(g, 1, np.where(y == 1, 0, y))          # what the pixel "really" is
            x = np.zeros((64, px, px), np.float32)
            for c, v in centers.items():
                x[:, kind == c] = v[:, None]
            x += rng.normal(scale=0.2, size=x.shape)
            np.savez(d / f"chip_{i:04d}.npz", x=x.astype(np.float16), y=y)
            rows.append(dict(chip=f"chip_{i:04d}", lon=lon + i * 0.3, lat=5.0, region=r,
                             x0=1000.0 * i, y1=5000.0, crs="EPSG:32618"))
            gs.append(np.pad(g.astype(np.uint8), lp.PAD))
        pd.DataFrame(rows).to_csv(d / "index.csv", index=False)
        v = root / "data" / "label_product" / "v4"
        v.mkdir(parents=True, exist_ok=True)
        np.savez(v / f"{r}.npz", g=np.stack(gs))


def test_sampler_matches_the_repo_sampler_draw_for_draw(tmp_path):
    from mangrove_embed.pixel import sample_pixels
    make_chips(tmp_path, [("ra", 10.0)])
    idx = lp.read_chip_index(tmp_path / "chips", "ra")
    X, Y = sample_pixels(list(idx.path), 300, 7)
    labels = [np.load(p)["y"] for p in idx.path]
    ci, pi = lp.sample_index(labels, 300, np.random.default_rng(7))
    assert (np.array([labels[c].reshape(-1)[p] for c, p in zip(ci, pi)]) == Y).all()
    assert np.allclose(lp.gather(idx, ci, pi, "aef"), X)
    X2, Y2 = refit_v4.sample_with_labels(list(idx.path), dict(zip(idx.path, labels)), 300, 7)
    assert (Y2 == Y).all() and np.allclose(X2, X)


def test_s2s1_features_indices_and_nodata():
    S = np.full((2, 13), 0.2, np.float32)
    S[0, 6], S[0, 2] = 0.6, 0.2             # B8, B4 -> NDVI 0.5
    S[1, 0] = -9999.0
    F = lp.s2s1_features(S)
    assert F.shape == (2, 14) and F[0, 10] == pytest.approx(0.5) and F[0, 11] == pytest.approx(0.0)
    assert np.isnan(F[1, 0]) and (F[:, 12:] == S[:, 10:12]).all()
    mu, sd = lp.fit_scaler(F)
    assert np.isfinite(lp.apply_scaler(F, mu, sd, True)).all()


def test_loro_fold_four_combinations():
    rng = np.random.default_rng(0)
    n = 4000
    X = rng.normal(size=(2 * n, 3)).astype(np.float32)
    v3 = X[:, 0] > 0                         # v3 extent: the wide one
    v4 = X[:, 0] > 0.8                       # v4 extent: a subset of it
    y3 = np.where(v3, 1, np.where(X[:, 1] > 0, 4, 6)).astype(np.uint8)
    rows = pd.DataFrame(lp.loro_fold((X[:n], y3[:n], v4[:n]), (X[n:], y3[n:], v4[n:]), True, 0,
                                     ("v3", "v4", "v4n")))
    iou = rows.set_index(["train_labels", "test_labels"]).mangrove_iou
    assert iou[("v3", "v3")] > 0.9 and iou[("v4n", "v4")] > 0.9
    assert iou[("v3", "v4")] < 0.6 and iou[("v4n", "v3")] < 0.6    # the off-diagonal cells pay for the gap
    # leaving the v3-only pixels out of training leaves the boundary between the two extents
    assert iou[("v3", "v4")] < iou[("v4", "v4")] < iou[("v4n", "v4")]
    assert rows.set_index(["train_labels", "test_labels"]).train_px[("v4n", "v4")] == n
    px = rows.set_index(["train_labels", "test_labels"]).train_px
    assert px[("v3", "v3")] == n and px[("v4", "v4")] == n - int((v3[:n] & ~v4[:n]).sum())
    assert set(rows.n) == {n}                                       # both tests score every pool pixel


def test_native_pools_and_run_job(tmp_path):
    regions = [("ra", 10.0), ("rb", 20.0), ("rc", 30.0)]
    make_chips(tmp_path, regions)
    chips, data = tmp_path / "chips", tmp_path / "data"
    pool = lp.native_pool(chips, data, "aef", "ra", 0, n_train=300, n_val=50, n_test=400)
    g = lp.pool_v4(data, "ra", pool)
    y = pool["test"]["y"]
    assert not ((y == 1) & ~g["test"]).any()            # pixels only v3 calls mangrove are not drawn
    assert ((y == 255) & g["test"]).any()               # v4 mangrove on v3-masked pixels is
    assert not ((y == 255) & ~g["test"]).any()
    kw = dict(n_train=300, n_val=50, n_test=400)
    df = lp.run_job("aef", 0, chips, data, native=True, results=tmp_path / "res", pool_kw=kw)
    assert len(df) == 3 * 4 and set(df.region) == {"ra", "rb", "rc"}
    m = df.groupby(["train_labels", "test_labels"]).mangrove_iou.mean()
    assert m[("v4", "v4")] > 0.9 and m[("v3", "v3")] > 0.9
    dn = lp.run_job("aef", 0, chips, data, native=True, results=tmp_path / "res", pool_kw=kw,
                    variants=("v4n",), holdouts=["ra"])
    assert set(dn.train_labels) == {"v4n"} and (tmp_path / "res" / "runs" / "loro_native__aef__s0__v4n.csv").exists()
    v33 = df[(df.train_labels == "v3") & (df.test_labels == "v3")]
    assert (v33.n < 400).all()                           # v3 is scored only where its label is defined
    assert (tmp_path / "res" / "runs" / "loro_native__aef__s0.csv").exists()
    d = lp.summarize(tmp_path / "res")
    s = pd.read_csv(tmp_path / "res" / "summary.csv")
    assert list(s.columns) == lp.SUMMARY_COLUMNS and len(s) == 4 * len(d) and len(d) == 12 + 2
    lp.agree(chips, data, tmp_path / "res")
    text = lp.report(tmp_path / "res")
    assert "train v4, test v4" in text and "| ra |" in text


def test_products_scores_a_bundle_with_a_twelfth_class():
    from drone_val import products as P
    from test_wp3_drone import Oracle

    class Oracle12(Oracle):
        classes_ = np.array([1, 4, 6, 7, 12])

    X = np.zeros((3, 64), np.float32)
    X[:, 0] = [0.1, 0.4, 1.2]
    d = dict(x=np.zeros(3), emb={2022: X}, aux=dict(gmw2020=np.array([1, 0, 0]), class2020=np.array([1, 4, 255])))
    models = {("pooled", "logreg_v4nlabels", 0): dict(model=Oracle12(), classes=[1, 4, 6, 7, 12])}
    cands, ok, lab_ok, _ = P.site_candidates(d, dict(year=2022, holdout="r1"), 2020,
                                             dict(gmw4_2020=np.array([1, 0, 0], np.uint8)), models)
    got = dict((c[0], c[2].tolist()) for c in cands)
    assert got["alphaearth_logreg_v4nlabels_pooled"] == [True, False, False]
    assert lab_ok.tolist() == [True, True, False]


def test_refit_on_v4_labels(tmp_path):
    from mangrove_embed.pixel import load_index
    make_chips(tmp_path, [("ra", 10.0), ("rb", 20.0), ("rc", 30.0)])
    df = load_index(tmp_path / "chips", 0.1)
    labels = refit_v4.chip_labels(df, tmp_path / "data")
    assert set(np.unique(np.concatenate([v.ravel() for v in labels.values()]))) == {1, 4, 6, 255}
    cfg = dict(val_frac=0.2, n_train_per_region=400, n_val=200, n_test=300)
    bundle, res = refit_v4.fit_split(df, labels, "rc", 0, cfg)
    assert bundle["name"] == "logreg_v4labels" and bundle["train_regions"] == ["ra", "rb"]
    assert res["test_on"] == "rc" and res["mangrove_iou"] > 0.9 and bundle["classes"] == [1, 4, 6]
    labels = refit_v4.chip_labels(df, tmp_path / "data", "v4n")
    bundle, res = refit_v4.fit_split(df, labels, None, 0, cfg, "logreg_v4nlabels")
    assert bundle["classes"] == [1, 4, 6, 12] and bundle["name"] == "logreg_v4nlabels"
    assert res["mangrove_iou"] > 0.9
