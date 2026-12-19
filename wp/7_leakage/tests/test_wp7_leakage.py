"""Synthetic-data tests for the WP7 helpers (no Earth Engine, no shared data)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import wp7_leakage as L  # noqa: E402


def synthetic_chips(root, regions=("a", "b", "c"), side=8, px=16, seed=0):
    """side x side chips per region on a 2 km grid (chips are px * 10 m wide), with lon/lat
    consistent with the metric grid, a mangrove disc per chip and class-dependent embeddings."""
    rng = np.random.default_rng(seed)
    dirs = rng.normal(size=(11, 64))
    for ri, r in enumerate(regions):
        d = Path(root) / r
        d.mkdir(parents=True)
        rows = []
        for i in range(side * side):
            gx, gy = i % side, i // side
            yy, xx = np.mgrid[:px, :px]
            cx, cy = rng.integers(0, px, 2)
            y = np.where((xx - cx) ** 2 + (yy - cy) ** 2 < (px // 3) ** 2, 1, 4).astype(np.uint8)
            y[:2] = 255
            cls = np.where(y == 255, 4, y) - 1
            x = dirs[cls].transpose(2, 0, 1) + rng.normal(size=(64, px, px)) * 0.5
            x = (x / np.linalg.norm(x, axis=0, keepdims=True)).astype(np.float16)
            np.savez_compressed(d / f"chip_{i:04d}.npz", x=x, y=y)
            x0, y1 = 500_000 + gx * 2000.0, 2_000_000 + gy * 2000.0
            rows.append(dict(chip=f"chip_{i:04d}", kind="mangrove", x0=x0, y1=y1,
                             lon=ri * 10 + gx * 2 / L.KM_PER_DEG, lat=gy * 2 / L.KM_PER_DEG,
                             region=r, crs="EPSG:32601"))
        pd.DataFrame(rows).to_csv(d / "index.csv", index=False)


@pytest.fixture(scope="module")
def chips(tmp_path_factory):
    root = tmp_path_factory.mktemp("wp7")
    synthetic_chips(root / "chips")
    df = L.load_index(root / "chips")
    cache = L.build_cache(df, root / "cache")
    return root, df, cache


def test_blocks_match_repo_and_fraction_holds(chips):
    from mangrove_embed.seg.train import add_blocks
    _, df, _ = chips
    assert (L.block_ids(df, 0.05) == add_blocks(df, 0.05).block.values).all()
    assert len(set(L.block_ids(df, 0))) == len(df)
    for deg in (0, 0.03, 0.06):
        for seed in range(3):
            role, block, origin = L.make_split(df, deg, seed)
            assert set(role) == {"train", "val", "test"}
            for r in df.region.unique():
                reg = (df.region == r).values
                assert abs((role[reg] == "test").mean() - 0.2) < 0.13     # coarse blocks
                # whole blocks: no block is split between test and the rest
                assert not set(block[reg & (role == "test")]) & set(block[reg & (role != "test")])
    a, _, oa = L.make_split(df, 0.06, 0)
    b, _, ob = L.make_split(df, 0.06, 1)
    assert oa != ob and (a != b).any()
    assert (a == L.make_split(df, 0.06, 0)[0]).all()                      # reproducible


def test_buffer_and_control(chips):
    _, df, _ = chips
    role, _, _ = L.make_split(df, 0.03, 0)
    fit = np.isin(role, ["train", "val"])
    d0, overlap = L.nearest_km(df, role == "test", fit)
    assert np.isclose(d0.min(), 2.0) and not overlap.any()                # 2 km grid, 160 m chips
    buf = L.apply_buffer(df, role, 3.0)
    kept = np.isin(buf, ["train", "val"])
    d1, _ = L.nearest_km(df, buf == "test", kept)
    assert d1.min() >= 3.0 and (buf == "test").sum() == (role == "test").sum()
    ctrl = L.random_drop(df, role, buf, np.random.default_rng(0))
    for r in df.region.unique():
        reg = (df.region == r).values
        for part in ("train", "val"):
            assert (reg & (ctrl == part)).sum() == (reg & (buf == part)).sum()
    assert (L.apply_buffer(df, role, 0) == role).all()


def test_overlap_detected():
    df = L.add_centres(pd.DataFrame(dict(region="a", chip=["c0", "c1", "c2"],
                                         x0=[0.0, 700.0, 5000.0], y1=[0.0, 0.0, 0.0])))
    d, ov = L.nearest_km(df, np.array([True, False, False]), np.array([False, True, True]))
    assert np.isclose(d[0], 0.7) and ov[0]
    d, ov = L.nearest_km(df, np.array([False, False, True]), np.array([True, True, False]))
    assert np.isclose(d[0], 4.3) and not ov[0]


def test_sample_pixels_equals_repo(chips):
    from mangrove_embed.pixel import sample_pixels
    _, df, cache = chips
    paths = list(df.path[:20])
    X0, Y0 = sample_pixels(paths, 500, 3)
    X1, Y1 = L.sample_pixels(cache, cache.rows(paths), 500, 3)
    assert np.array_equal(X0, X1) and np.array_equal(Y0, Y1)


def test_scores_and_summary():
    assert L.scores(8, 2, 0, 10) == dict(mangrove_iou=0.8, balanced_accuracy=(1 + 10 / 12) / 2,
                                         mangrove_px=8, valid_px=20)
    pc = pd.DataFrame(dict(region=["a", "a", "b"], tp=[5, 3, 0], fp=[1, 1, 2], fn=[0, 0, 0],
                           tn=[4, 6, 8]))
    s = L.summarise(pc).set_index("region")
    assert np.isclose(s.loc["a", "mangrove_iou"], 0.8)
    assert np.isclose(s.loc["region_mean", "mangrove_iou"], 0.8)          # b has no mangrove pixel
    assert np.isclose(s.loc["micro", "mangrove_iou"], 8 / 12)


def test_sklearn_and_torch_runs(chips, tmp_path):
    pytest.importorskip("torch")
    _, df, cache = chips
    role, _, _ = L.make_split(df, 0.03, 0)
    pc, info = L.run_sklearn(cache, df, role, "logreg", 0, n_train_per_region=2000, n_val=1000)
    assert len(pc) == (role == "test").sum() and info["train_px"] > 0
    s = L.summarise(pc).set_index("region")
    assert s.loc["micro", "mangrove_iou"] > 0.9                           # separable synthetic classes
    pc2, info2 = L.run_torch(cache, df, role, "mlp_bn", 0, tmp_path / "run", "pooled", epochs=2,
                             device="cpu")
    s2 = L.summarise(pc2).set_index("region")
    # per-chip scoring agrees with the repo's own evaluation of the same checkpoint
    for r, iou in info2["repo_eval"].items():
        assert abs(s2.loc[r, "mangrove_iou"] - iou) < 1e-6
    assert not (tmp_path / "run" / "pooled_best.pt").exists()


def test_sweep_end_to_end(chips, tmp_path):
    import wp7_sweep as sweep
    import wp7_tables as tables
    root, _, _ = chips
    cfg = dict(chips_dir=str(root / "chips"), cache_dir=str(root / "cache"),
               runs_dir=str(tmp_path / "runs"), test_frac=0.2, val_frac=0.1,
               n_train_per_region=1000, n_val=500, epochs=1,
               experiments=dict(
                   blocks=dict(sklearn=dict(block_deg=[0, 0.03], seeds=[[0, 0], [0, 1], [1, 0]])),
                   buffer=dict(sklearn=dict(block_deg=[0.03], buffer_km=[3], seeds=[[0, 0], [1, 0]]))))
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg))
    for exp in ("blocks", "buffer"):
        sweep.main(["run", "--config", str(path), "--exp", exp, "--no-wandb"])
    assert len(list((tmp_path / "runs").glob("*.json"))) == 6 + 4
    assert sweep.one(sweep.specs(cfg, "blocks", ["logreg"])[0], cfg, wandb=False)[1] == "skip"
    out = tables.build(tmp_path / "runs", tmp_path / "results", commit="test", figures=False)
    summ = pd.read_csv(tmp_path / "results" / "summary.csv")
    assert list(summ.columns) == tables.SUMMARY_COLUMNS
    assert {"mangrove_iou", "balanced_accuracy"} <= set(summ.metric)
    bt = out["block_table"]
    assert set(bt.block_deg) == {0, 0.03} and bt.split_seeds.max() == 2
    assert out["buffer_table"].buffer_km.max() == 3


def test_variogram_recovers_a_known_range():
    rng = np.random.default_rng(0)
    n_chips, m, ell = 150, 30, 1000.0                      # Gaussian covariance, length scale 1 km
    centres = rng.uniform(0, 40_000, (n_chips, 2))
    xy = (centres[:, None] + rng.uniform(-640, 640, (n_chips, m, 2))).reshape(-1, 2)
    chip = np.repeat(np.arange(n_chips), m)
    k = rng.normal(size=(400, 2)) / ell                    # random Fourier features
    ph = rng.uniform(0, 2 * np.pi, 400)
    field = np.sqrt(2 / 400) * np.cos(xy @ k.T + ph).sum(1)
    noise = rng.normal(size=len(xy))
    cls = (field > 0).astype(np.int64)
    edges = L.lag_edges()
    st = L.pair_stats(xy, chip, dict(field=field, noise=noise, cls=cls), edges)
    g = L.variogram(st, "field")
    assert abs(g["sill"] - field.var()) / field.var() < 0.05
    r95 = L.read_range(g["lag_m"], g["gamma"], g["sill"], g["supported"], 0.95)
    assert 0.7 < r95 / (ell * np.sqrt(2 * np.log(20))) < 1.4          # 2.45 km expected
    n = L.variogram(st, "noise")
    assert np.isnan(L.read_range(n["lag_m"], n["gamma"], n["sill"], n["supported"], 0.95))
    c = L.variogram(st, "cls")
    assert 0 < L.read_range(c["lag_m"], c["gamma"], c["sill"], c["supported"], 0.5) < r95
    # brute-force check of one bin, and bootstrap weights of one reproduce the estimate
    d = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))
    b = 12
    sel = np.triu((d >= edges[b]) & (d < edges[b + 1]), 1)
    brute = (0.5 * (field[:, None] - field[None]) ** 2)[sel].mean()
    assert np.isclose(g["gamma"][b], brute) and np.isclose(g["pairs"][b], sel.sum())
    w = L.variogram(st, "field", np.ones(n_chips))
    assert np.allclose(w["gamma"], g["gamma"], equal_nan=True)
    assert np.isnan(L.value_at(g["lag_m"], g["gamma"], g["supported"], 1.0))
    assert 0 < L.value_at(g["lag_m"], g["gamma"], g["supported"], 1000.0) < g["sill"]
