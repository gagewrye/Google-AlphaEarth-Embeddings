"""WP4 runner and tables on synthetic chips (no Earth Engine, CPU only)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import aggregate  # noqa: E402
import region_stats  # noqa: E402
import run_loro  # noqa: E402

REGIONS = ("everglades", "jamaica", "mekong", "sundarbans", "papua")


def _chips(root, regions=REGIONS, n=6, px=16, seed=0):
    rng = np.random.default_rng(seed)
    dirs = rng.normal(size=(11, 64))
    for ri, r in enumerate(regions):
        d = root / r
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
            rows.append(dict(chip=f"chip_{i:04d}", kind="mangrove", x0=0, y1=0,
                             lon=ri * 10 + i * 0.2, lat=i * 0.2, region=r, crs="EPSG:32601"))
        pd.DataFrame(rows).to_csv(d / "index.csv", index=False)


def test_balanced_accuracy_matches_direct():
    rng = np.random.default_rng(0)
    t = rng.random(5000) < 0.3
    pred = np.where(rng.random(5000) < 0.8, t, ~t)
    tp, fp, fn, tn = (t & pred).sum(), (~t & pred).sum(), (t & ~pred).sum(), (~t & ~pred).sum()
    m = dict(mangrove_px=int(t.sum()), valid_px=len(t), mangrove_recall=tp / (tp + fn),
             mangrove_precision=tp / (tp + fp), mangrove_iou=tp / (tp + fp + fn))
    assert aggregate.balanced_accuracy(m) == pytest.approx((tp / (tp + fn) + tn / (tn + fp)) / 2)
    assert np.isnan(aggregate.balanced_accuracy(dict(m, mangrove_recall=0.0, mangrove_precision=0.0)))
    assert np.isnan(aggregate.balanced_accuracy(dict(m, mangrove_px=0)))


def test_folder_names_round_trip():
    pytest.importorskip("torch")
    for model in run_loro.MODELS:
        for seed in (0, 2):
            assert aggregate.parse_folder(run_loro.folder_of(model, seed)) == (model, seed)


def test_queue_resumes_and_tables(tmp_path):
    pytest.importorskip("torch")
    chips, res = tmp_path / "chips", tmp_path / "results"
    _chips(chips)
    kw = dict(n_train=300, n_test=300, epochs=1, batch_size=4, workers=0, device="cpu",
              block_deg=0.3)
    models = ["logreg", "mlp_h128-64_bn_do0.1", "fcn_rf1"]
    assert run_loro.run_queue(chips, res, models, [0, 1], "all11", **kw) == 2 * 3 * len(REGIONS)
    assert run_loro.run_queue(chips, res, models, [0, 1], "all11", **kw) == 0      # all done
    assert run_loro.run_queue(chips, res, ["logreg"], [0], "orig4", **kw) == 4
    assert not list(res.rglob("*.pt"))
    timing = pd.read_csv(res / "timing.csv")
    assert list(timing.columns) == run_loro.TIMING_COLS and len(timing) == 34
    assert run_loro.gpu_hours(res) == 0

    folds = aggregate.load_folds(res / "runs" / "orig4")
    # orig4 trains on the 3 other original regions only: 3 regions x n_train pixels at most
    assert set(folds.region) == set(aggregate.ORIG4) and (folds.train_px <= 3 * 300).all()

    s = aggregate.run(res)
    assert list(s.columns) == aggregate.COLUMNS
    assert len(s) == 34 * len(aggregate.METRICS)
    assert set(s.split) == {"loro", "loro_orig4"} and set(s.package) == {"wp4"}
    assert s[s.metric == "mangrove_iou"].value.between(0, 1).all()
    assert s.date.notna().all()
    pr = pd.read_csv(res / "per_region.csv")
    assert len(pr) == 3 * len(REGIONS) and (pr.seeds == 2).all() and pr.iou_std.notna().all()
    ov = pd.read_csv(res / "overall.csv")
    assert list(ov.model) == models and (ov.regions == len(REGIONS)).all()
    one = aggregate.load_folds(res / "runs" / "all11")
    want = one[one.model == "logreg"].groupby("seed").mangrove_iou.mean()
    assert ov.iou_mean[0] == pytest.approx(want.mean()) and ov.iou_std_seeds[0] == pytest.approx(want.std())
    rk = pd.read_csv(res / "ranking.csv")
    assert len(rk) == len(REGIONS) and rk.best.isin(models).all()
    assert (res / "tables.md").exists()

    # the README check compares against folders laid out like results/model_comparison
    ref = tmp_path / "ref" / "model_comparison"
    ref.parent.mkdir()
    (res / "runs" / "orig4").rename(ref)
    (res / "runs" / "orig4").mkdir()
    rc = aggregate.readme_check({"all11": one}, ref)
    assert set(rc.region) == set(aggregate.ORIG4) | {"mean4"} and set(rc.model) == {"logreg"}
    assert (rc.ours - rc.readme - rc["diff"]).abs().max() < 1e-12


def test_region_stats(tmp_path):
    pytest.importorskip("torch")
    _chips(tmp_path / "chips", regions=("a", "b"))
    st = region_stats.region_stats(tmp_path / "chips")
    assert len(st) == 2 and (st.chips == 6).all()
    assert np.allclose(st.mangrove + st.water, 1) and np.allclose(st.masked_frac, 2 / 16)
    assert st.mix_distance_to_rest.between(0, 1).all()


def test_chip_cache_matches_npz(tmp_path):
    torch = pytest.importorskip("torch")
    from mangrove_embed.seg import train as seg
    _chips(tmp_path / "chips", regions=("a", "b"))
    paths = list(seg.load_index(tmp_path / "chips").path)
    want = [seg.ChipDataset(paths)[i] for i in range(len(paths))]
    orig = seg.ChipDataset.__getitem__
    try:
        run_loro.use_chip_cache(tmp_path / "chips", tmp_path / "cache")
        run_loro.use_chip_cache(tmp_path / "chips", tmp_path / "cache")   # reuses the files
        ds = seg.ChipDataset(paths[::-1])
        for i, (x, y) in enumerate(want[::-1]):
            gx, gy = ds[i]
            assert torch.equal(gx, x) and torch.equal(gy, y) and gx.dtype == x.dtype
    finally:
        seg.ChipDataset.__getitem__ = orig


def test_backfill_finds_missing_folds(tmp_path):
    import json
    import wandb_backfill
    d = tmp_path / "runs" / "all11" / "pixel_logreg"
    d.mkdir(parents=True)
    for r in ("a", "b"):
        (d / f"holdout_{r}.json").write_text(json.dumps(
            dict(test={r: dict(mangrove_iou=0.5, per_class_iou={"mangrove": 0.5})})))
    folds = wandb_backfill.fold_names(tmp_path)
    assert set(folds) == {"all11/pixel_logreg/holdout_a", "all11/pixel_logreg/holdout_b"}
    todo = wandb_backfill.missing(folds, ["all11/pixel_logreg/holdout_a", "other"])
    assert list(todo) == ["all11/pixel_logreg/holdout_b"]
    _, summ = wandb_backfill.summary_of(todo["all11/pixel_logreg/holdout_b"])
    assert summ == {"test/b/mangrove_iou": 0.5, "test/mangrove_iou": 0.5}
