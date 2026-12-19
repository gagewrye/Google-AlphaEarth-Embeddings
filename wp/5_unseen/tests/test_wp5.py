"""WP5 on synthetic chips: no Earth Engine, no GPU, no shared data."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(f"wp5_{name}", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


unseen = _load("unseen")
pick = _load("pick_regions")


def _chips(root, regions, n=10, px=16, seed=0, lon0=0.0):
    """Chips with a mangrove disc (1) on water (4) and a strip of barren (7); 2 ignored rows."""
    rng = np.random.default_rng(seed)
    dirs = np.random.default_rng(99).normal(size=(11, 64))   # same class directions everywhere
    for ri, r in enumerate(regions):
        d = root / r
        d.mkdir(parents=True)
        rows = []
        for i in range(n):
            yy, xx = np.mgrid[:px, :px]
            cx, cy = rng.integers(0, px, 2)
            y = np.where((xx - cx) ** 2 + (yy - cy) ** 2 < (px // 3) ** 2, 1, 4).astype(np.uint8)
            y[-3:] = 7
            y[:2] = 255
            cls = np.where(y == 255, 4, y) - 1
            x = dirs[cls].transpose(2, 0, 1) + rng.normal(size=(64, px, px)) * 0.3
            x = (x / np.linalg.norm(x, axis=0, keepdims=True)).astype(np.float16)
            np.savez_compressed(d / f"chip_{i:04d}.npz", x=x, y=y)
            rows.append(dict(chip=f"chip_{i:04d}", kind="mangrove", x0=0, y1=0,
                             lon=lon0 + ri * 10 + i * 0.2, lat=i * 0.2, region=r, crs="EPSG:32601"))
        pd.DataFrame(rows).to_csv(d / "index.csv", index=False)


def test_confusion_and_scores():
    y = np.array([1, 1, 1, 4, 4, 7, 7, 7])
    p = np.array([1, 1, 4, 1, 4, 7, 7, 1])
    cm = unseen.confusion(y, p)
    assert cm.sum() == 8 and cm[0, 0] == 2 and cm[0, 3] == 1 and cm[3, 0] == 1 and cm[6, 0] == 1
    s = unseen.scores(cm)
    assert s["mangrove_iou"] == pytest.approx(2 / 5)          # tp 2, fp 2, fn 1
    assert s["mangrove_precision"] == pytest.approx(0.5)
    assert s["mangrove_recall"] == pytest.approx(2 / 3)
    assert s["balanced_accuracy"] == pytest.approx((2 / 3 + 3 / 5) / 2)
    assert s["mangrove_px"] == 3 and s["valid_px"] == 8
    assert np.isnan(unseen.scores(unseen.confusion([4, 4], [4, 1]))["balanced_accuracy"])


def test_error_rows():
    from mangrove_embed import CLASS_NAMES
    cm = unseen.confusion(np.array([1, 1, 1, 4, 4, 7, 7, 7]), np.array([1, 1, 4, 1, 4, 7, 7, 1]))
    e = {r["cls"]: r for r in unseen.error_rows(cm, CLASS_NAMES)}
    assert "mangrove" not in e and len(e) == 10
    assert e["water"]["fp_rate"] == pytest.approx(0.5) and e["water"]["fp_share"] == pytest.approx(0.5)
    assert e["barren"]["fp_rate"] == pytest.approx(1 / 3)
    assert e["water"]["fn_share"] == pytest.approx(1.0) and e["barren"]["fn_px"] == 0
    assert np.isnan(e["cropland"]["fp_rate"]) and e["cropland"]["label_px"] == 0


def test_pooled_split_matches_train_seg(tmp_path):
    from mangrove_embed.seg.train import TrainConfig, add_blocks, load_index, split_blocks
    _chips(tmp_path / "chips", ("a", "b", "c"))
    df = load_index(tmp_path / "chips")
    train, val, test = unseen.pooled_split(df, seed=1)
    assert (train.astype(int) + val + test == 1).all() and train.any() and val.any() and test.any()
    tc = TrainConfig(seed=1)                                  # as train-seg's run() does it
    d = add_blocks(df, tc.block_deg)
    t = split_blocks(d, 0.2, tc.seed + 1)
    v = split_blocks(d[~t], tc.val_frac, tc.seed)
    assert (t == test).all() and (d[~t].index[v] == df.index[val]).all()


def test_nearest_training():
    training = {"here": [0, 0, 1, 1], "there": [100, 0, 101, 1]}
    name, km = pick.nearest_training([2, 0, 3, 1], training)
    assert name == "here" and km == pytest.approx(2 * 111.19, rel=0.01)
    assert pick.haversine_km((0, 0), (0, 90)) == pytest.approx(6371 * np.pi / 2)
    assert len(pick.CANDIDATES) >= 3


def test_run_and_summarize(tmp_path):
    pytest.importorskip("torch")
    _chips(tmp_path / "train", ("a", "b", "c", "mexico_pacific"))
    _chips(tmp_path / "test", ("far", "arid"), seed=5, lon0=200)
    res = tmp_path / "results"
    kw = dict(epochs=2, device="cpu", workers=0, batch_size=4)
    n = unseen.run_queue(tmp_path / "train", tmp_path / "test", res, ["logreg", "fcn_rf1"], [0, 1],
                         n_train=500, n_test=2000, **kw)
    assert n == 4
    assert unseen.run_queue(tmp_path / "train", tmp_path / "test", res, ["logreg", "fcn_rf1"],
                            [0, 1], n_train=500, n_test=2000, **kw) == 0          # resumes
    unseen.run_queue(tmp_path / "train", tmp_path / "test", res, ["logreg"], [0],
                     train_set="no_mexpac", n_train=500, n_test=2000)
    r = json.loads((res / "runs" / "all11" / "pooled_pixel_logreg_s0" / "unseen.json").read_text())
    assert r["train_regions"] == ["a", "b", "c", "mexico_pacific"]
    assert r["test"]["far"]["kind"] == "unseen" and r["test"]["far"]["mangrove_iou"] > 0.8
    assert {s["kind"] for k, s in r["test"].items() if k in "abc"} == {"pooled"}
    r2 = json.loads((res / "runs" / "no_mexpac" / "pooled_pixel_logreg_s0" / "unseen.json").read_text())
    assert "mexico_pacific" not in r2["train_regions"]
    # the seg run scores every valid pixel of every unseen chip
    f = json.loads((res / "runs" / "all11" / "pooled_fcn_rf1_s0" / "unseen.json").read_text())
    assert np.sum(f["test"]["far"]["cm"]) == 10 * 16 * 14 and f["device"] == "cpu"

    summary, errors = unseen.summarize(res, unseen_order=("far", "arid"))
    assert list(summary.columns) == unseen.SUMMARY_COLS
    assert list(pd.read_csv(res / "summary.csv").columns) == unseen.SUMMARY_COLS
    assert set(summary.split) == {"unseen_all11", "pooled_all11", "unseen_no_mexpac",
                                  "pooled_no_mexpac"}
    assert {"mangrove_iou", "balanced_accuracy"} <= set(summary.metric)
    assert summary[(summary.split == "unseen_all11") & (summary.metric == "mangrove_iou")
                   ].groupby("model").seed.nunique().to_dict() == {"logreg": 2, "fcn_rf1": 2}
    assert summary.value.between(0, 1).all()
    e = errors[(errors.split == "unseen_all11") & (errors.region == "far")]
    assert set(e.model) == {"logreg", "fcn_rf1"} and (e.seeds == 2).all()
    md = (res / "tables.md").read_text(encoding="utf-8")
    assert "unseen_all11: mangrove_iou" in md and "far" in md and "±" in md
    timing = pd.read_csv(res / "timing.csv")
    assert len(timing) == 5 and unseen.gpu_hours(res) == 0.0


def test_refuses_overlapping_test_region(tmp_path):
    _chips(tmp_path / "train", ("a", "b"))
    _chips(tmp_path / "test", ("b",))
    with pytest.raises(SystemExit):
        unseen.run_queue(tmp_path / "train", tmp_path / "test", tmp_path / "r", ["logreg"], [0])


def test_within_region(tmp_path):
    wr = _load("within_region")
    _chips(tmp_path / "test", ("far",), n=12)
    out = wr.run(tmp_path / "test", tmp_path / "w.csv", k=3, seeds=(0,), n_train=500, n_test=1500)
    assert len(out) == 1 and out.mangrove_iou.iloc[0] > 0.8 and (tmp_path / "w.csv").exists()
    from mangrove_embed.seg.train import load_index
    f = wr.block_folds(load_index(tmp_path / "test"), 3, 0)
    assert set(f) == {0, 1, 2}


def test_fewshot(tmp_path):
    pytest.importorskip("torch")
    fs = _load("fewshot")
    w = fs.weights(100, 10, "pool_region", 50)
    assert len(w) == 110 and w[:100].sum() == 100 and w[100:].sum() == pytest.approx(50)
    assert fs.weights(100, 10, "pool_w1", 50).sum() == 110
    o = fs.local_order(50, 30, np.random.default_rng(0))
    assert len(o) == 30 and len(set(o)) == 30

    _chips(tmp_path / "train", ("a", "b", "c"))
    _chips(tmp_path / "test", ("far",), n=12, seed=5, lon0=200)
    from mangrove_embed.seg.train import load_index
    g = load_index(tmp_path / "test")
    lab, blocks = fs.label_blocks(g, 2, np.random.default_rng(0))
    assert len(blocks) == 2 and 0 < lab.sum() < len(g)

    kw = dict(epochs=2, min_steps=20, device="cpu")
    n = fs.run(tmp_path / "train", tmp_path / "test", tmp_path / "res" / "fewshot", seeds=(0,),
               draws=2, ks=(10, 40), n_label_blocks=2, n_test=1500, pool_per_region=300, **kw)
    assert n == 1
    assert fs.run(tmp_path / "train", tmp_path / "test", tmp_path / "res" / "fewshot", seeds=(0,),
                  draws=2, ks=(10, 40), n_label_blocks=2, n_test=1500, pool_per_region=300, **kw) == 0
    df = fs.load(tmp_path / "res" / "fewshot")
    assert set(df["mode"]) <= set(fs.MODES) and {"zero_shot", "pool_w1", "pool_region"} <= set(df["mode"])
    assert set(df.model) == set(fs.MODELS) and set(df.draw) == {0, 1}
    lr = df[(df.model == "logreg") & (df["mode"] != "local_only")]
    assert (lr.mangrove_iou > 0.8).all()
    # test pixels never come from the label blocks
    lab0, _ = fs.label_blocks(g, 2, np.random.default_rng(0))
    assert df.test_px[df.draw == 0].max() <= (12 - lab0.sum()) * 16 * 14

    fs.within(tmp_path / "test", tmp_path / "res" / "fewshot" / "within.csv", seeds=(0,), k=3,
              n_train=400, n_test=900, **kw)
    fs.summarize(tmp_path / "res")
    s = pd.read_csv(tmp_path / "res" / "fewshot_summary.csv")
    assert list(s.columns) == unseen.SUMMARY_COLS and "fewshot_within_region" in set(s.split)
    assert set(s.n_labels[s.split == "fewshot_pool_w1"]) == {10, 40}
    md = (tmp_path / "res" / "fewshot_tables.md").read_text(encoding="utf-8")
    assert "far, logreg" in md and "zero-shot" in md and "within-region" in md
