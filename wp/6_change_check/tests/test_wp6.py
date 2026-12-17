"""Synthetic-data tests for the WP6 scripts (no Earth Engine, no downloads)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import wp6lib as L  # noqa: E402


def test_strata_cover_every_case():
    #             loss gain inter other flip flagged moved  st.m  st.other
    c0 = np.array([0,   6,   2,    6,   2,    6,     10,    0,    10, 10, 10])
    c1 = np.array([2,   0,   6,    10,  2,    6,     10,    0,    10, 10, 10])
    r0 = np.array([0,   6,   3,    6,   2,    6,     10,    0,    10, 10, 10])
    r1 = np.array([3,   0,   6,    10,  3,    6,     10,    0,    10, 10, 10])
    fn = np.array([0,   6,   2,    6,   2,    10,    10,    0,    10, 10, 10])
    cos = np.array([.5, .5,  .5,   .5,  .9,   .9,    .1,    .99,  .98, .97, .96])
    s = L.assign_strata(c0, c1, r0, r1, fn, cos, moved_q=0.2)
    got = [L.STRATA[i] for i in s]
    assert got[:8] == ["mangrove_loss", "mangrove_gain", "intertidal_change", "other_change", "tide_flip",
                       "stable_flagged", "stable_moved", "stable_mangrove"]
    assert set(got[8:]) == {"stable_other"}
    # detected change is exactly the first four strata
    assert ((c0 != c1) == np.isin(s, range(4))).all()


def test_allocate_hands_shortfall_on():
    n = L.allocate(dict(mangrove_loss=2, mangrove_gain=0, intertidal_change=100, other_change=100, tide_flip=100,
                        stable_flagged=100, stable_moved=100, stable_mangrove=100, stable_other=100))
    assert n["mangrove_loss"] == 2 and n["mangrove_gain"] == 0
    assert sum(n.values()) == sum(L.ALLOC.values())
    assert sum(L.allocate(dict(mangrove_loss=3)).values()) == 3


def _population(seed=0):
    """A population with known precision and recall, and a stratified sample of it."""
    rng = np.random.default_rng(seed)
    rows = []
    # stratum: (size, share predicted, P(true | predicted), P(true | not predicted))
    for name, (N, n, p_true) in dict(change=(2_000, 150, 0.6), stable=(98_000, 150, 0.01)).items():
        truth = rng.random(N) < p_true
        pick = rng.choice(N, n, replace=False)
        rows.append(pd.DataFrame(dict(region="r", stratum=name, pred=name == "change", truth=truth[pick], weight=N / n)))
    exp = dict(precision=0.6, recall=2_000 * 0.6 / (2_000 * 0.6 + 98_000 * 0.01))
    return pd.concat(rows, ignore_index=True), exp


def test_weighted_pr_recovers_population_values():
    est = []
    for seed in range(30):
        df, exp = _population(seed)
        r = L.weighted_pr(df, "pred", "truth", n_boot=50)
        est.append((r["precision"], r["recall"]))
    p, rec = np.mean(est, 0)
    assert abs(p - exp["precision"]) < 0.03
    assert abs(rec - exp["recall"]) < 0.08          # recall rests on rare hits in the big stable stratum
    df, exp = _population(1)
    r = L.weighted_pr(df, "pred", "truth", n_boot=400)
    assert r["precision_lo"] < r["precision"] < r["precision_hi"]
    assert r["recall_lo"] <= r["recall"] <= r["recall_hi"]
    # the unweighted recall would be badly wrong: weights matter
    assert (df.pred & df.truth).sum() / df.truth.sum() > exp["recall"] + 0.2


def test_wilson_and_kappa():
    lo, hi = L.wilson(50, 100)
    assert 0.39 < lo < 0.41 and 0.59 < hi < 0.61
    assert L.cohen_kappa(list("aabb"), list("aabb")) == 1
    assert abs(L.cohen_kappa(list("aabb"), list("abab"))) < 1e-9


def test_weighted_ap_and_bootstrap():
    rng = np.random.default_rng(0)
    t = rng.random(400) < 0.2
    df = pd.DataFrame(dict(region="r", stratum=np.where(np.arange(400) < 200, "a", "b"), truth=t,
                           good=t + rng.normal(0, 0.3, 400), bad=rng.random(400), weight=1.0))
    r = L.boot_ap_diff(df, "good", "bad", "truth", n_boot=200)
    assert r["a"] > 0.8 > r["b"] and r["diff_ci"][0] > 0
    assert np.isnan(L.weighted_ap([0.1, 0.2], [True, True], [1, 1]))


def test_tide_stats_weights():
    s = L.tide_stats([-1, 0, 1, 2])
    assert s["mean"] == 0.5 and s["n"] == 4 and s["p10"] < s["p90"]
    w = L.tide_stats([-1, 0, 1, 2], [1, 0, 0, 0])
    assert w["mean"] == -1 and w["n"] == 1
    assert L.tide_stats([], None)["n"] == 0


def test_tide_year_features():
    import tide_covariate as T
    t = lambda d: int(pd.Timestamp(d, tz="UTC").timestamp() * 1000)
    acq = pd.DataFrame(dict(
        block=["b"] * 6, sensor=["s2", "s2", "landsat", "s1", "s2", "s1"],
        t=[t("2020-02-01"), t("2020-06-01"), t("2020-07-01"), t("2020-03-01"), t("2021-02-01"), t("2021-03-01")],
        cloud=[0, 100, 50, np.nan, 0, np.nan], height=[1.0, -1.0, 0.0, 0.5, 2.0, -0.5]))
    f = T.year_features(acq, pd.Series({"b": 0.5})).set_index("year")
    assert f.loc[2020, "all_opt_mean"] == pytest.approx(0.0)             # (1 - 1 + 0) / 3 / 0.5
    assert f.loc[2020, "clear_opt_mean"] == pytest.approx((2.0 * 1 + 0 * 0.5) / 1.5)   # the cloudy look drops out
    assert f.loc[2020, "all_sar_mean"] == pytest.approx(1.0) and f.loc[2021, "all_opt_n"] == 1


def test_window_and_date_pick():
    import render_chips as R
    x0, y1 = R.window_origin(500005.0, 2000005.0)
    assert (500005.0 - x0) / 10 == R.C + 0.5 and (y1 - 2000005.0) / 10 == R.C + 0.5
    sc = pd.DataFrame(dict(date=["d1", "d2", "d3", "d3", "d4"], clear=[0.95, 0.9, 0.99, 0.5, 0.3],
                           water=[0.19, 0.45, 0.099, 0.4, 0.3], cs=[0.9, 0.9, 0.9, 0.9, 0.9], sid=list("abcde")))
    lo, hi = R.pick_dates(sc)
    assert (lo.sid, hi.sid) == ("c", "b")                    # cloudy d4 and the duplicate of d3 are ignored
    hazy = sc.assign(cs=[0.9, 0.9, 0.5, 0.9, 0.9])           # the hazy look cannot be picked
    assert R.pick_dates(hazy)[0].sid == "a"
    assert R.pick_dates(sc.iloc[:0]) == (None, None)
    img = np.random.default_rng(0).random((5, R.WIDE, R.WIDE)).astype(np.float32) * 0.3
    img[:, 0, 0] = np.nan
    v = R.views(img)
    assert all(v[k].shape == (R.WIDE, R.WIDE, 3) and v[k].dtype == np.uint8 for k in ("tc", "fc", "ndvi", "mndwi"))
    im = R.compose("px0001", 1.0, 2.0, (2024, 2025), {y: dict(median=img, low=img, high=None) for y in (2024, 2025)},
                   {2024: "a", 2025: "b"})
    assert im.size[0] > 6 * R.PANEL and im.size[1] > 4 * R.PANEL


def _synthetic_temporal(root, n_chips=12, px=16, seed=0):
    """Tiny temporal chips: 3 classes with distinct embedding directions; a band of pixels turns
    from mangrove to tidal flat in the last year."""
    rng = np.random.default_rng(seed)
    dirs = rng.normal(size=(11, 64))
    years = np.arange(2017, 2026)
    for region, (lon0, lat0) in dict(alpha=(10.0, 5.0), beta=(40.0, -8.0)).items():
        d = root / region
        d.mkdir(parents=True)
        rows = []
        for i in range(n_chips):
            cls = rng.choice([1, 3, 11], size=(px, px), p=[0.4, 0.3, 0.3])
            y = np.repeat(cls[None], len(years), 0)
            y[-1, :3][y[-1, :3] == 1] = 3
            x = dirs[y - 1].transpose(0, 3, 1, 2) + rng.normal(0, 0.5, (len(years), 64, px, px))
            x /= np.linalg.norm(x, axis=1, keepdims=True)
            lab = np.where(years[:, None, None] <= 2020, y, 255).astype(np.uint8)
            np.savez(d / f"chip_{i:04d}.npz", x=x.astype(np.float16), y=lab, years=years.astype(np.int16))
            rows.append(dict(chip=f"chip_{i:04d}", kind="mangrove", x0=1000.0 * i, y1=5000.0, lon=lon0 + 0.11 * i,
                             lat=lat0, region=region, crs="EPSG:32632"))
        pd.DataFrame(rows).to_csv(d / "index.csv", index=False)


def test_tide_forecast_runs_on_synthetic_chips(tmp_path):
    torch = pytest.importorskip("torch")
    import argparse

    import tide_forecast as TF
    from mangrove_embed.seg.train import add_blocks, load_index
    _synthetic_temporal(tmp_path / "temporal")
    df = add_blocks(load_index(tmp_path / "temporal"), 0.1)
    rng = np.random.default_rng(0)
    feats = pd.DataFrame([dict(block=b, year=y, sigma=0.5, **{c: rng.normal() for c in
                                                             TF.feature_cols("all") + TF.feature_cols("clear")})
                          for b in df.block.unique() for y in range(2017, 2026)])
    t, s = TF.tide_tensor(feats, sorted(df.block.unique()), list(range(2017, 2026)), "clear")
    assert t.shape == (df.block.nunique(), 9, 6) and s.shape == (df.block.nunique(), 1)
    t2, _ = TF.tide_tensor(feats, sorted(df.block.unique()), list(range(2017, 2026)), "clear", shuffle_seed=1)
    assert not np.allclose(t, t2) and np.allclose(np.sort(t, 1), np.sort(t2, 1))    # same values, other years
    a = argparse.Namespace(temporal=str(tmp_path / "temporal"), variants=["none", "tide_clear", "persist_tide"],
                           tide_vs_change=True, seeds=[0], test_years=[2025])
    key = pd.DataFrame(dict(id=["px0001", "px0002"], region=["alpha", "beta"], chip=["chip_0000", "chip_0003"],
                            row=[1, 2], col=[3, 4]))
    orig = TF.ChangeConfig

    def small(**kw):                       # 2 epochs, CPU: this is a plumbing test
        return orig(**dict(kw, epochs=2, device="cpu", px_per_chip=200, batch_size=512))

    TF.ChangeConfig = small
    try:
        res, ks, tvc = TF.run_one(a, 0, 2025, feats, False, key)
    finally:
        TF.ChangeConfig = orig
    top = res[res.region == "all"].set_index("variant")
    assert set(top.index) == {"persistence", "none", "tide_clear", "persist_tide"}
    assert top.change_ap.between(0, 1).all() and top.changed_frac.iloc[0] > 0
    assert set(ks) == {"persistence", "none", "tide_clear", "persist_tide"} and len(ks["none"]) == 2
    assert {"ch", "flip", "block", "year"} <= set(tvc.columns) and tvc.year.min() == 2018


def test_draw_sample_on_synthetic_chips(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    import draw_sample as D
    from mangrove_embed.change import Forecaster
    from mangrove_embed.deploy import Bundle, save_bundle
    _synthetic_temporal(tmp_path / "temporal", px=128, n_chips=6)
    torch.manual_seed(0)
    b = tmp_path / "bundle.pt"
    save_bundle(b, nn.Linear(64, 11), Forecaster(2, (16,), 0.0), 2, (16,), 0.0, True, torch.randn(8, 2, 64),
                dict(config=dict(seed=0)))
    monkeypatch.setattr(sys, "argv", ["draw_sample.py", "--bundle", str(b), "--temporal", str(tmp_path / "temporal"),
                                      "--out", str(tmp_path / "sample")])
    D.main()
    key, sheet = pd.read_csv(tmp_path / "sample/key.csv"), pd.read_csv(tmp_path / "sample/sheet.csv")
    strata = pd.read_csv(tmp_path / "sample/strata.csv")
    assert list(sheet.columns) == ["id", "lon", "lat", "crs", "x", "y", "year_before", "year_after"]   # nothing else leaks
    assert len(key) == len(sheet) == strata.sample_px.sum() and key.id.is_unique
    assert (key.detected_change == key.stratum.isin(L.DETECTED)).all()
    # weights add back up to the population
    assert key.weight.sum() == pytest.approx(strata[strata.sample_px > 0].population_px.sum())
    pb = Bundle.load(b, "cpu")
    r = key.iloc[0]
    p = D.chip_predictions(pb, str(tmp_path / "temporal" / r.region / f"{r.chip}.npz"), 2024, 2025)
    assert r.row * 128 + r.col in p["flat"]


def test_label_batches_plan_and_validation(tmp_path):
    import label_batches as B
    ids = [f"px{i:04d}" for i in range(1, 101)]
    p = B.plan(ids, 44, 0.2, 6)
    r1, r2 = p[p["round"] == 1], p[p["round"] == 2]
    assert sorted(r1.id) == ids and len(r2) == 20 and r2.id.is_unique
    assert not set(r1.batch) & set(r2.batch)                 # a repeat is never in its first labeller's batch
    assert p.groupby("batch").size().max() <= 44
    good = pd.DataFrame(dict(id=ids[:2], changed=["yes", "No "], from_class=["woody", "water"], to_class=["bare", "water"],
                             cause=["clearing_conversion", "none"], tide_stage_artifact=["no", "no"],
                             canopy_damage=["severe", "na"], confidence=["high", "medium"], note=["cut", ""]))
    good.to_csv(tmp_path / "labels.csv", index=False)
    d = B.read_labels(tmp_path / "labels.csv", ids[:2])
    assert list(d.changed) == ["yes", "no"]
    with pytest.raises(ValueError):
        B.read_labels(tmp_path / "labels.csv", ids[:3])       # an id is missing
    good.assign(cause="aliens").to_csv(tmp_path / "labels.csv", index=False)
    with pytest.raises(ValueError):
        B.read_labels(tmp_path / "labels.csv", ids[:2])


def test_analyze_labels_end_to_end(tmp_path, monkeypatch):
    import analyze_labels as A
    rng = np.random.default_rng(0)
    rows = []
    for region in ("alpha", "beta"):
        for s in L.STRATA:
            for _ in range(6):
                det = s in L.DETECTED
                before = "mangrove" if s in ("mangrove_loss", "stable_mangrove") else "barren"
                after = "mangrove" if s in ("mangrove_gain", "stable_mangrove") else ("tidal_flat_water" if det else before)
                rows.append(dict(region=region, stratum=s, weight=10.0 if det else 1000.0, class_before=before,
                                 class_after=after, detected_change=det, forecast_change=bool(rng.random() < 0.3),
                                 forecast_p_change=rng.random(), persist_p_change=rng.random(),
                                 detect_p_change=rng.random(), cosine=rng.random()))
    key = pd.DataFrame(rows)
    key.insert(0, "id", [f"px{i:04d}" for i in range(len(key))])
    real = np.where(key.detected_change, rng.random(len(key)) < 0.5, rng.random(len(key)) < 0.05)
    lab = pd.DataFrame(dict(id=key.id, changed=np.where(real, "yes", "no"), from_class="woody",
                            to_class=np.where(real, "bare", "woody"), cause=np.where(real, "clearing_conversion", "none"),
                            tide_stage_artifact=np.where(~real & key.detected_change, "yes", "no"), canopy_damage="none",
                            confidence="high", note=""))
    lab.loc[0, "changed"] = "unclear"
    (tmp_path / "labels").mkdir()
    key.to_csv(tmp_path / "key.csv", index=False)
    lab.to_csv(tmp_path / "labels/labels_round1.csv", index=False)
    lab.iloc[:20].assign(changed=lambda d: d.changed.replace("unclear", "no")).to_csv(tmp_path / "labels/labels_round2.csv", index=False)
    monkeypatch.setattr(sys, "argv", ["analyze_labels.py", "--key", str(tmp_path / "key.csv"), "--labels",
                                      str(tmp_path / "labels"), "--key-scores", str(tmp_path / "none.csv"), "--boot", "50"])
    A.main()
    pr = pd.read_csv(tmp_path / "labels/pr.csv")
    main_row = pr[(pr["labels"] == "main (unclear left out)") & pr.prediction.str.startswith("detected")].iloc[0]
    u = key.assign(real=real)[lab.changed != "unclear"]
    assert main_row.precision == pytest.approx(u[u.detected_change].real.mean(), abs=1e-4)   # equal weights inside detected
    exp_recall = (u.weight * (u.real & u.detected_change)).sum() / (u.weight * u.real).sum()
    assert main_row.recall == pytest.approx(exp_recall, abs=1e-4) and main_row.n == len(key) - 1
    ag = pd.read_csv(tmp_path / "labels/agreement.csv")
    assert ag.loc[ag.item == "changed (yes / no, both usable)", "agreement"].iloc[0] == 1
    s = pd.read_csv(tmp_path / "labels/summary_rows.csv")
    assert list(s.columns) == L.SUMMARY_COLS and {"change_precision", "change_recall", "change_ap"} <= set(s.metric)
    assert len(pd.read_csv(tmp_path / "labels/by_stratum.csv")) == len(L.STRATA)


def test_confirmed_loss_lead_helpers(tmp_path):
    pytest.importorskip("torch")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lead_confirmed"))
    import analyze_confirmed as AC
    import draw_confirmed_sample as DC
    nd0 = np.full((16, 16), 0.8, np.float32)
    nd1 = nd0.copy()
    nd1[4:10, 4:10] = 0.2          # a cleared block
    nd1[14, 14] = 0.2              # one noisy pixel: not coherent
    nd0[0, 0] = np.nan
    m = DC.positive_mask(nd0, nd1)
    assert m[6, 6] and not m[14, 14] and not m[0, 0] and not m[12, 2]
    d = AC.add_truth(pd.DataFrame(dict(changed=["yes", "yes", "no", "yes"], from_class=["woody", "herbaceous", "woody", "water"],
                                       to_class=["bare", "water", "woody", "woody"])))
    assert d.real.tolist() == [True, True, False, True] and d.veg_loss.tolist() == [True, True, False, False]
    assert d.woody_loss.tolist() == [True, False, False, False]
    g = pd.DataFrame(dict(region=["a"] * 4 + ["b"] * 4, weight=[1.0] * 4 + [9.0] * 4, hit=[True] * 4 + [False] * 4))
    assert AC.share(g, "hit")["share"] == 0.5
    w = AC.share(g, "hit", weighted=True, n_boot=50)
    assert w["share"] == pytest.approx(0.1) and w["lo"] <= w["share"] <= w["hi"]
    np.savez(tmp_path / "cl0001_2017.npz", median=np.stack([np.full((108, 108), v, np.float32) for v in (0.05, 0.05, 0.1, 0.3, 0.2)]))
    assert AC.pixel_ndvi(tmp_path, "cl0001", 2017) == pytest.approx(0.5)
    assert np.isnan(AC.pixel_ndvi(tmp_path, "nope", 2017))
