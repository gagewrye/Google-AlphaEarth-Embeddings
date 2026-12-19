"""Synthetic-data tests for the storm package (no Earth Engine), plus one check on the cached
inputs. Adapted from wp/8_risk_factors/tests/test_risk.py at edfce2a, storm tests only."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from storms import analysis as A  # noqa: E402
from storms import core as C  # noqa: E402

MONTHS = C.month_list("2017-01", "2026-11")


def synth(n=400, drop=0.0, event="2024-07", recover=None, trend=0.0, seed=0, hit=None):
    """Seasonal NDVI with noise; `hit` pixels drop by `drop` at the event and come back linearly
    over `recover` months (None = never)."""
    rng = np.random.default_rng(seed)
    t = np.arange(len(MONTHS))
    base = rng.uniform(0.3, 0.8, n)[:, None]
    x = base + 0.05 * np.sin(2 * np.pi * C.moy(MONTHS) / 12)[None] + trend * t[None] / 120
    x = x + rng.normal(0, 0.01, x.shape)
    hit = np.ones(n, bool) if hit is None else hit
    k = MONTHS.index(event)
    after = t - k
    shape = np.where(after >= 0, 1.0, 0.0)
    if recover:
        shape = shape * np.clip(1 - after / recover, 0, 1)
    x = x - drop * shape[None] * hit[:, None]
    x[rng.random(x.shape) < 0.1] = np.nan
    return x.astype(np.float32)


def test_month_list_and_climatology():
    assert MONTHS[0] == "2017-01" and MONTHS[-1] == "2026-11" and len(MONTHS) == 119
    x = np.tile(np.arange(12, dtype=np.float32), 10)[None, :119]
    assert np.allclose(C.climatology(x, MONTHS)[0], np.arange(12))
    assert np.allclose(C.anomaly(x, MONTHS), 0)


def test_event_effect_recovers_a_known_drop():
    x = synth(drop=0.25)
    eff = C.event_effect(x, MONTHS, "2024-07")
    assert abs(np.nanmedian(eff["post"]) + 0.25) < 0.02
    assert abs(np.nanmedian(eff["later"]) + 0.25) < 0.02
    assert (eff["post"][np.isfinite(eff["post"])] < -0.1).mean() > 0.99


def test_no_event_no_effect_and_placebos():
    x = synth(drop=0.0)
    eff = C.event_effect(x, MONTHS, "2024-07")
    assert abs(np.nanmedian(eff["post"])) < 0.01
    assert (eff["post"][np.isfinite(eff["post"])] < -0.1).mean() < 0.01
    plc = C.placebo_months(MONTHS, "2024-07", ["2024-07", "2021-09"])
    assert "2024-07" not in plc and "2021-07" not in plc and "2019-07" in plc
    assert all(m.endswith("-07") for m in plc)


def test_event_window_outside_record_is_nan():
    eff = C.event_effect(synth(), MONTHS, "2026-09")
    assert np.isnan(eff["post"]).all() and np.isnan(eff["later"]).all()


def test_recovery_time():
    x = synth(drop=0.3, recover=10)
    rec, seen = C.recovery(x, MONTHS, "2024-07")
    assert seen == len(MONTHS) - MONTHS.index("2024-07") - 1
    assert 7 <= np.nanmedian(rec) <= 13
    rec2, _ = C.recovery(synth(drop=0.3), MONTHS, "2024-07")
    assert np.isnan(rec2).mean() > 0.99


def test_block_bootstrap_interval_covers_estimate():
    rng = np.random.default_rng(0)
    v = rng.normal(1.0, 1.0, 2000)
    est, lo, hi = C.block_bootstrap(C.med(v), np.arange(2000) // 20, 200)
    assert lo < est < hi and abs(est - 1) < 0.1
    est, lo, hi = C.block_bootstrap(C.share(v > 1, np.ones(2000, bool)), np.arange(2000) // 20, 200)
    assert 40 < lo < est < hi < 60


def test_event_rows_event_against_placebo():
    hit = np.arange(400) < 300
    d = dict(months=MONTHS, ndvi=synth(drop=0.3, hit=hit))
    ev = dict(name="Test 2024", date="2024-07-03", month="2024-07", note="")
    rows, eff = A.event_rows("t", d, ev, ["2024-07"], np.arange(400) // 10, 0.1, "ndvi", 20)
    t = pd.DataFrame(rows).set_index("indicator")
    assert 70 < t.loc["Test 2024: pixels with NDVI drop > 0.1 1-4 months after", "value"] < 80
    assert t.loc["Test 2024: placebo years, pixels with NDVI drop > 0.1", "hi"] < 2


def test_ae_event_rows_embedding_change_explains_drop():
    rng = np.random.default_rng(1)
    n, years = 600, list(range(2017, 2026))
    base = rng.normal(0, 1, (n, 1, 8))
    emb = np.repeat(base, len(years), 1) + rng.normal(0, 0.02, (n, len(years), 8))
    drop = rng.uniform(0, 0.4, n)
    emb[:, years.index(2025), 0] -= drop * 5          # damage moves one embedding direction
    emb[:, years.index(2024), 0] -= drop * 2.5
    prob = np.full((n, len(years)), 0.9)
    prob[drop > 0.35, years.index(2025)] = 0.1
    d = dict(emb=emb.astype(np.float32), emb_years=years)
    ev = dict(name="Test 2024", date="2024-07-03", month="2024-07", note="")
    rows = A.ae_event_rows("t", d, prob, ev, [2024], np.arange(n) // 10, -drop, 20)
    t = pd.DataFrame(rows).set_index("indicator")
    lost = t.loc["Test 2024: mapped mangrove before, not after (2023 to 2025)", "value"]
    assert abs(lost - 100 * (drop > 0.35).mean()) < 1e-6
    assert t.loc["Test 2024: Sentinel-2 NDVI change explained by embedding change", "value"] > 0.9
    assert t.loc["Test 2024: embedding cosine distance 2023 to 2025", "value"] > \
        t.loc["Test 2024: embedding cosine distance, event-free year pairs", "hi"]


def test_select_events_filters_and_merges():
    storms = pd.DataFrame(dict(name=["Near", "Weak", "Far"], date=["2019-09-21", "2018-06-15", "2022-09-08"],
                               wind_kt=[70., 35., 72.], max_wind_kt=[75., 40., 90.], min_dist_km=[10., 30., 280.]))
    ev = A.select_events(storms, [dict(name="Hand", date="2025-10-28")], MONTHS, 100, 50)
    assert [e["name"] for e in ev] == ["Near 2019", "Hand 2025"]


def test_select_events_joins_storms_in_one_month():
    storms = pd.DataFrame(dict(name=["Norbert", "Odile"], date=["2014-09-06", "2014-09-15"],
                               wind_kt=[60., 90.], max_wind_kt=[110., 110.], min_dist_km=[78., 20.]))
    ev = A.select_events(storms, None, C.month_list("2013-04", "2026-11"), 100, 50)
    assert len(ev) == 1 and ev[0]["name"] == "Norbert+Odile 2014" and ev[0]["month"] == "2014-09"


def test_load_area_roundtrip(tmp_path):
    from storms.data import NODATA, load_area
    pts = pd.DataFrame(dict(lon=[0.0, 0.1], lat=[1.0, 1.1]))
    pts.to_parquet(tmp_path / "points.parquet")
    v = np.full((2, 12, 4), NODATA, np.int16)
    v[0, 0] = [5000, 2500, -1000, 3]
    np.savez_compressed(tmp_path / "s2_2017.npz", v=v)
    np.savez_compressed(tmp_path / "emb_2017.npz", x=np.ones((2, 64), np.float16))
    d = load_area(tmp_path, "2017-01", "2018-03")
    assert d["ndvi"].shape == (2, 15) and d["ndvi"][0, 0] == pytest.approx(0.5)
    assert np.isnan(d["ndvi"][1]).all() and np.isnan(d["ndvi"][0, 1:]).all()
    assert d["emb"].shape == (2, 1, 64) and d["n"][0, 0] == 3


def test_mangrove_prob_is_the_softmax_of_the_stored_model():
    from storms.data import MANGROVE, mangrove_prob
    rng = np.random.default_rng(0)
    model = dict(classes=np.arange(1, 12), intercept=rng.normal(0, 1, 11), coef=rng.normal(0, 1, (11, 64)))
    emb = rng.normal(0, 0.2, (5, 3, 64)).astype(np.float32)
    emb[0, 0, 0] = np.nan
    p = mangrove_prob(model, emb)
    assert p.shape == (5, 3) and np.isnan(p[0, 0]) and np.isfinite(p[1:]).all()
    z = emb[2, 1] @ model["coef"].T + model["intercept"]
    assert p[2, 1] == pytest.approx(np.exp(z)[MANGROVE - 1] / np.exp(z).sum(), rel=1e-5)
    sk = pytest.importorskip("sklearn.linear_model")
    X, y = rng.normal(0, 1, (330, 64)), np.repeat(np.arange(1, 12), 30)
    m = sk.LogisticRegression(max_iter=3000).fit(X, y)
    ours = mangrove_prob(dict(classes=m.classes_, intercept=m.intercept_, coef=m.coef_), X.astype(np.float32))
    assert np.allclose(ours, m.predict_proba(X.astype(np.float32))[:, 0], atol=1e-6)


def test_looks_counts_clear_observations():
    from storms.landsat import looks
    x = synth(n=50)
    n = np.where(np.isfinite(x), 2, 0)
    out = looks(dict(months=MONTHS, ndvi=x, n=n), "2024-07")
    assert out["pixels_usable_pct"] > 95 and 4 <= out["looks_pre"] <= 6 and 6 <= out["looks_post"] <= 8


def test_cached_inputs_are_complete():
    """Every area in config.yaml has the files the two scripts read."""
    from storms.data import load_config
    cfg = load_config()
    for name in cfg["areas"]:
        p = ROOT / "inputs" / name
        assert (p / "points.parquet").exists() and (p / "storms.csv").exists()
        assert len(list(p.glob("s2_*.npz"))) == 10 and len(list(p.glob("emb_*.npz"))) == 9
    for name in cfg["landsat"]["areas"]:
        p = ROOT / "inputs" / name
        assert (p / "NO_MANGROVE.txt").exists() or (
            (p / "storms_2013.csv").exists() and len(list(p.glob("ls_*.npz"))) == 14)
    assert len(pd.read_csv(ROOT / "inputs" / "embedding_logreg.csv")) == 11
