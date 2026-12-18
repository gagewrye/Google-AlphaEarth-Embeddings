"""Synthetic-data tests for the WP0 collection code (no Earth Engine, no training)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import repro  # noqa: E402

R4 = repro.R4


def _run(res, name, ious, regions=R4, protocol="loro", prec=0.9, rec=0.8, px=1000, valid=10000):
    d = Path(res) / "model_comparison" / name
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(dict(protocol=protocol, region=regions, mangrove_iou=ious, mangrove_ap=0.9,
                      mangrove_precision=prec, mangrove_recall=rec, mangrove_px=px,
                      valid_px=valid)).to_csv(d / "summary.csv", index=False)
    return d


@pytest.fixture
def tree(tmp_path):
    for s, v in enumerate((0.80, 0.82, 0.84)):
        _run(tmp_path, f"loro_fcn_s{s}", [v] * 4)
        _run(tmp_path, f"loro_fcn_rf1_s{s}", [v - 0.01 * s] * 4)
    _run(tmp_path, "pixel_logreg", [0.9, 0.5, 0.8, 1.0])
    _run(tmp_path, "pixel_mlp", [0.8] * 4)
    _run(tmp_path, "pixel_mlp_s1", [0.7] * 4)
    _run(tmp_path, "pixel_mlp_s2", [0.9] * 4)
    return tmp_path


def test_claims_aggregate_seeds_and_regions(tree):
    c = repro.claims(tree).set_index("id").value
    assert c["loro.fcn630"] == pytest.approx(0.82)
    assert c["loro.logreg"] == pytest.approx(0.8)
    assert c["loro.logreg.jamaica"] == pytest.approx(0.5)
    assert c["loro.pixel_mlp.s1"] == pytest.approx(0.7)
    assert c["rf.matched.s2"] == pytest.approx(0.02)      # 630 m minus 10 m, same seed
    assert c["loro.seed_sd.max"] == pytest.approx(0.1)    # pixel MLP: 0.8, 0.7, 0.9
    assert np.isnan(c["loro.segformer"])                  # run absent -> NaN, not an error
    assert np.isnan(c["storm.melissa.damaged"])


def test_compare_statuses(tree, tmp_path_factory):
    other = tmp_path_factory.mktemp("regen")
    for s, v in enumerate((0.80, 0.82, 0.84)):
        _run(other, f"loro_fcn_s{s}", [v + 0.02] * 4)     # +0.02 everywhere
    _run(other, "pixel_logreg", [0.9, 0.5, 0.8, 1.0])
    c = repro.compare(tree, other).set_index("id")
    assert c.loc["loro.fcn630", "regenerated_minus_committed"] == pytest.approx(0.02)
    assert c.loc["loro.fcn630", "regenerated_minus_readme"] == pytest.approx(0.84 - 0.845)
    assert c.loc["loro.fcn630", "reproduces"] == "match"
    assert c.loc["loro.logreg", "reproduces"] == "gap"           # 0.800 vs README 0.825
    assert c.loc["loro.logreg.jamaica", "reproduces"] == "LARGE"  # 0.5 vs 0.575
    assert c.loc["loro.knn", "reproduces"] == "not run"


def test_gap_scales_and_rounding_slack():
    assert repro.gap(76.0, 75.0, "pct") == pytest.approx(0.01)
    assert repro.gap(110.0, 100.0, "rel") == pytest.approx(0.10)
    assert repro.gap(0.03, 0.05, "max") == 0.0 and repro.gap(0.07, 0.05, "max") == pytest.approx(0.02)
    assert np.isnan(repro.gap(float("nan"), 1.0, "unit"))
    assert repro.rounding_slack(0.84, "unit") == pytest.approx(0.005)
    assert repro.rounding_slack(0.845, "unit") == pytest.approx(0.0005)
    assert repro.rounding_slack(75.0, "pct") == pytest.approx(0.005)
    assert repro.status(0.014, slack=0.005) == "match" and repro.status(0.014) == "gap"
    assert repro.status(-0.05) == "LARGE" and repro.status(float("nan")) == "not run"


def test_balanced_accuracy_matches_confusion_matrix():
    rng = np.random.default_rng(0)
    y = rng.random(5000) < 0.3
    p = np.where(rng.random(5000) < 0.85, y, ~y)
    tp, fp, fn, tn = (y & p).sum(), (~y & p).sum(), (y & ~p).sum(), (~y & ~p).sum()
    want = 0.5 * (tp / (tp + fn) + tn / (tn + fp))
    got = repro.balanced_accuracy(tp / (tp + fp), tp / (tp + fn), y.sum(), len(y))
    assert got == pytest.approx(want)
    assert np.isnan(repro.balanced_accuracy(0.5, 0.5, 0, 100))   # no mangrove: undefined


def test_summary_rows_columns_and_content(tree):
    d = Path(tree) / "change" / "change_logreg_k2_y2025_s1"
    d.mkdir(parents=True)
    pd.DataFrame(dict(method=["classify_current", "next_class"], region="all", change_ap=[0.4, 0.5],
                      mangrove_iou=0.95)).to_csv(d / "summary.csv", index=False)
    (d / "change.json").write_text(json.dumps(dict(
        config=dict(labels="logreg", history=2, seed=1), test_year=2025)))
    s = repro.summary_rows(tree, "abc1234", "2026-12-16")
    assert list(s.columns) == repro.SUMMARY_COLUMNS
    assert set(s.package) == {"wp0"} and set(s.commit) == {"abc1234"}
    r = s[(s.notes == "loro_fcn_s1") & (s.metric == "mangrove_iou") & (s.region == "jamaica")].iloc[0]
    assert (r.model, r.split, r.seed, r.value) == ("fcn_630m", "loro_4regions", 1, pytest.approx(0.82))
    ba = s[(s.notes == "pixel_logreg") & (s.metric == "balanced_accuracy")]
    assert len(ba) == 4 and ba.seed.eq(0).all()
    ch = s[(s.split == "change_logreg_k2_y2025") & (s.metric == "change_ap")]
    assert dict(zip(ch.model, ch.value)) == {"classify_current": 0.4, "next_class": 0.5}
    assert ch.seed.eq(1).all()
    assert not s.duplicated(["model", "split", "region", "seed", "metric", "notes"]).any()


def test_rf_table_schema(tmp_path):
    md = tmp_path / "model_comparison"
    for name, dil, width in (("rf_sweep_110m", [1, 1, 1, 1, 1], 64), ("loro_fcn_pc", [1, 2, 4, 8, 16], 64),
                             ("loro_fcn_s0", [1, 2, 4, 8, 16], 64)):
        d = md / name
        d.mkdir(parents=True)
        for region in (["mekong"] if name.startswith("rf_sweep") else R4):
            (d / f"holdout_{region}.json").write_text(json.dumps(dict(
                tag=f"holdout_{region}", train_chips=800, val_chips=100,
                model_info=dict(receptive_field_m=1 + 2 * sum(dil), fcn_dilations=dil, params=1),
                config=dict(fcn_width=width, seed=42),
                test={region: dict(mangrove_iou=0.8, mangrove_f1=0.9, mangrove_ap=0.95, miou=0.3)})))
    t = repro.rf_table(md)
    assert list(t.group.unique()) == ["loro_fcn", "rf-sweep"]     # seeded bench runs are not RF rows
    assert len(t) == 5 and t[t.group == "rf-sweep"].fcn_dilations.iloc[0] == "1-1-1-1-1"
    committed = Path(__file__).resolve().parents[3] / "results" / "receptive_field" / "rf_runs.csv"
    if committed.exists():   # same columns as the W&B export, so `mangrove plots` can read it
        assert list(t.columns) == list(pd.read_csv(committed).columns)


def _index(path, region, n_m=3, n_r=3):
    kinds = ["mangrove"] * n_m + ["random"] * n_r
    df = pd.DataFrame(dict(chip=[f"chip_{i:04d}" for i in range(len(kinds))], kind=kinds,
                           x0=np.arange(len(kinds)) * 1280.0, y1=5e6, lon=1.0, lat=2.0,
                           region=region, crs="EPSG:32618"))
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def test_place_indexes_copies_bytes_and_refuses_short_or_foreign(tmp_path):
    import chips_from_index as cfi
    src, dst = tmp_path / "idx", tmp_path / "data"
    _index(src / "jamaica" / "index.csv", "jamaica")
    h = cfi.place_indexes(src, dst, ["jamaica"], 3, 3)
    out = dst / "chips" / "jamaica" / "index.csv"
    assert out.read_bytes() == (src / "jamaica" / "index.csv").read_bytes()
    assert h["jamaica"] == cfi.sha(out)
    assert cfi.place_indexes(src, dst, ["jamaica"], 3, 3) == h          # idempotent
    assert len(cfi.missing(dst, ["jamaica"])["jamaica"]) == 6           # nothing pulled yet
    (dst / "chips" / "jamaica" / "chip_0000.npz").write_bytes(b"x")
    assert len(cfi.missing(dst, ["jamaica"])["jamaica"]) == 5
    with pytest.raises(ValueError):                                      # would be topped up
        cfi.place_indexes(src, tmp_path / "d2", ["jamaica"], 4, 3)
    _index(src / "mekong" / "index.csv", "jamaica")
    with pytest.raises(ValueError):                                      # names another region
        cfi.place_indexes(src, tmp_path / "d3", ["mekong"], 3, 3)
    _index(src / "jamaica" / "index.csv", "jamaica", 4, 4)
    with pytest.raises(ValueError):                                      # never overwrite a different index
        cfi.place_indexes(src, dst, ["jamaica"], 3, 3)


def test_verify_indexes_parses_readme_and_catches_mismatch(tmp_path):
    import verify_indexes as vi
    files = {}
    for r in ("everglades", "jamaica", "mahakam"):
        _index(tmp_path / "c" / r / "index.csv", r)
        files[r] = vi.sha(tmp_path / "c" / r / "index.csv")
    other = "f" * 64
    text = "\n".join([
        "| region | rows | source | written | commit | sha256 |", "|---|---|---|---|---|---|",
        f"| everglades | 6 | `data/chips2/everglades/index.csv` | 08:43 | `a02f73a` | {files['everglades']} |",
        f"| jamaica | 6 | `data/chips2/jamaica/index.csv` | 08:45 + 08:49 | `a` + `b` | {files['jamaica']} |",
        f"| mahakam | 6 | `data/chips/mahakam/index.csv` | 10:39 | `e30ef66` | {files['mahakam']} |",
        f"  - `data/chips/jamaica/index.csv`, 300 rows, {other}"])
    h = vi.parse_hashes(text)
    assert h["chips2"] == files
    assert h["chips"] == {"jamaica": other, "mahakam": files["mahakam"]}     # no everglades in the sweep set
    assert vi.verify(tmp_path / "c", h["chips2"]) == []
    bad = vi.verify(tmp_path / "c", h["chips"])
    assert len(bad) == 1 and bad[0].startswith("jamaica: sha256")
    assert vi.verify(tmp_path / "c", h["chips2"], ["papua"]) == ["papua: no recorded hash"]
    (tmp_path / "c" / "mahakam" / "index.csv").unlink()
    assert "missing" in vi.verify(tmp_path / "c", h["chips2"], ["mahakam"])[0]


def test_verify_accepts_same_footprints_only_with_reference(tmp_path):
    import verify_indexes as vi
    _index(tmp_path / "a" / "papua" / "index.csv", "papua")
    ref = pd.read_csv(tmp_path / "a" / "papua" / "index.csv")
    moved = ref.assign(lon=ref.lon + 1e-12)                       # same chips, different bytes
    (tmp_path / "b" / "papua").mkdir(parents=True)
    moved.to_csv(tmp_path / "b" / "papua" / "index.csv", index=False, float_format="%.15f")
    want = {"papua": vi.sha(tmp_path / "a" / "papua" / "index.csv")}
    assert len(vi.verify(tmp_path / "b", want)) == 1               # hash only: rejected
    assert vi.verify(tmp_path / "b", want, reference={"papua": ref}) == []
    shifted = ref.assign(x0=ref.x0 + 10)
    shifted.to_csv(tmp_path / "b" / "papua" / "index.csv", index=False)
    assert len(vi.verify(tmp_path / "b", want, reference={"papua": ref})) == 1   # footprints differ
