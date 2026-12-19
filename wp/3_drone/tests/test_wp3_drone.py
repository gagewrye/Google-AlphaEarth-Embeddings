"""WP3 tests on synthetic rasters only (no drone data, no Earth Engine)."""
import numpy as np
import pandas as pd
import pytest

from drone_val import aggregate as ag
from drone_val import common, fetch_ee, inventory, score


# ------------------------------------------------------------------ aggregation
def synthetic_labels(h=420, w=530, res=0.1):
    """Raster whose upper-left corner sits 3.27 m east and 2.17 m south of a 10 m grid node."""
    lab = np.full((h, w), 5, np.uint8)
    x_west, y_north = 500_003.27, 2_000_007.83
    return lab, x_west, y_north, res


def test_aggregate_fractions_and_full_cover():
    lab, x0, y1, res = synthetic_labels()
    # the cell with west edge 500010 and north edge 2000000 holds cols 67..166, rows 78..177
    lab[78:178, 67:117] = 1          # west half mangrove
    lab[78:128, 117:167] = 4         # north-east quarter water
    out = ag.aggregate_array(lab, x0, y1, res)
    assert out["x0"] == 500_000 and out["y1"] == 2_000_010 and out["full_px"] == 10_000
    fr, full = ag.fractions(out), ag.full_cover(out)
    assert out["n_px"].shape == (5, 6)
    assert full.sum() == 3 * 4 and not full[0].any() and not full[:, 0].any()   # edges are partial
    assert full[1, 1]
    np.testing.assert_allclose(fr[[1, 4, 5], 1, 1], [0.5, 0.25, 0.25])
    np.testing.assert_allclose(fr[5, 2, 2], 1.0)
    assert out["n_px"].sum() == lab.size


def test_unlabelled_pixel_breaks_full_cover_and_bad_value_raises():
    lab, x0, y1, res = synthetic_labels()
    lab[100, 100] = 0
    out = ag.aggregate_array(lab, x0, y1, res)
    assert not ag.full_cover(out)[1, 1] and ag.full_cover(out).sum() == 11
    lab[5, 5] = 255
    with pytest.raises(ValueError):
        ag.aggregate_array(lab, x0, y1, res)


def test_narrow_and_wide_roads_are_separated():
    lab = np.full((600, 600), 3, np.uint8)
    lab[100:130, :] = 7              # 3 m wide road
    lab[300:500, :] = 7              # 20 m wide road
    out = ag.aggregate_array(lab, 0.0, 60.0, 0.1)
    assert out["counts"][7].sum() == 230 * 600
    assert out["narrow"].sum() == 30 * 600                  # only the 3 m road is narrow
    assert out["narrow"][1].sum() == 30 * 600               # rows 100..199 = second cell row
    assert out["narrow"][3:5].sum() == 0


def test_aggregate_file_rejects_geographic_crs(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin
    p = tmp_path / "x.tif"
    with rasterio.open(p, "w", driver="GTiff", height=10, width=10, count=1, dtype="uint8",
                       crs="EPSG:4326", transform=from_origin(-77, 18, 1e-6, 1e-6)) as ds:
        ds.write(np.ones((1, 10, 10), np.uint8))
    with pytest.raises(ValueError):
        ag.aggregate_file(p)


# ------------------------------------------------------------------ inventory
SITES = {"west": dict(crs="EPSG:32618", bbox=[-78.4, 17.7, -76.2, 18.6]),
         "east": dict(crs="EPSG:32612", bbox=[-110.8, 24.0, -110.2, 24.4])}


def write_tif(path, arr, crs="EPSG:32618", x=268_000.0, y=1_971_000.0):
    import rasterio
    from rasterio.transform import from_origin
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1],
                       count=1, dtype="uint8", crs=crs, transform=from_origin(x, y, 0.1, 0.1)) as ds:
        ds.write(arr[None])


def test_inventory_picks_one_file_and_checks_the_key(tmp_path):
    pytest.importorskip("rasterio")
    rng = np.random.default_rng(0)
    good = rng.integers(0, 9, (50, 60)).astype(np.uint8)
    old = np.where(good == 1, 1, 255).astype(np.uint8)           # old mask: 255 is not in the key
    write_tif(tmp_path / "Chunk A" / "labels_merged.tif", good)
    write_tif(tmp_path / "Chunk A" / "labels_final.tif", good)
    write_tif(tmp_path / "Chunk A" / "labels.tif", old)
    write_tif(tmp_path / "Chunk B" / "labels.tif", old)
    (tmp_path / "Chunk B" / "labels2.tif").write_bytes(b"")
    df = inventory.inventory(tmp_path, SITES, ["labels_merged.tif", "labels_final.tif"])
    a = df[df.chunk == "Chunk A"].set_index("file")
    assert a.scored.to_dict() == {"labels.tif": False, "labels_final.tif": False,
                                  "labels_merged.tif": True}
    assert a.loc["labels_merged.tif", "site"] == "west"
    assert a.loc["labels_merged.tif", "n_3"] == (good == 3).sum()
    assert not a.loc["labels.tif", "matches_key"] and a.loc["labels.tif", "other_values"] == "255"
    b = df[df.chunk == "Chunk B"]
    assert not b.scored.any()
    assert set(b.status) == {"ok", "empty file", "no usable relabel file"}


def test_label_key_parser(tmp_path):
    p = tmp_path / "LABEL_KEY.txt"
    p.write_text("KEY\n===\n\n0 = no data.\n\n"
                 + "".join(f"  {v}  {n:<20} Some help text.\n                          more help\n"
                           for v, n in common.DRONE_CLASSES.items()))
    assert inventory.parse_key(p) == common.DRONE_CLASSES


def test_site_of_needs_crs_and_box():
    assert common.site_of("EPSG:32618", -77.17, 17.82, SITES) == "west"
    assert common.site_of("EPSG:32612", -77.17, 17.82, SITES) is None
    assert common.site_of("EPSG:32612", -110.43, 24.17, SITES) == "east"


# ------------------------------------------------------------------ metrics
def test_binary_metrics():
    t = np.array([1, 1, 1, 0, 0, 0, 0, 0], bool)
    p = np.array([1, 1, 0, 1, 0, 0, 0, 0], bool)
    m = common.binary_metrics(t, p)
    assert m["iou"] == pytest.approx(2 / 4) and m["recall"] == pytest.approx(2 / 3)
    assert m["balanced_accuracy"] == pytest.approx((2 / 3 + 4 / 5) / 2)
    assert np.isnan(common.binary_metrics(np.zeros(4, bool), np.zeros(4, bool))["iou"])


def test_window_and_grid():
    agg = dict(n_px=np.zeros((5, 7)), x0=1000.0, y1=2000.0)
    x0, y1, w, h = fetch_ee.window(agg, 3)
    assert (x0, y1, w, h) == (970.0, 2030.0, 13, 11)
    g = fetch_ee.grid("EPSG:32618", x0, y1, w, h)
    assert g["affineTransform"]["scaleY"] == -10 and g["dimensions"] == {"width": 13, "height": 11}


# ------------------------------------------------------------------ end to end
class Oracle:
    """Stand-in classifier: the class is written in the first embedding band."""
    classes_ = np.array([1, 4, 6, 7])

    def predict_proba(self, X):
        cls = np.rint(X[:, 0] * 10).astype(int)
        return (cls[:, None] == self.classes_[None]).astype(float)


def make_site(root, site, year, years, flip_year=None, pad=3, n=12):
    """One chunk of n x n cells: columns 0-3 mangrove, 4-7 water, 8-9 building, 10-11 narrow road
    (30% of the cell). Row 0 is not fully covered. Embeddings encode the true class; in flip_year
    column 3 is water, so those pixels are not stable."""
    counts = np.zeros((9, n, n), np.uint32)
    counts[1, :, 0:4] = 10_000
    counts[4, :, 4:8] = 10_000
    counts[6, :, 8:10] = 10_000
    counts[7, :, 10:12] = 3_000
    counts[5, :, 10:12] = 7_000
    counts[0, 0] = 5
    narrow = np.zeros((n, n), np.uint32)
    narrow[:, 10:12] = 3_000
    d = root / "agg" / site
    d.mkdir(parents=True)
    np.savez(d / "Chunk S.npz", counts=counts, narrow=narrow, n_px=counts.sum(0), x0=5000.0,
             y1=9000.0, full_px=10_000, crs="EPSG:32618")
    true_cls = np.full((n + 2 * pad, n + 2 * pad), 7)
    true_cls[:, pad:pad + 4] = 1
    true_cls[:, pad + 4:pad + 8] = 4
    true_cls[:, pad + 8:pad + 10] = 6
    e = root / "ee" / site
    e.mkdir(parents=True)
    for y in years:
        c = true_cls.copy()
        if y == flip_year:
            c[:, pad + 3] = 4
        x = np.zeros((64,) + c.shape, np.float16)
        x[0] = c / 10
        np.savez(e / f"Chunk S_emb{y}.npz", x=x, valid=np.ones(c.shape, bool))
    lab = true_cls.copy()
    lab[:, pad + 4] = 1                 # label error: one water column called mangrove
    lab[:, pad + 6] = 3                 # tidal flat -> intertidal mask
    lab[pad + 1, pad] = 255
    seas = np.zeros_like(lab)
    seas[:, pad + 7] = 5                # seasonal water -> intertidal mask
    aux = {"class2020": lab, "seasonality": seas, f"gwl{year}": np.zeros_like(lab),
           "wc": np.zeros_like(lab), "ghsl": np.zeros_like(lab)}
    np.savez(e / "Chunk S_aux.npz", **{k: v.astype(np.int16) for k, v in aux.items()})


def test_score_end_to_end(tmp_path):
    cfg = dict(pad_px=3, label_year=2020,
               sites=dict(s1=dict(year=2022, stable_years=[2021, 2022, 2023], holdout="r1",
                                  crs="EPSG:32618")))
    make_site(tmp_path, "s1", 2022, [2020, 2021, 2022, 2023], flip_year=2023)
    bundle = lambda holdout: dict(model=Oracle(), classes=[1, 4, 6, 7], threshold=0.5,
                                  name="logreg", seed=0, holdout=holdout)
    models = {("pooled", "logreg", 0): bundle(None), ("holdout_r1", "logreg", 0): bundle("r1"),
              ("holdout_other", "logreg", 0): bundle("other")}
    out = score.run(cfg, tmp_path, tmp_path / "res", models=models)
    px = out["scored_pixels"].set_index("mask").n
    assert px["all"] == 11 * 12                      # row 0 is not fully covered
    assert px["stable"] == 11 * 11                   # column 3 flips in 2023
    assert px["no_intertidal"] == 11 * 10            # columns 6 and 7
    d = out["detail"]
    assert set(d.split) == {"none", "pooled", "holdout_r1"}       # other hold-outs are not scored
    m = d[(d.source == "model") & (d.split == "pooled") & (d.emb_year == 2022)
          & (d.decision == "argmax")].set_index(["target", "mask", "threshold"])
    assert m.loc[("mangrove", "stable", 0.5), "iou"] == 1.0
    assert m.loc[("water", "no_intertidal", 0.7), "iou"] == 1.0
    assert m.loc[("building", "all", 0.5), "iou"] == 1.0
    assert m.loc[("impervious", "all", 0.3), "iou"] == 0.5        # the oracle calls roads class 7
    assert m.loc[("road", "all", 0.3), "recall"] == 0.0
    assert m.loc[("road", "all", 0.5), "n_pos"] == 0             # no pixel is half road
    lab = d[(d.source == "labels") & (d.decision == "argmax")].set_index(["target", "mask", "threshold"])
    assert lab.loc[("mangrove", "all", 0.5), "iou"] == pytest.approx(43 / 54)  # 1 masked, 11 false
    f = d[(d.source == "model") & (d.split == "pooled") & (d.emb_year == 2022)
          & (d.decision == "fraction")].set_index(["target", "mask"])
    assert f.loc[("mangrove", "stable"), "mae_hard"] == 0.0
    assert f.loc[("road", "all"), "mae_hard"] == pytest.approx((2 * 1.0 + 2 * 0.3) / 12)
    a = out["attribution"]
    a = a[(a.split == "pooled") & (a.threshold == 0.5)].iloc[0]
    assert a.label_wrong == 11 and a.model_right_label_wrong == 11 and a.model_wrong == 0
    nr = out["narrow_roads"]
    nr = nr[(nr.split == "pooled") & (nr.group == "narrow") & (nr.min_road_frac == 0.3)].iloc[0]
    assert nr.n == 22 and nr.built_up_rate == 0.0
    sh = out["shift_check"]
    sh = sh[(sh.split == "pooled") & (sh.dy_px == 0)].set_index("dx_px").mangrove_iou
    assert sh[0] == 1.0 and sh[1] < 1.0 and sh[-1] < 1.0   # columns: only x shifts matter here
    s = out["summary"]
    assert list(s.columns) == common.SUMMARY_COLUMNS
    assert {"mangrove_iou_f0.5", "water_iou_f0.3", "road_frac_mae_hard",
            "mangrove_balanced_accuracy_f0.7"} <= set(s.metric)
    assert (tmp_path / "res" / "summary.csv").exists()
    assert set(pd.read_csv(tmp_path / "res" / "summary.csv").package) == {"wp3_drone"}


# ------------------------------------------------------------------ training
def test_fit_split_holds_the_region_out(tmp_path):
    from drone_val import train_models
    from mangrove_embed.pixel import load_index
    rng = np.random.default_rng(0)
    centers = {1: rng.normal(size=64), 4: rng.normal(size=64), 6: rng.normal(size=64)}
    for r, lon in (("ra", 10.0), ("rb", 20.0), ("rc", 30.0)):
        d = tmp_path / r
        d.mkdir()
        rows = []
        for i in range(6):
            y = rng.choice([1, 4, 6, 255], size=(16, 16)).astype(np.uint8)
            x = np.zeros((64, 16, 16), np.float32)
            for c, v in centers.items():
                x[:, y == c] = v[:, None]
            x += rng.normal(scale=0.3, size=x.shape)
            np.savez(d / f"chip_{i:04d}.npz", x=x.astype(np.float16), y=y)
            rows.append(dict(chip=f"chip_{i:04d}", lon=lon + i * 0.3, lat=5.0, region=r))
        pd.DataFrame(rows).to_csv(d / "index.csv", index=False)
    cfg = dict(val_frac=0.2, n_train_per_region=400, n_val=200, n_test=300)
    df = load_index(tmp_path, 0.1)
    (name, bundle, res), = train_models.fit_split(df, "rc", ["logreg"], 0, cfg)
    assert bundle["train_regions"] == ["ra", "rb"] and bundle["holdout"] == "rc"
    assert res["test_on"] == "rc" and res["mangrove_iou"] > 0.95
    assert 0 < bundle["threshold"] < 1 and bundle["classes"] == [1, 4, 6]
    cls, proba = score.predict(bundle, np.stack([centers[1], centers[6]]).astype(np.float32))
    assert cls.tolist() == [1, 6] and proba.shape == (2, 11)
    (_, pooled, res), = train_models.fit_split(df, None, ["logreg"], 0, cfg)
    assert pooled["train_regions"] == ["ra", "rb", "rc"] and res["test_on"] == "validation_blocks"


# ------------------------------------------------------------------ canopy lead
def test_canopy_indices_threshold_and_variants():
    from drone_val import canopy
    s2 = np.full((13, 4 + 128, 4 + 128), 0.1, np.float32)
    s2[canopy.B8] = 0.4                       # NDVI = (0.4 - 0.1) / 0.5 = 0.6
    s2[canopy.B3, 64, 64] = np.nan
    nd, mn = canopy.indices(s2, margin=64)
    assert nd.shape == (4, 4) and np.isnan(nd[0, 0]) and nd[1, 1] == pytest.approx(0.6)
    assert mn[1, 1] == pytest.approx(0.0)
    rng = np.random.default_rng(0)
    y = np.r_[np.full(500, 1), np.full(500, 4), np.full(100, 8)]
    ndvi = np.r_[rng.uniform(0.45, 0.9, 500), rng.uniform(-0.3, 0.35, 500), rng.uniform(0.5, 0.9, 100)]
    t, j = canopy.youden_threshold(ndvi, y)
    assert 0.35 <= t <= 0.45 and j == pytest.approx(1.0)
    y = np.array([1, 1, 1, 1, 4, 8], np.uint8)
    ndvi = np.array([0.7, 0.1, 0.1, np.nan, 0.0, 0.0], np.float32)
    mndwi = np.array([0.0, 0.3, -0.2, 0.5, 0.5, 0.5], np.float32)
    assert canopy.apply_variant(y, ndvi, mndwi, "original").tolist() == y.tolist()
    assert canopy.apply_variant(y, ndvi, mndwi, "mask@0.4").tolist() == [1, 255, 255, 1, 4, 8]
    assert canopy.apply_variant(y, ndvi, mndwi, "relabel@0.4").tolist() == [1, 4, 3, 1, 4, 8]


def test_canopy_draw_and_mlp(tmp_path):
    from drone_val import canopy
    rng = np.random.default_rng(1)
    centers = {1: rng.normal(size=64), 4: rng.normal(size=64)}
    paths, s2 = [], []
    for i in range(3):
        y = rng.choice([1, 4, 255], size=(8, 8)).astype(np.uint8)
        x = np.zeros((64, 8, 8), np.float32)
        for c, v in centers.items():
            x[:, y == c] = v[:, None]
        np.savez(tmp_path / f"c{i}.npz", x=x.astype(np.float16), y=y)
        s = np.full((13, 8 + 128, 8 + 128), 0.1, np.float32)
        s[canopy.B8, 64:72, 64:72] = np.where(y == 1, 0.5, 0.05)
        np.savez(tmp_path / f"s{i}.npz", x=s)
        paths.append(str(tmp_path / f"c{i}.npz")); s2.append(str(tmp_path / f"s{i}.npz"))
    X, Y, N, M = canopy.draw(paths, s2, 60, np.random.default_rng(0))
    assert len(Y) == len(X) == len(N) and set(Y) <= {1, 4}
    assert (N[Y == 1] > 0.5).all() and (N[Y == 4] < 0).all()        # NDVI travels with its pixel
    Xn = (X.astype(np.float32) + rng.normal(scale=0.1, size=X.shape)).repeat(20, 0)
    b = canopy.fit_bundle("mlp_bn_do", 0, Xn, Y.repeat(20), None)
    cls, proba = score.predict(b, np.stack([centers[1], centers[4]]).astype(np.float32))
    assert cls.tolist() == [1, 4]
