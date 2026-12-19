"""Synthetic tests for drone_val/products.py (no drone data, no network)."""
import json

import numpy as np
import pandas as pd
import pytest

from drone_val import common, products as P
from test_wp3_drone import Oracle, make_site


def test_tile_names_and_degree_cells():
    assert P.degree_cells(-77.4, 17.8, -77.3, 17.9) == [(-78, 17)]
    assert sorted(P.degree_cells(-78.01, 17.99, -77.99, 18.01)) == [(-79, 17), (-79, 18), (-78, 17), (-78, 18)]
    assert P.gmw_name(-78, 17) == "GMW_N18W078_v4019_mng.tif"      # named by the north-west corner
    assert P.gmw_name(8, -1) == "GMW_N00E008_v4019_mng.tif"
    assert P.fcc_name(2020, -78, 17) == "FCC_2020_W78_N17.tif"     # named by the south-west corner
    assert P.fcc_name(2018, 100, 12) == "FCC_2018_E100_N12.tif"


def write_geo_tif(path, arr, west, north, res, nodata=None):
    import rasterio
    from rasterio.transform import from_origin
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1,
                       dtype=arr.dtype, crs="EPSG:4326", transform=from_origin(west, north, res, res),
                       nodata=nodata) as ds:
        ds.write(arr, 1)


def test_sample_nearest_takes_the_pixel_under_the_cell_centre(tmp_path):
    from pyproj import Transformer
    res, west, north = 0.0001, -77.5, 18.0
    rows, cols = np.mgrid[0:400, 0:300]
    arr = ((rows * 7 + cols) % 200).astype(np.int16)
    arr[:, 0:3] = -32768                                   # the tile's own nodata
    write_geo_tif(tmp_path / "t.tif", arr, west, north, res, nodata=-32768)
    x0, y1 = Transformer.from_crs(4326, 32618, always_xy=True).transform(west + 0.0101, north - 0.0101)
    x0, y1 = np.floor(x0 / 10) * 10, np.floor(y1 / 10) * 10
    w, h = 40, 30
    got = P.sample_nearest([tmp_path / "t.tif"], "EPSG:32618", x0, y1, w, h)
    X, Y = P.cell_centres(x0, y1, w, h)
    assert X[0, 0] == x0 + 5 and Y[0, 0] == y1 - 5 and Y[1, 0] == y1 - 15
    lon, lat = Transformer.from_crs(32618, 4326, always_xy=True).transform(X, Y)
    c, r = np.floor((lon - west) / res).astype(int), np.floor((north - lat) / res).astype(int)
    assert (got == arr[r, c]).all()
    # a window that runs off the tile, and one over the nodata columns: both give the fill value
    off = P.sample_nearest([tmp_path / "t.tif"], "EPSG:32618", x0 - 2000, y1, 10, 5)
    assert (off == P.NODATA).all()
    xn, _ = Transformer.from_crs(4326, 32618, always_xy=True).transform(west + 0.00015, north - 0.0101)
    edge = P.sample_nearest([tmp_path / "t.tif"], "EPSG:32618", np.floor(xn / 10) * 10, y1, 1, 5, fill=0)
    assert (edge == 0).all()
    assert (P.sample_nearest([], "EPSG:32618", x0, y1, 4, 4, fill=0) == 0).all()   # no tile: nothing mapped


def test_products_end_to_end(tmp_path):
    n, pad = 12, P.PAD
    cfg = dict(pad_px=3, label_year=2020,
               sites=dict(s1=dict(year=2022, stable_years=[2021, 2022, 2023], holdout="r1",
                                  crs="EPSG:32618")))
    make_site(tmp_path, "s1", 2022, [2020, 2021, 2022, 2023], flip_year=2023)
    # GMW v3 (in the aux file): the four canopy columns and one water column
    f = tmp_path / "ee" / "s1" / "Chunk S_aux.npz"
    aux = dict(np.load(f))
    aux["gmw2020"] = np.zeros_like(aux["class2020"])
    aux["gmw2020"][:, pad:pad + 5] = 1
    np.savez(f, **aux)
    # GMW v4: exactly the canopy columns. Canopy cover 2022: 80% on three of them, 20% elsewhere.
    shape = (n + 2 * pad, n + 2 * pad)
    g4 = np.zeros(shape, np.uint8)
    g4[:, pad:pad + 4] = 1
    fcc = np.full(shape, 20, np.uint8)
    fcc[:, pad:pad + 3] = 80
    (tmp_path / "products" / "s1").mkdir(parents=True)
    np.savez(tmp_path / "products" / "s1" / "Chunk S.npz", pad=pad, gmw4_2020=g4, fcc2022=fcc,
             fcc2020=np.full(shape, P.NODATA, np.uint8))
    # Sentinel-2 cache as WP8 writes it: one row per cell, cell centres, NDVI * 10000
    rows, cols = np.mgrid[0:n, 0:n]
    s2 = tmp_path / "s2" / "s1" / "Chunk S"
    s2.mkdir(parents=True)
    pd.DataFrame(dict(x=(5000 + 10 * cols + 5).ravel().astype(float),
                      y=(9000 - 10 * rows - 5).ravel().astype(float))).to_parquet(s2 / "points.parquet")
    ndvi = np.where((cols < 4) | (cols == 5), 6000, 1000).ravel()
    v = np.zeros((n * n, 12, 4), np.int16)
    v[..., 0] = ndvi[:, None]
    v[..., 3] = 1
    v[2 * n + 11, 3:, 3] = 0                       # one cell with 3 clear months: no NDVI, dropped
    np.savez(s2 / "s2_2022.npz", v=v)
    thr = tmp_path / "thr.json"
    thr.write_text(json.dumps(dict(per_site=dict(s1=dict(own=0.5, transfer=0.4)))))
    bundle = lambda holdout, seed: dict(model=Oracle(), classes=[1, 4, 6, 7], threshold=0.5,
                                        name="logreg", seed=seed, holdout=holdout)
    models = {("pooled", "logreg", s): bundle(None, s) for s in (0, 1)}
    models[("holdout_r1", "logreg", 0)] = bundle("r1", 0)
    out = P.run(cfg, tmp_path, tmp_path / "res" / "products", models=models, s2_dir=tmp_path / "s2",
                ndvi_thresholds=thr)
    sc = out["product_scores"]
    at = sc[sc.threshold == 0.5].set_index(["cells", "product"])
    assert at.loc[("all", "gmw_v4_2020"), "n"] == 11 * 12 - 1          # same cells for every map
    assert set(at.loc["all"].n) == {131} and set(at.loc["stable"].n) == {120}
    assert at.loc[("all", "gmw_v4_2020"), "iou"] == 1.0
    assert at.loc[("all", "gmw_v3_2020"), "iou"] == pytest.approx(44 / 55)
    assert at.loc[("all", "gmw_v3_2020"), "precision"] == pytest.approx(0.8)
    assert at.loc[("all", "s2_ndvi_rule"), "iou"] == pytest.approx(44 / 55)
    assert at.loc[("all", "gmw_v3_2020_and_ndvi"), "iou"] == 1.0
    assert at.loc[("all", "alphaearth_logreg_pooled"), "iou"] == 1.0
    assert at.loc[("all", "alphaearth_logreg_pooled"), "n_seeds"] == 2
    assert at.loc[("all", "fcc_2022_ge50"), "iou"] == pytest.approx(33 / 44)
    assert at.loc[("all", "fcc_2022_ge50"), "recall"] == pytest.approx(0.75)
    assert not any(p.startswith("fcc_2020") for p in sc["product"])     # all nodata: not scored
    assert ("all", "labels_2020") not in at.index                       # the label has its own cells
    assert at.loc[("label_defined", "labels_2020"), "n"] == 130
    fr = sc[sc.threshold.isna() & (sc.cells == "all")].set_index("product")
    assert fr.loc["fcc_2022", "mae"] == pytest.approx((33 * 0.2 + 11 * 0.8 + 87 * 0.2) / 131)
    assert fr.loc["fcc_2022_in_gmw_v4", "mae"] == pytest.approx((33 * 0.2 + 11 * 0.8) / 131)
    ext = out["extent_agreement"].set_index("product")
    assert ext.loc["gmw_v4_2020", "iou_vs_gmw_v3_2020"] == pytest.approx(0.8)
    assert ext.loc["gmw_v3_2020", "mangrove_canopy_under"] == 11
    assert ext.loc["gmw_v4_2020", "canopy_not_mangrove"] == 0
    sh = out["shift_check"]
    sh = sh[sh.dy_cells == 0].set_index("dx_cells").mangrove_iou
    assert sh[0] == 1.0 and sh[1] < 1.0 and sh[-1] < 1.0
    s = out["summary"]
    assert list(s.columns) == common.SUMMARY_COLUMNS
    assert {"mangrove_iou", "mangrove_precision", "mangrove_recall", "balanced_accuracy"} == set(s.metric)
    assert (tmp_path / "res" / "products" / "summary.csv").exists()
    text = P.report(tmp_path / "res" / "products")
    assert "GMW v4.0 2020 extent (10 m)" in text and "Registration check" in text


def test_run_never_writes_over_a_package_csv(tmp_path):
    cfg = dict(pad_px=3, label_year=2020, sites={})
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "summary.csv").write_text("package\n")
    with pytest.raises((SystemExit, Exception)):
        P.run(cfg, tmp_path, tmp_path / "results", models={})
    assert (tmp_path / "results" / "summary.csv").read_text() == "package\n"
