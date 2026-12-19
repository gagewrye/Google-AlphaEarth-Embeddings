"""WP10 tests on synthetic data only: no network, no Earth Engine, no GPU."""
import io
import json
import struct
import zipfile

import numpy as np
import pytest

from pubdrone import align, fetch_ee, flair_tiles, serbia_check, splits, train_lc
from pubdrone.common import IGNORE, load_config, utm_epsg
from pubdrone.hf import RangeFile

rasterio = pytest.importorskip("rasterio")
torch = pytest.importorskip("torch")


# ---------------------------------------------------------------- remote zip reader
class LocalRange(RangeFile):
    """RangeFile over in-memory bytes: exercises the seek / block-cache / big-read logic."""

    def __init__(self, blob, **kw):
        self.blob = blob
        super().__init__("repo", "path", size=len(blob), **kw)

    def _get(self, start, end, tries=1):
        self.bytes_fetched += end - start + 1
        return self.blob[start:end + 1]


def test_rangefile_reads_zip_members():
    buf = io.BytesIO()
    payload = {f"d/r/m{i}.bin": np.random.default_rng(i).bytes(50_000 + 7 * i) for i in range(20)}
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for k, v in payload.items():
            z.writestr(k, v)
    f = LocalRange(buf.getvalue(), block=4096)
    z = zipfile.ZipFile(f)
    assert sorted(z.namelist()) == sorted(payload)
    for k in ["d/r/m3.bin", "d/r/m17.bin", "d/r/m0.bin"]:
        assert z.read(k) == payload[k]


# ---------------------------------------------------------------- grid placement
def test_snapped_grid_puts_a_node_on_the_native_grid():
    from pyproj import Transformer
    for bounds in [(652000.0, 6860000.0, 653024.0, 6861024.0),      # near 3 E, UTM 31
                   (956000.0, 6347000.0, 957024.0, 6348024.0),      # 6.2 E, UTM 32
                   (346000.0, 6316000.0, 347536.0, 6316512.0)]:     # -1.4 E, UTM 30
        lon, lat = fetch_ee._lonlat(bounds)
        epsg = utm_epsg(lon, lat)
        g = fetch_ee.snapped_grid(bounds, epsg)
        x0, y1, w, h = g
        assert x0 < bounds[0] and y1 > bounds[3] and x0 + 10 * w > bounds[2] and y1 - 10 * h < bounds[1]
        # the grid node closest to the ROI centre maps onto a UTM 10 m node
        cx, cy = (bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2
        nx = x0 + 10 * round((cx - x0) / 10)
        ny = y1 - 10 * round((y1 - cy) / 10)
        ux, uy = Transformer.from_crs("EPSG:2154", f"EPSG:{epsg}", always_xy=True).transform(nx, ny)
        assert abs(ux / 10 - round(ux / 10)) * 10 < 0.05 and abs(uy / 10 - round(uy / 10)) * 10 < 0.05
        dm, dx = fetch_ee.displacement(g, epsg, bounds)
        assert 0 <= dm <= dx <= 7.08          # nearest neighbour: never more than half a diagonal
    # UTM 31 around 3 E is nearly parallel to Lambert-93: displacement well under a metre
    b = (652000.0, 6860000.0, 653024.0, 6861024.0)
    assert fetch_ee.displacement(fetch_ee.snapped_grid(b, 32631), 32631, b)[1] < 1.0


def test_shift_years():
    assert fetch_ee.shift_years(["2020-12-01", "2021-03-01"], 2) == ["2022-12-01", "2023-03-01"]


# ---------------------------------------------------------------- tiles in WP9 format
def _tif(arr, x0, y1, res=0.2, crs="EPSG:2154", float_noise=False):
    from rasterio.io import MemoryFile
    from rasterio.transform import Affine
    r = res - 2e-17 if float_noise else res
    tr = Affine(r, 0, x0, 0, -r, y1)
    with MemoryFile() as m:
        with m.open(driver="GTiff", width=arr.shape[2], height=arr.shape[1], count=arr.shape[0],
                    dtype=arr.dtype, crs=crs, transform=tr) as d:
            d.write(arr)
        return m.read()


def _fake_domain(tmp_path, dom="D099-2020", roi="AA-S1-1", grid=(2, 2), bad=None):
    """In-memory RGBI and label zips for one ROI of grid patches; returns (rgbi zip, label zip, roi dict)."""
    x0, y1 = 700000.0, 6600000.0
    rz, lz = io.BytesIO(), io.BytesIO()
    patches = []
    rng = np.random.default_rng(0)
    with zipfile.ZipFile(rz, "w") as zr, zipfile.ZipFile(lz, "w") as zl:
        for r in range(1, grid[0] + 1):
            for c in range(1, grid[1] + 1):
                px, py = x0 + (c - 1) * 102.4, y1 - (r - 1) * 102.4
                img = rng.integers(0, 255, (4, 512, 512), dtype=np.uint8)
                lab = np.full((1, 512, 512), 8, np.uint8)
                lab[0, :100] = 6                   # water
                lab[0, 100:120] = 18               # undefined -> ignored
                ox = px + (5.0 if bad == (r, c) else 0.0)
                zr.writestr(flair_tiles.member(dom, "AERIAL_RGBI", roi, r, c), _tif(img, ox, py, float_noise=True))
                zl.writestr(flair_tiles.member(dom, "AERIAL_LABEL-COSIA", roi, r, c), _tif(lab, ox, py))
                patches.append(dict(id=f"{dom}_{roi}_{r}-{c}", row=r, col=c, xmin=px, ymax=py))
    roi_d = dict(name=f"{dom}_{roi}", domain=dom, site=dom, dept=dom.split("-")[0], roi=roi, year=2020,
                 roi_bounds=[x0, y1 - grid[0] * 102.4, x0 + grid[1] * 102.4, y1], n_roi_patches=len(patches),
                 split_flairhub="train", dates=["20200612"], patches=patches)
    return zipfile.ZipFile(io.BytesIO(rz.getvalue())), zipfile.ZipFile(io.BytesIO(lz.getvalue())), roi_d


def _cfg(tmp_path):
    cfg = load_config()
    cfg["data_dir"] = tmp_path
    return cfg


def test_cut_roi_writes_wp9_tiles_and_drops_misplaced_patch(tmp_path):
    cfg = _cfg(tmp_path)
    rz, lz, roi = _fake_domain(tmp_path, bad=(2, 1))
    name, msg = flair_tiles.cut_roi(roi, roi["domain"], rz, lz, cfg)
    out = tmp_path / "tiles8" / name
    meta = json.loads((out / "meta.json").read_text())
    assert meta["n_tiles"] == 3 and meta["dropped"] == {"origin differs from metadata": 1}
    im, lab, cls, pos = (np.load(out / f) for f in ("images.npy", "labels.npy", "cls.npy", "pos.npy"))
    assert im.shape == (3, 3, 512, 512) and im.dtype == np.uint8 and lab.shape == (3, 512, 512)
    assert set(np.unique(lab)) == {6, 8, IGNORE} and set(np.unique(cls)) == {6, 8, 18}
    assert sorted(map(tuple, pos)) == [(0, 0), (0, 512), (512, 512)]
    assert meta["tile_class_px"][6] == 3 * 100 * 512 and len(meta["tile_class_px"]) == len(cfg["classes"])
    agg = np.load(tmp_path / "agg" / f"{name}.npz")
    assert agg["rgbn"].shape == (4, 128, 128) and np.isnan(agg["rgbn"][0, 64:, :64]).all()


def test_wp9_dataset_reads_prepared_tiles(tmp_path):
    """The copied WP9 Tiles / AuxStore read the prepared format; the aux map follows the geometry."""
    from pubdrone.wp9_data import AuxStore, Tiles
    cfg = _cfg(tmp_path)
    rz, lz, roi = _fake_domain(tmp_path)
    flair_tiles.cut_roi(roi, roi["domain"], rz, lz, cfg)
    x0, y1, w, h = 699940.0, 6600060.0, 33, 33          # 10 m grid with 6 px padding
    ee = tmp_path / "ee"
    ee.mkdir()
    X, Y = np.meshgrid(x0 + 10 * (np.arange(w) + 0.5), y1 - 10 * (np.arange(h) + 0.5))
    ae = np.zeros((64, h, w), np.float16)
    ae[0], ae[1] = (X - 700000) / 100, (6600000 - Y) / 100      # band 0 = metres east / 100, band 1 = south
    np.savez(ee / f"{roi['name']}_ae2020.npz", x=ae, n=np.ones((h, w), np.int16), x0=x0, y1=y1, cell=10)
    s2 = np.ones((10, h, w), np.float16) * 0.1
    np.savez(ee / f"{roi['name']}_s2_2020.npz", x=s2, n=np.ones((h, w), np.int16), x0=x0, y1=y1, cell=10)
    chunk = dict(name=roi["name"], site=roi["site"])
    sites = {roi["site"]: dict(year=2020)}
    store = AuxStore(tmp_path, [chunk], sites, ["s2", "ae"])
    norm = {"ae": (np.zeros(64), np.ones(64)), "s2": (np.zeros(13), np.ones(13))}
    ds = Tiles(tmp_path, [roi["name"]], ["s2", "ae"], store, norm, False, sub="tiles8")
    x, y, a, c, i = ds[1]
    assert x.shape == (3, 512, 512) and a.shape == (1, 13 + 64, 16, 16)
    # stride-32 cell centres are 6.4 m apart at 0.2 m: band 0 grows by 0.064 per cell eastwards
    e = a[0, 13].numpy()
    assert np.allclose(np.diff(e[5, 3:13]), 0.064, atol=2e-3)
    p = ds.pos[roi["name"]][1]
    assert abs(e[0, 0] - ((p[1] + 16) * 0.2) / 100) < 2e-3


def test_train_lc_class_lists_and_weights(tmp_path):
    cfg = _cfg(tmp_path)
    names, lut = train_lc.class_list(cfg, "official")
    assert len(names) == 15 and lut is None
    names, lut = train_lc.class_list(cfg, "coarse")
    assert len(names) == 11 and lut[7] == IGNORE and lut[1] == 0 and lut[10] == 6 and lut[IGNORE] == IGNORE
    assert max(v for v in lut[:15] if v != IGNORE) == len(names) - 1

    class DS:
        roots = {}
    rz, lz, roi = _fake_domain(tmp_path)
    flair_tiles.cut_roi(roi, roi["domain"], rz, lz, cfg)
    DS.roots = {roi["name"]: tmp_path / "tiles8" / roi["name"]}
    w, px = train_lc.class_weights(DS, 11, lut)
    assert px[4] > 0 and px[5] > 0 and px.sum() == px[4] + px[5] and w[0] == 0


def test_variants_include_missing_and_shuffle():
    v = [n for n, _ in train_lc.variants8(["s2", "ae"], [1])]
    assert v[:4] == ["base", "mean", "mean:s2", "mean:ae"] and "shuffle:ae" in v and "date:ae:off" not in v
    full = dict(train_lc.variants_lc(["s2", "ae"], "full"))
    assert not any(n.startswith(("shift", "date:ae")) for n in full) and "date:s2:off" in full
    assert full["year:ae:2017"] == {"ae": ("y2017", (0, 0), False)} and "year:ae:2025" in full
    assert [n for n, _ in train_lc.variants_lc(["ae"], "core")] == ["base", "mean", "shuffle"]
    assert train_lc.variants_lc([], "full") == [("base", {})]


def test_sweep_domains_nested_and_tile_count_fixed():
    per = {f"D{i:03d}-2020": (100 if i == 0 else 150 if i == 1 else 300) for i in range(20)}
    for draw in range(5):
        picks = {d: train_lc.pick_domains(per, d, draw, 400) for d in (2, 5, 15, 20)}
        for small, big in ((2, 5), (5, 15), (15, 20)):
            assert [d for d, _ in picks[small]] == [d for d, _ in picks[big]][:small]
        for d, q in picks.items():
            assert sum(n for _, n in q) == 400 and len(q) == d and all(per[x] >= n for x, n in q)
        assert all(per[x] >= 200 for x, _ in picks[2])
    index = [(f"{d}_c{k % 3}", k) for d in per for k in range(per[d])]
    site = lambda k: index[k][0].split("_")[0]
    q = train_lc.pick_domains(per, 5, 0, 400)
    keep = train_lc.subsample_tiles(index, site, q, 0)
    assert len(keep) == len(set(keep)) == 400 and keep == train_lc.subsample_tiles(index, site, q, 0)
    assert {site(k) for k in keep} == {d for d, _ in q}


def test_analyse_lc_tables(tmp_path, monkeypatch):
    import csv
    import yaml
    from pubdrone import analyse_lc
    data, res = tmp_path / "data", tmp_path / "res"
    (res / "runs_lc").mkdir(parents=True)
    data.mkdir()
    (data / "sites.json").write_text(json.dumps({"A": {"year": 2019}, "B": {"year": 2021}}))
    cfg = yaml.safe_load(open(load_config.__globals__["HERE"] / "config.yaml"))
    cfg.update(data_dir=str(data), results_dir=str(res))
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))
    cm = lambda good: [[good, 100 - good], [100 - good, good]]
    years = [f"year:ae:{y}" for y in range(2017, 2026)]

    def run(arm, seed, good, variants, **kw):
        r = dict(arm=arm, shuffle_train=False, rgbi=False, split="official", seed=seed, n_domains=None, draw=None,
                 n_train_tiles=10, quotas=None, classes=["a", "b"], variants=variants, available={"A": {}, "B": {}},
                 confusion={s: [cm(good + (5 if v == "year:ae:2017" else 0)) for v in variants] for s in "AB"},
                 epoch_s=[1], eval_s=1, wall_s=3600)
        r.update(kw)
        (res / "runs_lc" / f"{arm}_{seed}_{kw.get('n_domains')}_{kw.get('rgbi')}.json").write_text(json.dumps(r))
    for s in range(3):
        run("drone", s, 80 + s, ["base"])
        run("drone_ae", s, 85 + s, ["base", "mean", "shuffle"] + years)
        for arm, g in (("drone", 60), ("drone_ae", 70)):
            run(arm, s, g + s, ["base", "mean", "shuffle"] if arm == "drone_ae" else ["base"], n_domains=2, draw=s,
                quotas=[["A", 5], ["B", 5]])
    monkeypatch.setattr("sys.argv", ["x", "--config", str(tmp_path / "c.yaml"), "--tag", "t"])
    analyse_lc.main()
    rows = list(csv.DictReader(open(res / "lc_arms_t.csv")))
    ae = [r for r in rows if r["arm_id"] == "drone_ae" and r["eval_variant"] == "base"][0]
    want = np.mean([(85 + s) / (115 - s) - (80 + s) / (120 - s) for s in range(3)])
    assert abs(float(ae["gain_vs_aerial_only_mean"]) - want) < 1e-4 and ae["clear_of_seed_noise"] == "True"
    sw = {(r["n_domains"], r["arm"]): r for r in csv.DictReader(open(res / "lc_sweep_t.csv"))}
    assert sw[("2", "+ AlphaEarth")]["n_pairs"] == "3" and float(sw[("2", "+ AlphaEarth")]["gain_vs_aerial_only_mean"]) > 0.1
    off = {r["ae_offset_years"]: r for r in csv.DictReader(open(res / "lc_years_offset_t.csv"))}
    assert off["-4"]["n_test_domains"] == "1" and float(off["-4"]["change_mean"]) > 0 and off["-2"]["n_test_domains"] == "2" and off["0"]["change_mean"] in ("0.0", "0")
    gpu = list(csv.DictReader(open(res / "lc_gpu_t.csv")))
    assert gpu[-1]["runs"] == "12" and float(gpu[-1]["gpu_hours"]) == 12
    assert list(csv.DictReader(open(res / "lc_rgbi_2x2_t.csv"))) == []       # no RGBI runs yet
    with pytest.raises(SystemExit):
        analyse_lc.main()
    for s in range(3):                                                        # RGBI: NIR closes most of the gap
        run("drone", s, 84 + s, ["base"], rgbi=True)
        run("drone_ae", s, 86 + s, ["base", "mean", "shuffle"] + years, rgbi=True)
    monkeypatch.setattr("sys.argv", ["x", "--config", str(tmp_path / "c.yaml"), "--tag", "t2"])
    analyse_lc.main()
    t = {r["metric_or_class"]: r for r in csv.DictReader(open(res / "lc_rgbi_2x2_t2.csv"))}
    assert set(t) == {"mIoU", "a", "b"} and float(t["mIoU"]["nir_gain_no_sat_mean"]) > 0
    assert float(t["mIoU"]["gain_rgbi_mean"]) < float(t["mIoU"]["gain_rgb_mean"]) and t["mIoU"]["gain_rgbi_minus_gain_rgb_clear"] == "True"


def test_filerows_and_variant_groups(tmp_path):
    import pickle
    a = np.random.default_rng(0).integers(0, 255, (3, 4, 6, 5), dtype=np.uint8)
    np.save(tmp_path / "a.npy", a)
    r = train_lc.FileRows(tmp_path / "a.npy")
    assert r.shape == a.shape and np.array_equal(r[2], a[2]) and np.array_equal(r[1, :, 2:4, 1:3], a[1, :, 2:4, 1:3])
    r2 = pickle.loads(pickle.dumps(r))
    assert r2._f is None and np.array_equal(r2[0], a[0])
    core, groups = train_lc.split_variants(train_lc.variants_lc(["s2", "ae"], "full"))
    assert [n for n, _ in core] == ["base", "mean", "mean:s2", "mean:ae", "shuffle", "shuffle:s2", "shuffle:ae"]
    g = dict(groups)
    assert [n for n, _ in g["off"]] == ["date:s2:off"] and [n for n, _ in g["y2019"]] == ["year:ae:2019"] and len(groups) == 5 + 9


def test_queue_order_and_memory_helpers():
    from pubdrone import queue_lc, winmem
    import os
    phases = [p for p, _ in queue_lc.jobs()]
    order = list(dict.fromkeys(phases))
    assert order == ["P1", "P2a", "P5", "P5s2", "P2b", "P7", "P2c", "P4", "P6", "F1", "F2", "F1d", "F3", "F4", "F5"]
    f = [j for p, j in queue_lc.jobs() if p.startswith("F")]
    assert len(f) == 36 + 10 + 5 and sum("--aux-dropout" in j for j in f) == 12 + 4 + 5 and all("--note" in j for j in f)
    ws, pv, n = winmem.tree_memory(os.getpid())
    assert n >= 1 and ws > 0 and pv > 0 and winmem.available_bytes() > 0


def test_rgbi_stack_and_stem():
    rgb = np.arange(2 * 3 * 4 * 4, dtype=np.uint8).reshape(2, 3, 4, 4)
    nir = np.full((2, 1, 4, 4), 7, np.uint8)
    s = train_lc._Stack4(rgb, nir)
    assert s.shape == (2, 4, 4, 4) and s[1].shape == (4, 4, 4) and (s[1][3] == 7).all()
    assert s[0, :, 1:3, 0:2].shape == (4, 2, 2) and (s[0, :, 1:3, 0:2][:3] == rgb[0, :, 1:3, 0:2]).all()
    import torch
    m = train_lc.widen_stem(train_lc.build("resnet18", 0, "bottleneck", False, n_out=3))
    w = m.stem[0].weight
    assert w.shape[1] == 4 and torch.equal(w[:, 3], w[:, 0])
    assert m(torch.zeros(1, 4, 64, 64)).shape == (1, 3, 64, 64)


# ---------------------------------------------------------------- splits
def test_splits_hold_out_whole_departements():
    sites = {f"D0{i:02d}-2020": dict(dept=f"D0{i:02d}", lon=float(i % 7), lat=43 + i % 5) for i in range(30)}
    sites["D017-2018"] = dict(dept="D017", lon=2.0, lat=44.0)
    chunks = [dict(name=f"{s}_R{k}", site=s, dept=v["dept"], bounds=[k * 5000.0, 0, k * 5000.0 + 1000, 1000], n_tiles=10)
              for s, v in sites.items() for k in range(3)]
    sp, region = splits.make_splits(chunks, sites)
    by = {c["name"]: c for c in chunks}
    for name, s in sp.items():
        assert not set(s["train"]) & set(s["test"]) and len(s["train"]) + len(s["test"]) == len(chunks)
        if name != "within":
            assert not {by[n]["dept"] for n in s["train"]} & {by[n]["dept"] for n in s["test"]}
    assert sorted(n for k in range(5) for n in sp[f"region{k}"]["test"]) == sorted(by)
    assert len(sp["within"]["test"]) == len(sites)
    assert {by[n]["dept"] for n in sp["official"]["test"]} <= set(splits.OFFICIAL_TEST)


# ---------------------------------------------------------------- registration helpers
def test_bin_means_and_offset_recovery():
    rng = np.random.default_rng(0)
    field = rng.normal(size=(20, 20))                                # truth on a 10 m grid
    xs = np.arange(0, 200, 1.6) + 0.8
    X, Y = np.meshgrid(xs, 200 - xs)
    true_shift = np.array([4.0, -6.0])                               # aerial sits 4 m west, 6 m north of truth
    ax, ay = X - true_shift[0], Y - true_shift[1]
    v = field[np.clip((200 - Y) // 10, 0, 19).astype(int), np.clip(X // 10, 0, 19).astype(int)].ravel()
    grid = (0.0, 200.0, 20, 20)
    best = max(((dx, dy) for dx in align.OFFSETS for dy in align.OFFSETS),
               key=lambda d: align.r2_line(*(lambda m, c: (m[c], field[c]))(*align.bin_means(ax.ravel() + d[0], ay.ravel() + d[1], v, grid))))
    assert tuple(best) == (4, -6)


# ---------------------------------------------------------------- shapefile reader
def test_shapefile_area_and_dbf(tmp_path):
    pts = [(0, 0), (0, 10), (10, 10), (10, 0), (0, 0)]                # clockwise outer ring, 100 m2
    rec = struct.pack("<i4di", 5, 0, 0, 10, 10, 1) + struct.pack("<i", len(pts)) + struct.pack("<i", 0)
    rec += b"".join(struct.pack("<2d", *p) for p in pts)
    body = struct.pack(">2i", 1, len(rec) // 2) + rec
    (tmp_path / "t.shp").write_bytes(b"\0" * 100 + body)
    hdr = struct.pack("<4BIHH", 3, 0, 0, 0, 1, 32 + 32 + 1, 1 + 5) + b"\0" * 20
    fld = b"class".ljust(11, b"\0") + b"C" + b"\0" * 4 + bytes([5]) + b"\0" * 15
    (tmp_path / "t.dbf").write_bytes(hdr + fld + b"\x0d" + b" " + b"3".ljust(5) + b"\x1a")
    assert serbia_check.read_shp_areas(tmp_path / "t.shp") == [100.0]
    assert serbia_check.read_dbf(tmp_path / "t.dbf") == [{"class": "3"}]


def test_dropout_run_name():
    import argparse
    a = argparse.Namespace(rgbi=False, shuffle_train=False, split="official", n_domains=0, seed=1, aux_dropout=0.3)
    assert train_lc.run_name(11, "drone_ae", "film", ["ae"], a) == "resnet18_lc11_drone_ae_film_drop0.3_official_s1"
    a.aux_dropout = 0.0
    assert train_lc.run_name(11, "drone_ae", "late", ["ae"], a) == "resnet18_lc11_drone_ae_late_official_s1"


def test_report_fusion_pairs_by_seed_with_wp9_clear_rule(tmp_path):
    import csv
    import yaml
    from pubdrone import report_fusion as rf
    assert rf.clear([0.02, 0.03, 0.025], 0.005, 0.01) and not rf.clear([0.02, -0.01, 0.03], 0.0, 0.0)
    assert not rf.clear([0.02, 0.03], 0.0, 0.0) and not rf.clear([0.02, 0.03, 0.025], 0.03, 0.0)
    data, res = tmp_path / "data", tmp_path / "res"
    (res / "runs_lc").mkdir(parents=True)
    data.mkdir()
    cfg = yaml.safe_load(open(load_config.__globals__["HERE"] / "config.yaml"))
    cfg.update(data_dir=str(data), results_dir=str(res))
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))
    cm = lambda good: [[good, 100 - good], [100 - good, good]]       # IoU of each class = good / (200 - good)

    def run(fusion, seed, good, missing=None, drop=0.0, **kw):
        variants = ["base"] if fusion is None else ["base", "mean", "shuffle"]
        goods = [good] if fusion is None else [good, missing, 50]
        r = dict(arm="drone" if fusion is None else "drone_ae", inputs=[] if fusion is None else ["ae"],
                 fusion=fusion or "none", shuffle_train=False, rgbi=False, split="official", seed=seed, n_domains=None,
                 draw=None, n_train_tiles=10, aux_dropout=drop, classes=["a", "b"], variants=variants,
                 confusion={"A": [cm(g) for g in goods]}, wall_s=60)
        r.update(kw)
        (res / "runs_lc" / f"{fusion}_{drop}_{seed}_{kw.get('rgbi')}.json").write_text(json.dumps(r))
    for s in range(3):
        run(None, s, 80 + s)
        run("late", s, 85 + s, missing=78 + s)                    # gains when present, loses when missing
        run("late", s, 84 + s, missing=80 + s, drop=0.3)          # dropout: smaller loss when missing
        run("film", s, 90, missing=60, rgbi=True)                 # RGBI: not part of the comparison
    rf.main(["--config", str(tmp_path / "c.yaml"), "--tag", "t"])
    s = {(r["design"], r["dropout"]): r for r in csv.DictReader(open(res / "lc_fusion_summary_t.csv"))}
    assert set(s) == {("late", "0.0"), ("late", "0.3")}
    iou = lambda g: g / (200 - g)
    want = np.mean([iou(85 + k) - iou(80 + k) for k in range(3)])
    assert abs(float(s[("late", "0.0")]["present_vs_image"]) - want) < 1e-4 and s[("late", "0.0")]["present_clear"] == "True"
    assert float(s[("late", "0.0")]["missing_vs_image"]) < 0 and s[("late", "0.0")]["missing_clear"] == "True"
    nd = {(r["variant"], r["metric"]): r for r in csv.DictReader(open(res / "lc_fusion_vs_nodrop_t.csv"))}
    assert float(nd[("missing", "miou")]["minus_nodrop"]) > 0 and nd[("missing", "miou")]["pairs"] == "3"
    assert "late" in (res / "lc_fusion_t.md").read_text(encoding="utf-8")
    with pytest.raises(SystemExit):                                # never overwrites
        rf.main(["--config", str(tmp_path / "c.yaml"), "--tag", "t"])
    rf.main(["--config", str(tmp_path / "c.yaml"), "--tag", "t", "--gpu"])
    g = list(csv.DictReader(open(res / "lc_fusion_gpu_t.csv")))
    assert [r["runs"] for r in g] == ["3", "3", "6"]                # late 0 and 0.3 are new; image only is reused
    rf.main(["--config", str(tmp_path / "c.yaml"), "--tag", "t", "--seeds"])
    sd = list(csv.DictReader(open(res / "lc_fusion_seeds_t.csv")))
    assert len(sd) == 3 * 3 + 2 * 3 * 2 * 3                         # image only: present x 3 metrics; late x2: 2 variants
    from pubdrone.analyse_lc import load_runs
    wt = rf.water_table(load_runs(res / "runs_lc"), cls="b")
    assert len(wt) == 2 * 3 * 2 and all(0 <= r["water_recall"] <= 1 for r in wt)   # 2 late arms x 3 seeds x 2 variants
    m = [r for r in wt if r["dropout"] == 0 and r["variant"] == "missing" and r["seed"] == 0][0]
    assert abs(m["water_recall"] - 0.78) < 1e-9 and m["water_mostly_predicted_as"] == "b"
