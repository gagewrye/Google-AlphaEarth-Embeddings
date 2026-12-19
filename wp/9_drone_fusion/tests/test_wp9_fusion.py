"""Synthetic-data tests for WP9: no drone data, no Earth Engine, no GPU, no downloads."""
import json

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")

from fusion.common import clusters, counts_to_metrics, parent_of, site_of
from fusion.data import AuxStore, Tiles, bilinear, cell_index, edge_mask, finish, s2_features
from fusion.fetch_ee import chunk_grid, s2_windows
from fusion.model import FusionUNet, Fuse, jaccard_bce
from fusion.tiles import block_sum, candidate_tiles
from fusion.train import make_splits, variants_for

SITES = {"east": dict(lon=[-90, 0], crs="EPSG:32618", year=2022, years=[2021, 2022], s2_window=["02-01", "05-01"],
                      s2_offseason=["2022-08-01", "2022-11-01"]),
         "west": dict(lon=[-180, -90], crs="EPSG:32612", year=2018, years=[2018], s2_window=["04-01", "07-01"],
                      s2_offseason=["2018-10-01", "2019-01-01"])}


def make_world(tmp, T=64, n_tiles=6):
    """Two sites, two chunks each. The label is mangrove where the 10 m 'satellite' value is high,
    and the drone image is noise, so only the satellite input can explain the label."""
    rng = np.random.default_rng(0)
    chunks = []
    for k, (site, left) in enumerate([("east", 300000.0), ("east", 305000.0), ("west", 400000.0), ("west", 405000.0)]):
        name = f"Chunk {k}"
        top, res = 2000000.0, 0.1
        root = tmp / "tiles" / name
        root.mkdir(parents=True)
        x0, y1, w, h = chunk_grid((left, top - 100, left + 100, top), 10, 2)
        field = np.repeat(np.repeat(rng.random((h // 2 + 1, w // 2 + 1)) > 0.5, 2, 0), 2, 1)[:h, :w].astype(np.float32)
        pos = np.array([(int(r), int(c)) for r, c in rng.integers(0, 1000 - T, (n_tiles, 2))], np.int32)
        labels = np.zeros((n_tiles, T, T), np.uint8)
        for i, (r, c) in enumerate(pos):
            yy = top - (r + np.arange(T) + 0.5) * res
            xx = left + (c + np.arange(T) + 0.5) * res
            iy = np.clip(((y1 - yy) / 10).astype(int), 0, h - 1)
            ix = np.clip(((xx - x0) / 10).astype(int), 0, w - 1)
            labels[i] = field[np.ix_(iy, ix)]
        labels[:, :4] = 255
        np.save(root / "images.npy", rng.integers(0, 255, (n_tiles, 3, T, T), dtype=np.uint8))
        np.save(root / "labels.npy", labels)
        np.save(root / "cls.npy", np.where(labels == 0, 3, 0).astype(np.uint8))
        np.save(root / "pos.npy", pos)
        (root / "meta.json").write_text(json.dumps(dict(name=name, site=site, left=left, top=top, res=res, n_tiles=n_tiles)))
        (tmp / "ee").mkdir(exist_ok=True)
        for y in SITES[site]["years"]:
            ae = np.concatenate([field[None] * 2 - 1, rng.normal(0, 0.1, (63, h, w))]).astype(np.float16)
            np.savez(tmp / "ee" / f"{name}_ae{y}.npz", x=ae, n=np.ones((h, w)), x0=x0, y1=y1, cell=10, crs="x")
            s2 = np.clip(0.1 + 0.3 * field[None] + rng.normal(0, 0.01, (10, h, w)), 0, 1).astype(np.float16)
            np.savez(tmp / "ee" / f"{name}_s2_{y}.npz", x=s2, n=np.ones((h, w)), x0=x0, y1=y1, cell=10, crs="x")
        chunks.append(dict(name=name, site=site, bounds=(left, top - 100, left + 100, top)))
    (tmp / "chunks.json").write_text(json.dumps(chunks))
    return chunks


def test_helpers():
    assert site_of(-77.2, SITES) == "east" and site_of(-112.0, SITES) == "west"
    assert parent_of("Chunk 3 0-1") == "3"
    m = counts_to_metrics(6, 2, 2, 10)
    assert m["mangrove_iou"] == pytest.approx(0.6) and m["precision"] == pytest.approx(0.75)
    assert m["balanced_accuracy"] == pytest.approx((0.75 + 10 / 12) / 2)
    ch = [dict(site="a", bounds=(0, 0, 10, 10)), dict(site="a", bounds=(50, 0, 60, 10)), dict(site="a", bounds=(500, 0, 510, 10)),
          dict(site="b", bounds=(0, 0, 10, 10))]
    assert clusters(ch, 100) == [0, 0, 1, 2]
    assert block_sum(np.ones((4, 6)), 2).tolist() == [[4, 4, 4], [4, 4, 4]]
    lab = np.full((70, 140), 255, np.uint8)
    lab[:64, 64:128] = 1
    assert candidate_tiles(lab, 64, 0.1) == [(0, 64)]


def test_grid_and_windows():
    x0, y1, w, h = chunk_grid((1003.0, 2001.0, 1098.0, 2096.5), 10, 2)
    assert (x0, y1, w, h) == (980, 2120, 14, 14)
    win = s2_windows(SITES["east"])
    assert win["2021"] == ("2021-02-01", "2021-05-01") and win["off"] == ("2022-08-01", "2022-11-01")


def test_bilinear_and_shift():
    r = np.arange(12, dtype=np.float32).reshape(1, 3, 4)          # value = 4 * row + col
    fy, fx = np.array([[0.5]]), np.array([[1.5]])
    assert bilinear(r, fy, fx)[0, 0, 0] == pytest.approx(3.5)
    meta, grid = dict(left=1000.0, top=2000.0, res=0.1), dict(x0=1000.0, y1=2000.0, cell=10.0)
    fy0, fx0 = cell_index(meta, grid, 0, 0, 2)
    assert fx0[0, 0] == pytest.approx(1.6 / 10 - 0.5) and fy0[1, 0] == pytest.approx(4.8 / 10 - 0.5)
    fy1, fx1 = cell_index(meta, grid, 0, 0, 2, shift=(1, 2))
    assert np.allclose(fx1 - fx0, 1) and np.allclose(fy1 - fy0, -2)       # east = +x, north = up = lower row
    assert s2_features(np.full((10, 2, 2), 0.2)).shape == (13, 2, 2)


def test_edge_mask():
    y = torch.zeros(1, 20, 20, dtype=torch.long)
    y[:, :, 10:] = 1
    e = edge_mask(y, 2)
    assert e[0, 5, 8:12].all() and not e[0, 5, 7] and not e[0, 5, 12]


def test_models():
    torch.manual_seed(0)
    x, aux = torch.randn(2, 3, 64, 64), torch.randn(2, 5, 2, 2)
    for mode in ("bottleneck", "film", "early"):
        m = FusionUNet(5, mode, pretrained=False).eval()
        out = m(x, aux)
        assert out.shape == (2, 1, 64, 64)
        if mode != "bottleneck":
            assert torch.allclose(out, m(x, aux * 3 + 1), atol=1e-5), mode  # zero-initialised injection
        else:
            assert not torch.allclose(out, m(x, aux * 3 + 1), atol=1e-5)
        if mode != "early":
            assert torch.allclose(out, m.decode(m.encode(x), aux), atol=1e-6)
    f = Fuse(8, 5, "film")
    torch.nn.init.normal_(f.mlp[2].weight)
    a = torch.randn(1, 5, 2, 2)
    assert torch.allclose(f(torch.ones(1, 8, 2, 2), a), f(torch.ones(1, 8, 2, 2), a.flip(2)), atol=1e-6)   # no position
    y = torch.tensor([[[1, 0], [255, 1]]])
    good, bad = torch.tensor([[[[9., -9.], [0., 9.]]]]), torch.tensor([[[[-9., 9.], [0., -9.]]]])
    assert jaccard_bce(good, y) < 0.01 < jaccard_bce(bad, y)


def test_dataset_variants(tmp_path):
    chunks = make_world(tmp_path)
    names = [c["name"] for c in chunks]
    store = AuxStore(tmp_path, chunks, SITES, ["s2", "ae"], ["flight", -1, 1, "off"])
    assert store.has("Chunk 0", "ae", -1) and not store.has("Chunk 0", "ae", 1) and not store.has("Chunk 2", "s2", -1)
    norm = {i: store.stats(names, i) for i in ("s2", "ae")}
    var = variants_for(["s2", "ae"], [1, 2])
    assert [n for n, _ in var][:4] == ["base", "shuffle", "shuffle:s2", "shuffle:ae"]
    assert sum(n.startswith("shift:ae") for n, _ in var) == 8 and "date:ae:off" not in dict(var) and "date:s2:off" in dict(var)
    ds = Tiles(tmp_path, names, ["s2", "ae"], store, norm, False, variants=[v for _, v in var])
    x, y, aux, cls, i = ds[0]
    assert x.shape == (3, 64, 64) and aux.shape == (len(var), 13 + 64, 2, 2)
    k = [n for n, _ in var].index("shift:ae:2,0")
    assert torch.allclose(aux[k, :13], aux[0, :13]) and not torch.allclose(aux[k, 13:], aux[0, 13:])
    tr = Tiles(tmp_path, names, ["ae"], store, norm, True, crop=32)
    x, y, a = tr[0]
    assert x.shape == (3, 32, 32) and x.dtype == torch.uint8 and y.shape == (32, 32) and a.shape == (64, 1, 1)
    assert finish(x[None], True).shape == (1, 3, 32, 32) and finish(x[None], False).dtype == torch.float32
    assert Tiles(tmp_path, names, [], store, {}, True, crop=32)[0][2].shape == (0, 1, 1)
    assert len(Tiles(tmp_path, names, [], store, {}, False, max_per_chunk=2)) == 8


def test_splits():
    chunks = [dict(name=f"c{i}", site=s) for i, s in enumerate(["east", "east", "west", "west"])]
    sp = make_splits(chunks, dict(sites=SITES, within_holdout=dict(east=["c1"], west=["c3"])))
    assert sp["loso_east"] == (["c2", "c3"], ["c0", "c1"]) and sp["within"] == (["c0", "c2"], ["c1", "c3"])
    for tr, te in sp.values():
        assert not set(tr) & set(te)


def test_train_end_to_end(tmp_path):
    """The label is readable only from the satellite input: the fused arm must beat drone-only, and
    shuffling or shifting that input at evaluation must hurt."""
    from fusion import train
    make_world(tmp_path, n_tiles=24)
    cfg = dict(data_dir=str(tmp_path), results_dir=str(tmp_path / "results"), sites=SITES, tile=64, crop=64,
               eval_tiles_per_chunk=24, edge_px=2, arms=dict(drone=[], drone_ae=["ae"]), fusion="bottleneck",
               pretrained=False, epochs=4, crops_per_epoch=480, batch=8, lr=1e-3, weight_decay=0.0, workers=0,
               shift_px=[1, 2], within_holdout=dict(east=["Chunk 1"], west=["Chunk 3"]))
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    iou = {}
    for arm in ("drone", "drone_ae"):
        train.main(["--config", str(tmp_path / "cfg.yaml"), "--split", "within", "--arm", arm, "--no-wandb"])
        name = f"resnet18_{arm}{'_bottleneck' if arm != 'drone' else ''}_within_s0"
        r = json.loads((tmp_path / "results" / "runs" / f"{name}.json").read_text())
        assert set(r["test_chunks"]) == {"Chunk 1", "Chunk 3"} and not set(r["train_chunks"]) & set(r["test_chunks"])
        iou[arm] = {v: d["mangrove_iou"] for v, d in r["sites"]["overall"]["variants"].items()}
        assert r["sites"]["east"]["strata"]["edge"]["counts"] != [0, 0, 0, 0]
        if arm == "drone_ae":
            assert r["available"]["east"]["date:ae:-1"] and not r["available"]["west"]["date:ae:-1"]
    assert iou["drone_ae"]["base"] > iou["drone"]["base"] + 0.1
    assert iou["drone_ae"]["shuffle"] < iou["drone_ae"]["base"] - 0.1
    assert iou["drone_ae"]["shift:ae:2,0"] < iou["drone_ae"]["base"]


def test_registration_recovers_a_known_offset():
    from fusion.align import Chunk10, lag_correlation, peak, ridge_r2, surface
    rng = np.random.default_rng(0)
    coarse = rng.random((3, 22, 22))
    F = np.repeat(np.repeat(coarse, 20, 1), 20, 2)[:, :400, :400]           # 1 m world, 20 m patches
    sat = F.reshape(3, 40, 10, 40, 10).mean((2, 4)).astype(np.float32)      # 10 m satellite raster
    A = np.roll(F, (4, -6), (1, 2))            # drone image: fits when moved 6 m east and 4 m north
    agg = dict(rgb=A.astype(np.float32), valid=np.ones((400, 400)), man=np.zeros((400, 400)), non=np.ones((400, 400)),
               left=0.0, top=400.0)
    ch = Chunk10(agg, dict(x0=0.0, y1=400.0, cell=10.0), (40, 40))
    assert ch.at("non").max() == 100 and ch.at("non", 5, 0)[5, 0] == 50      # half of the first column falls outside
    steps = list(range(-20, 21, 2))
    offsets = [(ox, oy) for oy in steps for ox in steps]
    r2, n = surface([ch], [sat], offsets, "brightness")
    p = peak(r2, offsets)
    assert (p["dx_m"], p["dy_m"]) == (6, 4) and p["r2_peak"] > 0.99 > p["r2_zero"] and p["r2_10m_from_peak"] < p["r2_peak"]
    smooth, rough = np.repeat(np.repeat(rng.random((1, 5, 5)), 8, 1), 8, 2), rng.random((1, 40, 40))
    assert lag_correlation([smooth])[1] > 0.7 > 0.2 > abs(lag_correlation([rough])[1])
    assert lag_correlation([smooth, smooth + 5], within=True)[1] == pytest.approx(lag_correlation([smooth], within=True)[1])
    assert lag_correlation([smooth, smooth + 5])[1] > 0.95
    X = rng.normal(size=(200, 3))
    assert ridge_r2(X, X[:, :1] * 2 + 1, 1e-6)[0] > 0.999


def test_noref_helpers():
    from fusion.noref import design, shifted, variants
    r = np.arange(12, dtype=np.float32).reshape(1, 3, 4)
    assert shifted(r, 1, 0)[0, 0].tolist() == [1, 2, 3, 3]                   # read one pixel east
    assert shifted(r, 0, 1)[0, :, 0].tolist() == [0, 0, 4]                   # read one pixel north (row above)
    tab = dict(rasters={("ae", "flight"): r, ("s2", "flight"): r * 2, ("s2", "off"): r * 3}, keep=np.ones((3, 4), bool))
    assert design(tab, ["s2", "ae"]).shape == (12, 2)
    assert design(tab, ["ae"], {"ae": (-1, (0, 0))}) is None
    v = dict(variants(["s2", "ae"], [1, 2]))
    assert v["date:off"] == {"s2": ("off", (0, 0))} and v["shift:-2,0"]["ae"] == ("flight", (-2, 0)) and len(v) == 1 + 8 + 5
    assert design(tab, ["s2"], v["date:off"])[5, 0] == 15


def test_cost_counter():
    from fusion.bench import count_macs
    m = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3, padding=1, bias=False), torch.nn.Flatten(), torch.nn.Linear(4 * 8 * 8, 2))
    assert count_macs(m, torch.zeros(1, 3, 8, 8)) == 4 * 8 * 8 * 3 * 9 + 2 * 4 * 8 * 8
    a = count_macs(FusionUNet(0, pretrained=False), torch.zeros(1, 3, 64, 64), torch.zeros(1, 0, 2, 2))
    e = count_macs(FusionUNet(64, "early", pretrained=False), torch.zeros(1, 3, 64, 64), torch.zeros(1, 64, 2, 2))
    f = count_macs(FusionUNet(64, "film", pretrained=False), torch.zeros(1, 3, 64, 64), torch.zeros(1, 64, 2, 2))
    assert e > 1.3 * a and a < f < 1.001 * a


def test_report_helpers():
    import pandas as pd
    from fusion.report import kind_of, paired, sensitivity
    assert kind_of("shift:ae:-2,0") == ("ae", "shift 2 px") and kind_of("date:s2:off") == ("s2", "off season")
    assert kind_of("date:-1") == ("all", "year -1") and kind_of("shuffle") == ("all", "shuffled") and kind_of("shuffle:s2") == ("s2", "shuffled")
    rows = []
    for seed, (b, good, noisy) in enumerate([(0.50, 0.60, 0.52), (0.52, 0.61, 0.50), (0.48, 0.59, 0.49)]):
        for f, v in (("drone", b), ("drone_ae:bottleneck", good), ("drone_s2:bottleneck", noisy)):
            rows.append(dict(arch="resnet18", split="loso_x", site="x", features=f, seed=seed, mangrove_iou=v))
    p = paired(pd.DataFrame(rows), "mangrove_iou", ["arch", "split", "site"]).set_index("features")
    assert p.loc["drone_ae:bottleneck", "clear"] and not p.loc["drone_s2:bottleneck", "clear"] and not p.loc["drone", "clear"]
    assert p.loc["drone_ae:bottleneck", "diff_mean"] == pytest.approx(0.10)
    var = pd.DataFrame([dict(arch="resnet18", features="drone_ae:bottleneck", split="loso_x", site="x", seed=0, variant=v, mangrove_iou=i)
                        for v, i in (("base", 0.6), ("shift:ae:1,0", 0.58), ("shift:ae:-1,0", 0.56), ("date:ae:1", 0.59))])
    s = sensitivity(var, None).set_index("kind")
    assert s.loc["shift 1 px", "drop_mean"] == pytest.approx(0.03) and s.loc["year +1", "drop_mean"] == pytest.approx(0.01)


def test_train8_end_to_end(tmp_path):
    """8-class path: class 0 / class 3 follow the satellite field, so the fused arm must win and the
    mean-input variant must fall back towards the drone-only score."""
    from fusion import train8
    from fusion.model import multiclass_loss
    chunks = make_world(tmp_path, n_tiles=24)
    (tmp_path / "chunks8.json").write_text(json.dumps(chunks))
    for c in chunks:
        src, dst = tmp_path / "tiles" / c["name"], tmp_path / "tiles8" / c["name"]
        dst.mkdir(parents=True)
        lab = np.load(src / "labels.npy")
        lab8 = np.where(lab == 1, 0, np.where(lab == 0, 3, 255)).astype(np.uint8)
        np.save(dst / "labels.npy", lab8)
        for f in ("images.npy", "cls.npy", "pos.npy"):
            np.save(dst / f, np.load(src / f))
        meta = json.loads((src / "meta.json").read_text())
        meta["tile_class_px"] = np.bincount(lab8[lab8 != 255], minlength=8).tolist()
        (dst / "meta.json").write_text(json.dumps(meta))
    cfg = dict(data_dir=str(tmp_path), results_dir=str(tmp_path / "results"), sites=SITES, tile=64, crop=64,
               arms=dict(drone=[], drone_ae=["ae"]), fusion="bottleneck", pretrained=False, epochs=4, crops_per_epoch=480,
               batch=8, lr=1e-3, weight_decay=0.0, workers=0, shift_px=[1], splits8=dict(x=dict(test=["Chunk 1", "Chunk 3"])))
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    miou = {}
    for arm in ("drone", "drone_ae"):
        train8.main(["--config", str(tmp_path / "cfg.yaml"), "--split", "x", "--arm", arm, "--no-wandb"])
        r = json.loads(next((tmp_path / "results" / "runs8").glob(f"*{arm}_*x_s0.json")).read_text())
        cm = sum(np.array(c) for c in r["confusion"].values())
        assert cm.shape[1:] == (8, 8) and cm[0].sum() > 0 and cm[0][[1, 2, 4, 5, 6, 7]].sum() == 0
        miou[arm] = {v: np.nanmean(train8.iou_from(cm[k], 1)) for k, v in enumerate(r["variants"])}
    assert miou["drone_ae"]["base"] > miou["drone"]["base"] + 0.1
    assert miou["drone_ae"]["mean"] < miou["drone_ae"]["base"] - 0.1 and miou["drone_ae"]["shuffle"] < miou["drone_ae"]["base"] - 0.1
    y = torch.tensor([[[0, 3], [255, 3]]])
    good = torch.full((1, 8, 2, 2), -9.0)
    good[0, 0, 0, 0] = good[0, 3, 0, 1] = good[0, 3, 1, 1] = 9.0
    assert multiclass_loss(good, y) < 0.01 < multiclass_loss(-good, y)
    assert np.isnan(train8.iou_from(np.diag([5, 0, 3, 0, 0, 0, 0, 0]), 1)[1])


def test_queue_stages():
    from types import SimpleNamespace
    from fusion.queue import stage
    cfg = dict(seeds=[0, 1, 2], arms=dict(drone=[], drone_s2=["s2"], drone_ae=["ae"], drone_both=["s2", "ae"]),
               splits8=dict(a={}, b={}))
    a = SimpleNamespace(arm="drone_ae", fusion="bottleneck", splits=["loso_la_paz"])
    assert len(stage("main", cfg, a)) == 4 * 3 * 4 + 4 * 3 and len(stage("designs", cfg, a)) == 2 * 4 * 3 * 2
    assert len(stage("eight", cfg, a)) == 2 * 3 * 4 and all(r[0] == "@train8" for r in stage("eight", cfg, a))
    h = stage("headline", cfg, a)
    assert len(h) == 6 and sum("--fusion" in r for r in h) == 3 and all("segformer" in r for r in h)
    assert all("--fusion-lr-mult" in r for r in stage("headline_fuselr", cfg, a))


def test_segformer_multi_injection_and_round2_stages():
    pytest.importorskip("transformers")
    from types import SimpleNamespace
    from fusion.model import FusionSegFormer
    from fusion.queue import stage
    torch.manual_seed(0)
    m = FusionSegFormer(5, "multi", pretrained=False).eval()
    x, a = torch.randn(1, 3, 64, 64), torch.randn(1, 5, 2, 2)
    out = m(x, a)
    assert out.shape == (1, 1, 64, 64) and len(m.fuse) == 4
    assert torch.allclose(out, m.decode(m.encode(x), a), atol=1e-5) and not torch.allclose(out, m(x, -a), atol=1e-4)
    cfg = dict(seeds=[0, 1, 2], arms={}, splits8={})
    ns = SimpleNamespace(arm="drone_ae", fusion="bottleneck", splits=None)
    d = stage("dropout", cfg, ns)
    assert len(d) == 18 and {r[r.index("--aux-dropout") + 1] for r in d} == {"0.3", "0.5"} and not any("within" in r for r in d)
    assert len(stage("headline_multi", cfg, ns)) == 9


def test_posthoc_rules_and_cells():
    from fusion.posthoc import cell_of, combine
    iy, ix = cell_of(dict(left=1000.0, top=2000.0, res=0.1), dict(x0=990.0, y1=2010.0, cell=10.0), 0, 0, 512)
    assert ix[0] == 1 and ix[-1] == 6 and iy[0] == 1 and iy[99] == 1 and iy[100] == 2
    zd, zs = torch.tensor([2.0, -1.0, -3.0]), torch.tensor([-1.0, 2.0, 1.0])
    p = combine(zd, zs, (1.0, 0.0, 0.5))
    assert p["drone"].tolist() == [True, False, False] and p["satellite"].tolist() == [False, True, True]
    assert p["product"].tolist() == [True, True, False] and p["fitted"].tolist() == [True, False, False]


def test_hicks_baseline(tmp_path):
    """Tile labels, tile scoring, the late (per-pixel hybrid) fusion mode and the tile classifier end to end."""
    pytest.importorskip("transformers")
    from types import SimpleNamespace
    from fusion import hybrid_tile
    from fusion.hybrid_tile import subtile_stats, tile_labels
    from fusion.model import HybridTile
    from fusion.queue import stage
    from fusion.tilescore import tile_counts
    lab = np.full((1, 512, 512), 255, np.uint8)
    lab[0, :100, :100] = 1                    # pure mangrove
    lab[0, :100, 100:200] = 0                 # pure other
    lab[0, :100, 200:300] = 0
    lab[0, :60, 200:300] = 1                  # mixed, 60% mangrove
    lab[0, :40, 300:400] = 1                  # 40% labelled: no label under either rule
    n_lab, n_man = subtile_stats(lab, 100)
    pure, major = tile_labels(n_lab, n_man, 100)
    assert pure[0, 0, :4].tolist() == [1, 0, -1, -1] and major[0, 0, :4].tolist() == [1, 0, 1, -1] and pure[0, 1, 0] == -1
    y = torch.from_numpy(lab).long()
    c = tile_counts(y == 1, y, 100)           # a perfect pixel map
    assert c[0].tolist() == [1, 0, 0, 1] and c[1].tolist() == [2, 0, 0, 1] and c[2, 1] == 0 and c[2, 2] == 0
    m = FusionUNet(5, "late", pretrained=False).eval()
    x, a = torch.randn(1, 3, 64, 64), torch.randn(1, 5, 2, 2)
    assert torch.allclose(m(x, a), m.decode(m.encode(x), a), atol=1e-6) and not torch.allclose(m(x, a), m(x, -a), atol=1e-4)
    h = HybridTile(5, pretrained=False).eval()
    assert h(torch.randn(2, 3, 100, 100), torch.randn(2, 5)).shape == (2,)
    assert HybridTile(0, pretrained=False)(torch.randn(2, 3, 100, 100), torch.zeros(2, 0)).shape == (2,)
    cfg = dict(seeds=[0, 1, 2], arms={}, splits8={})
    ns = SimpleNamespace(arm="drone_ae", fusion="bottleneck", splits=None)
    assert len(stage("hicks_pixel", cfg, ns)) == 24 and len(stage("hicks_tile", cfg, ns)) == 36
    # end to end on the synthetic world: the label follows the satellite field, the image is noise.
    # (Sentinel-2 here: all 13 synthetic channels carry the field; with 64 mostly-noise channels and ~50 tiles it overfits.)
    make_world(tmp_path, T=200, n_tiles=12)
    cfg = dict(data_dir=str(tmp_path), results_dir=str(tmp_path / "results"), sites=SITES, eval_tiles_per_chunk=12,
               arms=dict(drone=[], drone_s2=["s2"]), pretrained=False, workers=0, within_holdout=dict(east=["Chunk 1"], west=["Chunk 3"]))
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    iou = {}
    for arm in ("drone", "drone_s2"):
        hybrid_tile.main(["--config", str(tmp_path / "cfg.yaml"), "--split", "within", "--arm", arm, "--no-wandb",
                          "--epochs", "6", "--tiles-per-epoch", "640", "--batch", "16", "--lr", "3e-4"])
        r = json.loads((tmp_path / "results" / "runs_tile" / f"hicks_tile_{arm}_within_s0.json").read_text())
        tot = {v: np.sum([np.array(s[v]["pure"]["counts"]) for s in r["sites"].values() if v in s], 0) for v in ("base", "shuffle", "mean")
               if any(v in s for s in r["sites"].values())}
        iou[arm] = {v: counts_to_metrics(*c)["mangrove_iou"] for v, c in tot.items()}
        assert set(r["sites"]["east"]["base"]) == {"pure", "majority", "pixel"}
    assert set(iou["drone"]) == {"base"} and iou["drone_s2"]["base"] > iou["drone"]["base"] + 0.1
    assert iou["drone_s2"]["shuffle"] < iou["drone_s2"]["base"] - 0.1


def test_temporal_inputs(tmp_path):
    """Round five: explicit years never fall back, multi-year inputs, training-year options, change measures."""
    from fusion.data import COLLECTION_YEARS
    from fusion.queue import stage
    from fusion.temporal import change_maps
    from fusion.train8 import train_tags_for
    from types import SimpleNamespace
    chunks = make_world(tmp_path, T=64, n_tiles=3)
    east = [c for c in chunks if c["site"] == "east"]
    st = AuxStore(tmp_path, east, SITES, ["ae", "s2"], ["flight", "y2021", "y2019", -1, 1])
    n = east[0]["name"]
    assert st.has(n, "ae", "y2021") and st.has(n, "s2", "y2021") and st.has(n, "ae", -1)
    assert not st.has(n, "ae", "y2019") and not st.has(n, "ae", 1)
    ds = Tiles(tmp_path, [n], ["ae"], st, {"ae": st.stats([n], "ae")}, False, variants=[{"ae": ("y2019", (0, 0), False)}])
    with pytest.raises(KeyError):
        ds[0]                                         # an explicit year that is missing is an error, not the flight year
    legacy = Tiles(tmp_path, [n], ["ae"], st, {"ae": st.stats([n], "ae")}, False, variants=[{"ae": (1, (0, 0), False)}])
    assert legacy[0][2].shape == (1, 64, 2, 2)        # old offset tags keep their flagged fallback
    # multi-year AlphaEarth: every collection year present for one chunk
    x = np.load(tmp_path / "ee" / f"{n}_ae2022.npz")
    for y in COLLECTION_YEARS:
        f = tmp_path / "ee" / f"{n}_ae{y}.npz"
        if not f.exists():
            np.savez(f, x=(x["x"].astype(np.float32) + (y - 2022)).astype(np.float16), n=x["n"], x0=x["x0"], y1=x["y1"], cell=10, crs="x")
    st = AuxStore(tmp_path, east[:1], SITES, ["aem", "ae3"], ["flight", "y2017", "y2025"])
    assert st.rasters[(n, "ae3", "flight")].shape[0] == 192 and not st.has(n, "ae3", "y2017") and not st.has(n, "ae3", "y2025")
    mean = st.rasters[(n, "aem", "flight")]
    assert np.allclose(mean, np.mean([np.load(tmp_path / "ee" / f"{n}_ae{y}.npz")["x"].astype(np.float32) for y in COLLECTION_YEARS], 0), atol=1e-3)
    assert np.allclose(st.rasters[(n, "ae3", "flight")][64:128], x["x"].astype(np.float32))
    # training on another year, and year augmentation
    assert train_tags_for("+2") == ([2], 2, "tr+2") and train_tags_for("2025") == (["y2025"], "y2025", "tr2025")
    assert train_tags_for(year_aug="2017-2019") == (["y2017", "y2018", "y2019"], "flight", "yaug2017-2019")
    st = AuxStore(tmp_path, east[:1], SITES, ["ae"], ["y2017", "y2025"])
    tr = Tiles(tmp_path, [n], ["ae"], st, {"ae": st.stats([n], "ae", ["y2017", "y2025"])}, True, crop=32, train_tags=["y2017", "y2025"])
    seen = {round(float(tr.aux(0, 2)[1:].mean() * 0 + tr.aux(0, 2)[0].mean()), 3) for _ in range(30)}
    assert len(seen) == 2                             # crops draw both years
    a = np.random.default_rng(0).random((64, 4, 4))
    cos, z = change_maps(a, a, "ae", np.ones(64))
    assert np.allclose(cos, 0) and np.allclose(z, 0)
    cos, z = change_maps(a, -a, "ae", np.ones(64))
    assert np.allclose(cos, 2)
    cfg = dict(seeds=[0, 1, 2], arms={}, splits8={"a": {}, "b": {}, "c": {}})
    ns = SimpleNamespace(arm="drone_ae", fusion="bottleneck", splits=None)
    assert len(stage("t_offyear", cfg, ns)) == 36 and len(stage("t_multi", cfg, ns)) == 18 and len(stage("t_aug", cfg, ns)) == 18


def test_round_six_stages():
    """Round six: 27 + 18 8-class design runs, 9 binary candidate runs plus their scoring; dropout zeroes the whole stack."""
    import torch
    from types import SimpleNamespace
    from fusion.queue import stage
    cfg = dict(seeds=[0, 1, 2], arms={}, splits8={"a": {}, "b": {}, "c": {}})
    ns = SimpleNamespace(arm="drone_ae", fusion="bottleneck", splits=None)
    assert len(stage("r6_fusion8", cfg, ns)) == 27 and len(stage("r6_fusion8_s2", cfg, ns)) == 18
    cand = stage("r6_candidate", cfg, ns)
    assert len(cand) == 11 and all("drone_ae3" in r and "0.3" in r for r in cand[:9])
    aux = torch.ones(2000, 192, 4, 4)
    keep = torch.rand(aux.shape[0], 1, 1, 1) >= 0.3
    out = aux * keep
    per_crop = out.flatten(1)
    assert bool(((per_crop == 0).all(1) | (per_crop == 1).all(1)).all())   # all 192 channels together
    assert 0.25 < float((per_crop == 0).all(1).float().mean()) < 0.35


def test_round_seven_stages_and_report(tmp_path):
    """Round seven: 27 dropout-0.3 runs (late, FiLM, bottleneck) seed by seed, 9 late 0.5 runs; the report pairs each
    dropout model with drone only and with the same design without dropout."""
    from types import SimpleNamespace
    from fusion.queue import stage
    from fusion.report_r6 import versus
    from fusion.report_r7 import against_nodrop, load, summary
    cfg = dict(seeds=[0, 1, 2], arms={}, splits8={"a": {}, "b": {}, "c": {}})
    ns = SimpleNamespace(arm="drone_ae", fusion="bottleneck", splits=None)
    r7, r5 = stage("r7_dropout8", cfg, ns), stage("r7_late05", cfg, ns)
    assert len(r7) == 27 and len(r5) == 9 and all("runs8_r7" in r and "--aux-dropout" in r for r in r7 + r5)
    assert [r[r.index("--seed") + 1] for r in r7[:9]] == ["0"] * 9      # seed-major
    assert {r[r.index("--fusion") + 1] for r in r7} == {"late", "film", "bottleneck"} and all("0.5" in r for r in r5)
    early = stage("r7_early", cfg, ns)
    assert len(early) == 9 and all("early" in r and "0.3" in r and "runs8_r7" in r for r in early)

    def run(sub, arm, fusion, p, seed, acc_present, acc_missing):
        cm = lambda acc: (np.eye(8) * acc + (1 - acc) / 7 * (1 - np.eye(8))) * 1e6
        variants = ["base"] if arm == "drone" else ["base", "mean"]
        conf = np.stack([cm(acc_present)] + ([cm(acc_missing)] if arm != "drone" else []))
        d = tmp_path / sub
        d.mkdir(exist_ok=True)
        (d / f"{arm}_{fusion}_{p}_{seed}.json").write_text(json.dumps(dict(
            arm=arm, inputs=[] if arm == "drone" else ["ae"], fusion=fusion, split="a", seed=seed, aux_dropout=p,
            shuffle_train=False, train_tags=["flight"], variants=variants, confusion={"x": conf.tolist()})))

    for s in range(3):
        run("runs8", "drone", "none", 0.0, s, 0.60 + 0.001 * s, None)
        run("runs8_r6", "drone_ae", "late", 0.0, s, 0.80 + 0.001 * s, 0.40)
        run("runs8_r7", "drone_ae", "late", 0.3, s, 0.70 + 0.001 * s, 0.60 + 0.002 * s)
    df = load(tmp_path, 1)
    assert set(df.design) == {"drone only", "late"} and set(df.dropout) == {0.0, 0.3}
    base = df.design.eq("drone only") & df.variant.eq("present")
    t = versus(df[~df.design.eq("drone only") | base], ["split", "site", "design", "dropout", "variant", "metric"], base)
    m = t[t.metric == "miou"].set_index(["dropout", "variant"])
    assert m.loc[(0.3, "present"), "vs_drone"] > 0 and bool(m.loc[(0.3, "present"), "vs_drone_clear"])
    assert m.loc[(0.0, "missing"), "vs_drone"] < 0 and bool(m.loc[(0.0, "missing"), "vs_drone_clear"])
    assert not bool(m.loc[(0.3, "missing"), "vs_drone_clear"])        # 0.600-0.604 against 0.600-0.602: within noise
    nd = against_nodrop(df).query("metric == 'miou'").set_index("variant")
    assert nd.loc["present", "minus_nodrop"] < 0 < nd.loc["missing", "minus_nodrop"]
    s = summary(t).set_index(["dropout", "variant"])
    assert 0 < s.loc[(0.3, "present"), "gain_kept_share"] < 1
