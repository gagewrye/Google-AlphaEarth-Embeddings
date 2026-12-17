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
