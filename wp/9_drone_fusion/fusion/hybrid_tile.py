"""Hicks et al. (2020) hybrid CNN as a baseline: a tile classifier, one tile per satellite pixel.

    python -m fusion.hybrid_tile --split loso_la_paz --arm drone_s2 --seed 0

What the paper and thesis do (NeurIPS 2020 CCAI workshop paper, pp. 2-4; Hicks 2023 thesis, pp. 25-26,
46-48): 3 cm drone orthomosaics are cut into 85 x 85 px tiles, the footprint of one 3 m
PlanetScope pixel. Each tile is paired with that pixel's R, G, B, NIR, NDVI and NDWI. A pretrained
EfficientNet-b0 extracts features from the tile, one dense layer takes the satellite pixel, the
two are concatenated into a dense layer and two sigmoid outputs. Tiles holding both classes are
removed; a tile's class is the polygon its centre falls in. RMSprop, binary cross-entropy, 30
epochs, best epoch kept; mean IoU and accuracy over 5-fold cross-validation on the Mexico data.

Here, as close as our data allows:
  tile        100 x 100 px at 0.1 m = the footprint of one 10 m satellite pixel (same 100:1 ratio).
              Tiles are the 5 x 5 grid of each stored 512 px tile; they are not snapped to the
              satellite grid, and the satellite vector is read at the tile centre (bilinear).
  satellite   (a) Sentinel-2: 10 bands + NDVI, NDWI, MNDWI (13 values); (b) AlphaEarth (64 values).
              No PlanetScope (commercial).
  model       EfficientNet-b0 (ImageNet, `google/efficientnet-b0`), dense widths 64 and 128 (not
              given by the authors), one logit instead of two sigmoid outputs.
  training    RMSprop 1e-4, binary cross-entropy, 5 epochs of 24,000 tiles, batch 64, flips, turns
              and colour jitter; the final epoch is scored (no epoch is chosen on held-out data).
              Trained, as theirs, on pure tiles only.
  splits      ours (site held out; clusters of chunks held out), seeds 0-2: not random 5-fold.

Scoring, per site and variant (base, shuffle, mean):
  pure        their granularity and rule: tiles at least 90% labelled whose labelled pixels are at
              least 98% one class; tile IoU / accuracy
  majority    every tile at least 50% labelled, class = majority of its labelled pixels
  pixel       the tile prediction painted onto its 0.1 m pixels, scored against the pixel labels

Writes results/runs_tile/<name>.json; W&B scalars only.
"""
import argparse
import json
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .common import IGNORE, counts_to_metrics, git_commit, load_config
from .data import AuxStore, Tiles, bilinear, finish
from .model import HybridTile
from .train import AUX_CH, make_splits, seed_worker

S = 100                 # px per tile side: one 10 m satellite pixel at 0.1 m
VARIANTS = ["base", "shuffle", "mean"]


def subtile_stats(labels, s=S):
    """Per sub-tile of each tile: labelled pixels and mangrove pixels. labels [N, T, T] -> two [N, g, g] arrays."""
    n, t = labels.shape[0], labels.shape[-1]
    g = t // s
    lab = labels[:, :g * s, :g * s].reshape(n, g, s, g, s)
    return (lab != IGNORE).sum((2, 4)), (lab == 1).sum((2, 4))


def tile_labels(n_lab, n_man, s=S):
    """(pure label, majority label): 1 / 0, or -1 when the rule does not give the tile a label."""
    share = n_lab / s ** 2
    frac = n_man / np.maximum(n_lab, 1)
    pure = np.where((share >= 0.9) & (frac >= 0.98), 1, np.where((share >= 0.9) & (frac <= 0.02), 0, -1))
    major = np.where(share >= 0.5, (frac >= 0.5).astype(int), -1)
    return pure, major


class SubTiles(Dataset):
    """The 100 px tiles of a Tiles dataset. Items: image uint8, satellite vectors [V, C], and the index."""

    def __init__(self, tiles, train):
        self.t, self.train = tiles, train
        rows = []
        for c in tiles.roots:
            cache = tiles.roots[c] / f"sub{S}.npz"            # sub-tile label counts, computed once per chunk
            if not cache.exists():
                n_lab, n_man = subtile_stats(np.load(tiles.roots[c] / "labels.npy"))
                np.savez(cache, n_lab=n_lab, n_man=n_man)
            z = np.load(cache)
            n_lab, n_man = z["n_lab"], z["n_man"]
            keep = {i for cc, i in tiles.index if cc == c}
            for i in sorted(keep):
                for sy in range(n_lab.shape[1]):
                    for sx in range(n_lab.shape[2]):
                        if n_lab[i, sy, sx]:
                            rows.append((c, i, sy, sx, n_lab[i, sy, sx], n_man[i, sy, sx]))
        self.chunk = [r[0] for r in rows]
        self.rows = np.array([r[1:] for r in rows], np.int64)
        self.pure, self.major = tile_labels(self.rows[:, 3], self.rows[:, 4])
        self.site = np.array([tiles.meta[c]["site"] for c in self.chunk])
        self.use = np.flatnonzero(self.pure >= 0) if train else np.arange(len(rows))
        self.perm = np.random.default_rng(1).permutation(len(self.use))

    def __len__(self):
        return len(self.use)

    def sat(self, k):
        """[C] standardised satellite vector at the centre of sub-tile k (bilinear)."""
        t = self.t
        if not t.inputs:
            return np.zeros(0, np.float32)
        c = self.chunk[k]
        i, sy, sx = self.rows[k, :3]
        row, col = t.pos[c][i]
        m, g = t.meta[c], t.store.grid[c]
        x = m["left"] + (col + sx * S + S / 2) * m["res"]
        y = m["top"] - (row + sy * S + S / 2) * m["res"]
        fx, fy = np.array([[(x - g["x0"]) / g["cell"] - 0.5]]), np.array([[(g["y1"] - y) / g["cell"] - 0.5]])
        out = []
        for inp in t.inputs:
            mu, sd = t.norm[inp]
            out.append((bilinear(t.store.rasters[(c, inp, "flight")], fy, fx)[:, 0, 0] - mu) / sd)
        return np.concatenate(out).astype(np.float32)

    def __getitem__(self, j):
        k = self.use[j]
        c = self.chunk[k]
        i, sy, sx = self.rows[k, :3]
        x = np.asarray(self.t._arrays(c)[0][i, :, sy * S:(sy + 1) * S, sx * S:(sx + 1) * S])
        if self.train:
            if np.random.rand() < 0.5:
                x = x[:, :, ::-1]
            if np.random.rand() < 0.5:
                x = x[:, ::-1]
            x = np.rot90(x, np.random.randint(4), (1, 2))
            return torch.from_numpy(np.array(x)), torch.from_numpy(self.sat(k)), int(self.pure[k])
        a = self.sat(k)
        aux = np.stack([a, self.sat(self.use[self.perm[j]]), np.zeros_like(a)])
        return torch.from_numpy(np.array(x)), torch.from_numpy(aux), j


def score(pred, ds):
    """{site: {rule: counts}} for one prediction vector over ds.use (bool, mangrove)."""
    k = ds.use
    out = {}
    for site in np.unique(ds.site[k]):
        m = ds.site[k] == site
        res = {}
        for rule, lab in (("pure", ds.pure[k]), ("majority", ds.major[k])):
            ok = m & (lab >= 0)
            p, g = pred[ok], lab[ok] == 1
            res[rule] = [int((p & g).sum()), int((p & ~g).sum()), int((~p & g).sum()), int((~p & ~g).sum())]
        man, non = ds.rows[k, 4][m], (ds.rows[k, 3] - ds.rows[k, 4])[m]
        p = pred[m]
        res["pixel"] = [int(man[p].sum()), int(non[p].sum()), int(man[~p].sum()), int(non[~p].sum())]
        out[site] = res
    return out


@torch.no_grad()
def predict(model, ds, device, batch=256, workers=4):
    """bool [V, len(ds)]: mangrove prediction per variant."""
    model.eval()
    out = np.zeros((len(VARIANTS), len(ds)), bool)
    for x, aux, j in DataLoader(ds, batch_size=batch, num_workers=workers, shuffle=False):
        with torch.autocast("cuda", enabled=device.type == "cuda"):
            f = model.encode(finish(x.to(device), False))
            for v in range(len(VARIANTS) if model.aux_ch else 1):
                out[v, j.numpy()] = (model.decode(f, aux[:, v].to(device)) > 0).cpu().numpy()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config")
    ap.add_argument("--split", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--tiles-per-epoch", type=int, default=24000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    inputs = cfg["arms"][a.arm]
    name = f"hicks_tile_{a.arm}_{a.split}_s{a.seed}"
    out = Path(cfg["results_dir"]) / "runs_tile" / f"{name}.json"
    if out.exists() and not a.force:
        print(f"{name}: done already")
        return
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = Path(cfg["data_dir"])
    chunks = json.loads((data / "chunks.json").read_text())
    by_name = {c["name"]: c for c in chunks}
    train_names, test_names = make_splits(chunks, cfg)[a.split]
    store = AuxStore(data, [by_name[n] for n in train_names], cfg["sites"], inputs)
    test_store = AuxStore(data, [by_name[n] for n in test_names], cfg["sites"], inputs)
    norm = {i: store.stats([n for n in train_names if store.has(n, i, "flight")], i) for i in inputs}
    train = SubTiles(Tiles(data, train_names, inputs, store, norm, False), True)
    test = SubTiles(Tiles(data, test_names, inputs, test_store, norm, False, max_per_chunk=cfg["eval_tiles_per_chunk"]), False)
    site = train.site[train.use]
    w = np.zeros(len(train))
    for s in np.unique(site):
        w[site == s] = 1 / (site == s).sum()
    workers = cfg["workers"]
    loader = DataLoader(train, batch_size=a.batch, sampler=WeightedRandomSampler(w.tolist(), a.tiles_per_epoch, replacement=True),
                        num_workers=workers, drop_last=True, persistent_workers=workers > 0, worker_init_fn=partial(seed_worker, a.seed))
    model = HybridTile(sum(AUX_CH[i] for i in inputs), cfg.get("pretrained", True)).to(device)
    opt = torch.optim.RMSprop(model.parameters(), lr=a.lr)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    what = {"drone": "drone-only EfficientNet-b0 tile classifier (their baseline)", "drone_s2": "hybrid CNN with Sentinel-2",
            "drone_ae": "hybrid CNN with AlphaEarth"}.get(a.arm, a.arm)
    run = None
    if not a.no_wandb:
        import wandb
        run = wandb.init(project=cfg["wandb_project"], group=cfg["wandb_group"], name=name,
                         notes=f"WP9 baseline after Hicks et al. 2020: {what}; 100 px tiles (one 10 m pixel), RMSprop, BCE; "
                               f"split {a.split}, seed {a.seed}.",
                         config=dict(task="hicks_tile", arm=a.arm, inputs=inputs, split=a.split, seed=a.seed, epochs=a.epochs,
                                     tiles_per_epoch=a.tiles_per_epoch, batch=a.batch, lr=a.lr, n_train_tiles=len(train),
                                     n_test_tiles=len(test), commit=git_commit()))
    print(f"=== {name}: {len(train)} pure training tiles, {len(test)} test tiles", flush=True)
    epoch_s = []
    for ep in range(a.epochs):
        model.train()
        t0, tot = time.time(), 0.0
        for x, aux, y in loader:
            x, aux, y = finish(x.to(device), True), aux.to(device), y.to(device).float()
            with torch.autocast("cuda", enabled=device.type == "cuda"):
                z = model(x, aux)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(z.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += float(loss.detach())
        epoch_s.append(time.time() - t0)
        print(f"{name} epoch {ep + 1}: loss {tot / len(loader):.4f}, {epoch_s[-1]:.0f} s", flush=True)
        if run:
            run.log({"epoch": ep + 1, "train/loss": tot / len(loader), "train/epoch_s": epoch_s[-1]})
    (data / "ckpt_tile").mkdir(exist_ok=True)
    torch.save(model.state_dict(), data / "ckpt_tile" / f"{name}.pt")
    pred = predict(model, test, device, workers=workers)
    variants = VARIANTS if inputs else ["base"]
    res = dict(name=name, arm=a.arm, inputs=inputs, split=a.split, seed=a.seed, train_chunks=train_names, test_chunks=test_names,
               sites={}, epoch_s=epoch_s, n_params=sum(p.numel() for p in model.parameters()), commit=git_commit(),
               date=time.strftime("%Y-%m-%d"), n_train_tiles=len(train), n_test_tiles=len(test))
    flat = {}
    for v, vname in enumerate(variants):
        for st, rules in score(pred[v], test).items():
            for rule, c in rules.items():
                m = counts_to_metrics(*c)
                m["accuracy"] = (c[0] + c[3]) / max(sum(c), 1)
                res["sites"].setdefault(st, {}).setdefault(vname, {})[rule] = dict(counts=c, **m)
                flat[f"test/{st}/{vname}/{rule}/mangrove_iou"] = m["mangrove_iou"]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    for st, r in res["sites"].items():
        b = r["base"]
        print(f"{name} {st}: tile IoU pure {b['pure']['mangrove_iou']:.4f} majority {b['majority']['mangrove_iou']:.4f} "
              f"pixel {b['pixel']['mangrove_iou']:.4f}", flush=True)
    if run:
        run.summary.update(flat)
        run.finish()


if __name__ == "__main__":
    main()
