"""Rescore the segmentation models at Hicks et al.'s granularity: one prediction per 100 px tile.

A U-Net's pixel map is turned into a tile prediction by majority (at least half of the tile's
pixels predicted mangrove) and scored against the same tile labels as hybrid_tile.py:
  pure      tiles at least 90% labelled whose labelled pixels are at least 98% one class (their rule)
  majority  tiles at least 50% labelled, class = majority of labelled pixels
  pixel     the model's own pixel map on the same 500 x 500 px of each tile (0.1 m IoU)
Same test tiles as every other run. Reads checkpoints in data/ckpt; writes results/tile_granularity.csv.

    python -m fusion.tilescore
"""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from .common import IGNORE, counts_to_metrics, load_config
from .data import AuxStore, Tiles, finish
from .hybrid_tile import S
from .model import build
from .report import features_name
from .train import AUX_CH, make_splits

KEEP = [("drone", "none"), ("drone_ae", "bottleneck"), ("drone_s2", "bottleneck"), ("drone_ae", "film"), ("drone_s2", "film"),
        ("drone_ae", "late"), ("drone_s2", "late")]


def tile_counts(pred, y, s=S):
    """Confusion counts [3, 4] (pure, majority, pixel) for pixel predictions pred and labels y, both [B, T, T]."""
    b, t = y.shape[0], y.shape[-1]
    g = t // s
    blk = lambda a: a[:, :g * s, :g * s].reshape(b, g, s, g, s)
    lab, man = blk(y != IGNORE).sum((2, 4)).float(), blk(y == 1).sum((2, 4)).float()
    p = blk(pred).float().mean((2, 4)) >= 0.5
    share, frac = lab / s ** 2, man / lab.clamp_min(1)
    out = []
    for ok, truth in (((share >= 0.9) & ((frac >= 0.98) | (frac <= 0.02)), frac >= 0.5), (share >= 0.5, frac >= 0.5)):
        out.append(torch.stack([(p & truth & ok).sum(), (p & ~truth & ok).sum(), (~p & truth & ok).sum(), (~p & ~truth & ok).sum()]))
    pp, yy = pred[:, :g * s, :g * s], y[:, :g * s, :g * s]
    v, m = yy != IGNORE, yy == 1
    out.append(torch.stack([(pp & m & v).sum(), (pp & ~m & v).sum(), (~pp & m & v).sum(), (~pp & ~m & v).sum()]))
    return torch.stack(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config")
    a = ap.parse_args()
    cfg = load_config(a.config)
    torch.set_num_threads(1)
    data, res = Path(cfg["data_dir"]), Path(cfg["results_dir"])
    chunks = json.loads((data / "chunks.json").read_text())
    by_name = {c["name"]: c for c in chunks}
    splits = make_splits(chunks, cfg)
    device = torch.device("cuda")
    rows, stores = [], {}
    for f in sorted((res / "runs").glob("resnet18_*.json")):
        r = json.loads(f.read_text())
        plain = not (r["shuffle_train"] or r.get("aux_dropout") or r.get("fusion_lr_mult", 1) != 1 or r["config"]["epochs"] != cfg["epochs"])
        ckpt = data / "ckpt" / f"{r['name']}.pt"
        if not plain or (r["arm"], r["fusion"]) not in KEEP or not ckpt.exists():
            continue
        inputs = r["inputs"]
        train_names, test_names = splits[r["split"]]
        key = (r["split"], tuple(inputs))
        if key not in stores:
            st = AuxStore(data, [by_name[n] for n in train_names], cfg["sites"], inputs)
            stores[key] = ({i: st.stats(train_names, i) for i in inputs}, AuxStore(data, [by_name[n] for n in test_names], cfg["sites"], inputs))
        norm, test_store = stores[key]
        ds = Tiles(data, test_names, inputs, test_store, norm, False, max_per_chunk=cfg["eval_tiles_per_chunk"])
        model = build("resnet18", sum(AUX_CH[i] for i in inputs), r["fusion"], False).to(device).eval()
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        cnt = {}
        with torch.no_grad():
            for x, y, aux, _, idx in DataLoader(ds, batch_size=cfg["batch"], num_workers=cfg["workers"], shuffle=False):
                with torch.autocast("cuda"):
                    pred = model(finish(x.to(device), False), aux[:, 0].to(device))[:, 0] > 0
                y = y.to(device).long()
                sites = [ds.site_of(int(i)) for i in idx]
                for s in set(sites):
                    m = torch.tensor([b == s for b in sites], device=device)
                    cnt[s] = cnt.get(s, 0) + tile_counts(pred[m], y[m]).cpu().numpy()
        for s, c in cnt.items():
            for k, rule in enumerate(("pure", "majority", "pixel")):
                m = counts_to_metrics(*c[k])
                rows.append(dict(model="resnet18_unet", features=features_name(r), split=r["split"], site=s, seed=r["seed"], rule=rule,
                                 n=int(c[k].sum()), accuracy=(c[k][0] + c[k][3]) / max(c[k].sum(), 1), **m))
        print(r["name"], {s: round(counts_to_metrics(*c[0])["mangrove_iou"], 4) for s, c in cnt.items()}, flush=True)
        pd.DataFrame(rows).round(5).to_csv(res / "tile_granularity.csv", index=False)


if __name__ == "__main__":
    main()
