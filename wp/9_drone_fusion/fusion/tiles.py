"""Step 1: cut the drone chunks into 0.1 m tiles and 1 m aggregates. Everything stays in data/ (gitignored).

Per chunk, in data/tiles/<chunk>/:
  images.npy  uint8 [N, 3, T, T]   RGB at the chunk's own 0.1 m grid (never resampled)
  labels.npy  uint8 [N, T, T]      1 mangrove, 0 not mangrove, 255 unlabelled or no image
  cls.npy     uint8 [N, T, T]      hand 8-class relabel where the chunk has one (0 = none)
  pos.npy     int32 [N, 2]         tile row, col of the upper-left pixel
  meta.json   transform, crs, site, counts
and data/agg/<chunk>.npz: 1 m block statistics of the whole chunk (mean R, G, B, valid share,
mangrove and not-mangrove pixel counts), used for the registration estimate and the 10 m reference.

Tiles are cut without overlap, kept when at least min_labelled of the tile is labelled, and a
fixed random subset of max_tiles_per_chunk is stored (seed 0) so the big Jamaica flights do not
fill the disk. The mask is labels.tif, or fix_masks.py's rebuilt mask when there is one.

With --hand the label is the hand 8-class relabel instead (class index 0..7, 255 unlabelled), for
the chunks that have one, written to data/tiles8/ and listed in data/chunks8.json.

    python -m fusion.tiles [--workers 3] [--hand]
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .common import IGNORE, clusters, list_chunks, list_hand_chunks, load_config

LUT = np.full(256, IGNORE, np.uint8)
LUT[0], LUT[1] = 0, 1
LUT8 = np.full(256, IGNORE, np.uint8)          # hand relabels: 1..8 -> class index 0..7, 0 = unlabelled
LUT8[1:9] = np.arange(8)


def block_sum(a, f):
    """Sum of f x f blocks of a 2-D array whose sides are multiples of f."""
    h, w = a.shape
    return a.reshape(h // f, f, w // f, f).sum((1, 3))


def candidate_tiles(lab, tile, min_labelled):
    """Upper-left corners of the whole tiles with enough labelled pixels."""
    h, w = lab.shape
    out = []
    for y in range(0, h - tile + 1, tile):
        for x in range(0, w - tile + 1, tile):
            if (lab[y:y + tile, x:x + tile] != IGNORE).mean() >= min_labelled:
                out.append((y, x))
    return out


def cut_chunk(job):
    import rasterio
    from rasterio.windows import Window
    c, cfg = job
    eight = c.get("lut") == "hand"
    out = Path(cfg["data_dir"]) / ("tiles8" if eight else "tiles") / c["name"]
    agg_path = Path(cfg["data_dir"]) / ("agg8" if eight else "agg") / f"{c['name']}.npz"
    if (out / "meta.json").exists() and agg_path.exists():
        return c["name"], "cached"
    T, f = cfg["tile"], int(round(1.0 / c["res"]))             # f px per metre
    with rasterio.open(c["image"]) as im, rasterio.open(c["mask"]) as lb:
        h, w = im.shape
        lab = (LUT8 if eight else LUT)[lb.read(1)]
        alpha0 = np.zeros((h, w), bool)
        H1, W1 = h // f, w // f
        rgb1 = np.zeros((3, H1, W1), np.float32)
        strip = f * 256
        for y in range(0, h, strip):
            band = im.read(window=Window(0, y, w, min(strip, h - y)))
            nod = (band[3] == 0) if im.count >= 4 else (band[:3].max(0) == 0)
            alpha0[y:y + nod.shape[0]] = nod
            hh = min(nod.shape[0] // f, H1 - y // f)
            if hh > 0:
                for b in range(3):
                    v = np.where(nod, 0, band[b]).astype(np.float32)[:hh * f, :W1 * f]
                    rgb1[b, y // f:y // f + hh] = block_sum(v, f)
            del band
        zero_on_nodata = float((alpha0 & (lab == 0)).sum() / max((lab == 0).sum(), 1))
        lab[alpha0] = IGNORE
        valid1 = block_sum((~alpha0)[:H1 * f, :W1 * f].astype(np.float32), f)
        man1 = block_sum((lab == 1)[:H1 * f, :W1 * f].astype(np.float32), f)
        not1 = block_sum((lab == 0)[:H1 * f, :W1 * f].astype(np.float32), f)
        rgb1 /= np.maximum(valid1, 1)
        cand = candidate_tiles(lab, T, cfg["min_labelled"])
        rng = np.random.default_rng(0)
        if len(cand) > cfg["max_tiles_per_chunk"]:
            keep = sorted(rng.choice(len(cand), cfg["max_tiles_per_chunk"], replace=False))
            cand = [cand[i] for i in keep]
        if not cand:
            return c["name"], "skipped: no tile with enough labelled pixels"
        hand = None
        if c["hand"] and not eight:
            with rasterio.open(c["hand"]) as hd:
                if hd.transform == im.transform and hd.shape == im.shape:
                    hand = hd.read(1)
        out.mkdir(parents=True, exist_ok=True)
        imgs = np.lib.format.open_memmap(out / "images.npy", "w+", np.uint8, (len(cand), 3, T, T))
        labs = np.zeros((len(cand), T, T), np.uint8)
        cls = np.zeros((len(cand), T, T), np.uint8)
        for i, (y, x) in enumerate(cand):
            imgs[i] = im.read([1, 2, 3], window=Window(x, y, T, T))
            labs[i] = lab[y:y + T, x:x + T]
            if hand is not None:
                cls[i] = hand[y:y + T, x:x + T]
        imgs.flush()
        del imgs
        np.save(out / "labels.npy", labs)
        np.save(out / "cls.npy", cls)
        np.save(out / "pos.npy", np.array(cand, np.int32))
        tr = im.transform
        meta = dict(name=c["name"], site=c["site"], crs=c["crs"], res=c["res"], left=tr.c, top=tr.f,
                    shape=[h, w], n_tiles=len(cand), has_hand=hand is not None, fixed_mask=c["fixed"],
                    mangrove_px=int((labs == (0 if eight else 1)).sum()), not_px=int((labs == 0).sum()),
                    class_px=np.bincount(lab[lab != IGNORE], minlength=8)[:8].tolist() if eight else None,
                    tile_class_px=np.bincount(labs[labs != IGNORE], minlength=8)[:8].tolist() if eight else None,
                    label0_on_nodata=zero_on_nodata)
    agg_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(agg_path, rgb=rgb1.astype(np.float16), valid=(valid1 / f ** 2).astype(np.float16),
                        man=man1.astype(np.uint16), non=not1.astype(np.uint16),
                        left=tr.c, top=tr.f, cell=1.0)
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return c["name"], f"{len(cand)} tiles"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--hand", action="store_true", help="the hand 8-class relabels: data/tiles8, labels = class index 0..7")
    a = ap.parse_args()
    cfg = load_config(a.config)
    chunks = list_hand_chunks(cfg) if a.hand else list_chunks(cfg)
    for c, k in zip(chunks, clusters(chunks)):
        c["cluster"] = k
    Path(cfg["data_dir"]).mkdir(parents=True, exist_ok=True)
    (Path(cfg["data_dir"]) / ("chunks8.json" if a.hand else "chunks.json")).write_text(json.dumps(chunks, indent=1))
    chunks.sort(key=lambda c: -c["shape"][0] * c["shape"][1])
    with ProcessPoolExecutor(a.workers) as ex:
        for name, msg in ex.map(cut_chunk, [(c, cfg) for c in chunks]):
            print(f"{name}: {msg}", flush=True)


if __name__ == "__main__":
    main()
