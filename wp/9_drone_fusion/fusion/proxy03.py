"""0.3 m copies of the hand-labelled chunks: the partner-resolution proxy (test chunks) and a 0.3 m drone training set.

    python -m fusion.proxy03 [--chunks all|test] [--split within8_r8]     -> data/proxy03/<chunk>/{image,label}.npy, meta.json

This is a PROXY for the partner mosaics (0.3 m aerial RGB), not a drone result: the same hand-labelled test chunks,
downsampled 3x. Image: mean of each 3 x 3 block of 0.1 m pixels over the pixels with data (a block with fewer than 5 of 9
pixels with data is no data: image 0, label ignore). Label: the class held by at least 5 of the 9 pixels (a strict
majority), otherwise ignore, so mixed boundary blocks are left out of the score. No-data at 0.1 m follows tiles.py
(alpha band 0, or all three bands 0).

predict_proxy() scores a model as the partner mosaics are run (predict_ae.py with --up 1): native 0.3 m pixels,
1024 px windows with a 128 px margin (only the centre is kept), the window filled with 0 outside the chunk, and the
AlphaEarth map sampled at the stride-32 cell centres of the 0.3 m window (9.6 m cells).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .common import IGNORE, load_config
from .data import STRIDE, bilinear, cell_index, finish
from .external import area_down, majority_down
from .tiles import LUT8

F = 3
RES = 0.3
CORE, MARGIN = 1024, 128


def build_chunk(c, out):
    import rasterio
    from rasterio.windows import Window
    if (out / "meta.json").exists():
        return "cached"
    with rasterio.open(c["image"]) as im, rasterio.open(c["mask"]) as lb:
        h, w = im.shape
        H, W = h // F, w // F
        img = np.zeros((3, H, W), np.uint8)
        lab = np.full((H, W), IGNORE, np.uint8)
        strip = F * 512
        for y in range(0, H * F, strip):
            n = min(strip, H * F - y)
            band = im.read(window=Window(0, y, W * F, n))
            nod = (band[3] == 0) if im.count >= 4 else (band[:3].max(0) == 0)
            l8 = LUT8[lb.read(1, window=Window(0, y, W * F, n))]
            l8[nod] = IGNORE
            x, nvalid = area_down(band[:3], F, ~nod)
            yy = majority_down(l8, F, 5)
            bad = nvalid < 5
            x[:, bad], yy[bad] = 0, IGNORE
            img[:, y // F:(y + n) // F], lab[y // F:(y + n) // F] = x, yy
        tr = im.transform
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "image.npy", img)
    np.save(out / "label.npy", lab)
    meta = dict(name=c["name"], site=c["site"], crs=c["crs"], res=RES, left=tr.c, top=tr.f, shape=[H, W],
                class_px=np.bincount(lab[lab != IGNORE], minlength=8)[:8].tolist(),
                note="0.3 m proxy: 3x3 area mean image, strict-majority (5 of 9) label, else ignore")
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return f"{H}x{W}, labelled {(lab != IGNORE).mean():.3f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--chunks", default="all", choices=["all", "test"])
    ap.add_argument("--split", default="within8_r8")
    a = ap.parse_args()
    cfg = load_config()
    data = Path(cfg["data_dir"])
    chunks = json.loads((data / "chunks8.json").read_text())
    test = set(cfg["splits8"][a.split]["test"])
    for c in chunks:
        if a.chunks == "test" and c["name"] not in test:
            continue
        print(c["name"], build_chunk(c, data / "proxy03" / c["name"]), flush=True)


def load(data, name):
    d = Path(data) / "proxy03" / name
    return np.load(d / "image.npy", mmap_mode="r"), np.load(d / "label.npy", mmap_mode="r"), json.loads((d / "meta.json").read_text())


def aux_window(store, norm, inputs, chunk, meta, row, col, n, tag="flight"):
    """[C, n, n] standardised satellite map for the window whose top-left 0.3 m pixel is (row, col)."""
    out = []
    for inp in inputs:
        if tag == "mean":
            out.append(np.zeros((len(norm[inp][0]), n, n), np.float32))
            continue
        fy, fx = cell_index(meta, store.grid[chunk], row, col, n)
        m, s = norm[inp]
        out.append((bilinear(store.rasters[(chunk, inp, "flight")], fy, fx) - m[:, None, None]) / s[:, None, None])
    return np.concatenate(out).astype(np.float32) if out else np.zeros((0, n, n), np.float32)


@torch.no_grad()
def predict_proxy(model, img, meta, chunk, device, store=None, norm=None, inputs=(), variants=("base",)):
    """{variant: uint8 [H, W] class map} for a whole 0.3 m chunk, window by window as on the partner mosaics."""
    model.eval()
    _, H, W = img.shape
    S = CORE + 2 * MARGIN
    n = S // STRIDE
    out = {v: np.zeros((H, W), np.uint8) for v in variants}
    for r0 in range(0, H, CORE):
        for c0 in range(0, W, CORE):
            win = np.zeros((3, S, S), np.uint8)
            ys, xs = r0 - MARGIN, c0 - MARGIN
            y1, x1 = max(ys, 0), max(xs, 0)
            y2, x2 = min(ys + S, H), min(xs + S, W)
            win[:, y1 - ys:y2 - ys, x1 - xs:x2 - xs] = img[:, y1:y2, x1:x2]
            x = finish(torch.from_numpy(win)[None].to(device), False)
            with torch.autocast("cuda", enabled=device.type == "cuda"):
                feats = model.encode(x)
                for v in variants:
                    aux = None
                    if inputs:
                        aux = torch.from_numpy(aux_window(store, norm, inputs, chunk, meta, ys, xs, n,
                                                          "mean" if v == "mean" else "flight"))[None].to(device)
                    p = model.decode(feats, aux).argmax(1)[0].cpu().numpy().astype(np.uint8)
                    h, w = min(CORE, H - r0), min(CORE, W - c0)
                    out[v][r0:r0 + h, c0:c0 + w] = p[MARGIN:MARGIN + h, MARGIN:MARGIN + w]
    return out


if __name__ == "__main__":
    main()
