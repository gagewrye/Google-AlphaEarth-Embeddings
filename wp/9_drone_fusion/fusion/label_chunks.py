"""Round eight: 8-class pseudo-labels for the drone chunks that have no hand label, from the fused model.

    python -m fusion.label_chunks --split within8_r8 --model drone_ae_bottleneck --tag v4ae [--only "Chunk 10"] [--list]

For every chunk folder of the first `drone_dirs` entry with exactly one image and no hand 8-class relabel
(not in data/chunks8.json), writes next to the earlier pseudo-labels, never over an existing file:

  <chunk>/pseudo_labels/<image stem>_<tag>_8class.tif       1..8 as LABEL_KEY.txt, 0 = no image
  <chunk>/pseudo_labels/<image stem>_<tag>_confidence.tif   100 x the winning class probability, 255 = no image

Seeds 0-2 are averaged as softmax probabilities. The AlphaEarth input is the site's flight-year annual
embedding (data/ee, fetched by fusion.fetch_ee), read at the stride-32 cell centres and standardised with the
training chunks' statistics, exactly as in training; a chunk without an embedding file is skipped and listed.
Outputs are model pseudo-labels, not hand labels. Nothing is written inside the repository.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .common import list_chunks, load_config, site_of
from .data import MEAN, STD, STRIDE, AuxStore, bilinear, cell_index
from .model import build
from .train8 import CLASSES

CORE, MARGIN = 1024, 128
SZ = CORE + 2 * MARGIN
COLOURS = ["#ff00ff", "#008000", "#9acd32", "#1553ae", "#a97101", "#ff0000", "#c0c0c0", "#ffff00"]   # as the v3 pseudo-labels


def all_folders(cfg):
    """{name: (folder, image)} for chunk folders of the first drone dir with exactly one image."""
    out = {}
    for f in sorted(Path(cfg["drone_dirs"][0]).iterdir()):
        if f.is_dir():
            images = [t for t in f.glob("*.tif") if "labels" not in t.name]
            if len(images) == 1:
                out[f.name] = (f, images[0])
    return out


def main():
    import rasterio
    from rasterio.warp import transform_bounds
    from rasterio.windows import Window
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config")
    ap.add_argument("--split", default="within8_r8")
    ap.add_argument("--model", default="drone_ae_bottleneck", help="checkpoint key: drone | drone_ae_<fusion>[_dropX]")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--tag", default="v4ae")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--list", action="store_true", help="print what would be done and stop")
    a = ap.parse_args()
    cfg = load_config(a.config)
    data = Path(cfg["data_dir"])
    chunks8 = json.loads((data / "chunks8.json").read_text())
    by8 = {c["name"]: c for c in chunks8}
    test = list(cfg["splits8"][a.split]["test"])
    train_names = [n for n in cfg["splits8"][a.split].get("train") or by8 if n not in test]
    fused = a.model != "drone"
    fusion = a.model.split("_")[2] if fused else "bottleneck"
    todo = {n: v for n, v in all_folders(cfg).items() if n not in by8 and (not a.only or n in a.only)}
    rows = []
    for name, (folder, image) in todo.items():
        with rasterio.open(image) as im:
            w, s, e, n = transform_bounds(im.crs, "EPSG:4326", *im.bounds)
            rows.append(dict(name=name, folder=folder, image=image, site=site_of((w + e) / 2, cfg["sites"]),
                             left=im.transform.c, top=im.transform.f, res=abs(im.transform.a)))
    if fused:
        store = AuxStore(data, [by8[n] for n in train_names], cfg["sites"], ["ae"], ["flight"])
        m_, s_ = store.stats(train_names, "ae", ["flight"])
    missing = [r["name"] for r in rows if fused and not (data / "ee" / f"{r['name']}_ae{cfg['sites'][r['site']]['year']}.npz").exists()]
    print(f"{len(rows)} chunks without a hand label; no embedding file for: {missing or 'none'}", flush=True)
    if a.list:
        for r in rows:
            print(r["name"], r["site"])
        return
    dev = torch.device("cuda")
    nets = []
    for sd in a.seeds:
        m = build("resnet18", 64 if fused else 0, fusion, False, n_out=len(CLASSES))
        m.load_state_dict(torch.load(data / "ckpt8" / f"resnet18_8class_{a.model}_{a.split}_s{sd}.pt", map_location="cpu"))
        nets.append(m.to(dev).eval().to(memory_format=torch.channels_last))
    mean, std = torch.as_tensor(MEAN, device=dev)[None], torch.as_tensor(STD, device=dev)[None]
    table = json.dumps([{"value": i + 1, "name": n, "colour": c} for i, (n, c) in enumerate(zip(CLASSES, COLOURS))], separators=(",", ":"))
    shares = []
    for r in rows:
        if r["name"] in missing:
            continue
        stem = r["image"].stem
        out_c = r["folder"] / "pseudo_labels" / f"{stem}_{a.tag}_8class.tif"
        out_p = r["folder"] / "pseudo_labels" / f"{stem}_{a.tag}_confidence.tif"
        if out_c.exists() or out_p.exists():
            print(f"{r['name']}: exists, skipped", flush=True)
            continue
        t0 = time.time()
        if fused:
            z = np.load(data / "ee" / f"{r['name']}_ae{cfg['sites'][r['site']]['year']}.npz")
            x = (z["x"].astype(np.float32) - m_[:, None, None]) / s_[:, None, None]
            x[:, np.asarray(z["n"]) == 0] = 0
            grid = dict(x0=float(z["x0"]), y1=float(z["y1"]), cell=float(z["cell"]))
        out_c.parent.mkdir(exist_ok=True)
        tmp_c, tmp_p = out_c.with_suffix(".tmp.tif"), out_p.with_suffix(".tmp.tif")
        count = np.zeros(9, np.int64)
        with rasterio.open(r["image"]) as im:
            H, W = im.shape
            prof = dict(driver="GTiff", width=W, height=H, count=1, dtype="uint8", crs=im.crs, transform=im.transform,
                        tiled=True, blockxsize=256, blockysize=256, compress="deflate", BIGTIFF="IF_SAFER")
            with rasterio.open(tmp_c, "w", nodata=0, **prof) as dc, rasterio.open(tmp_p, "w", nodata=255, **prof) as dp:
                for r0 in range(0, H, CORE):
                    for c0 in range(0, W, CORE):
                        h, w = min(CORE, H - r0), min(CORE, W - c0)
                        win = Window(c0 - MARGIN, r0 - MARGIN, SZ, SZ)
                        img = im.read(window=win, boundless=True, fill_value=0)
                        core = img[:, MARGIN:MARGIN + h, MARGIN:MARGIN + w]
                        valid = (core[3] > 0) if im.count >= 4 else core[:3].any(0)
                        cls = np.zeros((h, w), np.uint8)
                        conf = np.full((h, w), 255, np.uint8)
                        if valid.any():
                            aux = None
                            if fused:
                                fy, fx = cell_index(r, grid, r0 - MARGIN, c0 - MARGIN, SZ // STRIDE)
                                aux = torch.from_numpy(bilinear(x, fy, fx)).to(dev)[None]
                            with torch.no_grad(), torch.autocast("cuda"):
                                xi = torch.from_numpy(img[:3]).to(dev).float()[None] / 255
                                xi = ((xi - mean) / std).contiguous(memory_format=torch.channels_last)
                                p = sum(m(xi, aux).float().softmax(1) for m in nets) / len(nets)
                            pm, pc = p[0, :, MARGIN:MARGIN + h, MARGIN:MARGIN + w].max(0)
                            cls[valid] = (pc.to(torch.uint8).cpu().numpy() + 1)[valid]
                            conf[valid] = (pm * 100).round().clamp(0, 100).to(torch.uint8).cpu().numpy()[valid]
                        dc.write(cls, 1, window=Window(c0, r0, w, h))
                        dp.write(conf, 1, window=Window(c0, r0, w, h))
                        count += np.bincount(cls.ravel(), minlength=9)[:9]
                desc = (f"model pseudo-labels, not hand labels: WP9 round eight, resnet18 U-Net 8 classes, {a.model}, split {a.split}, "
                        f"seeds {a.seeds}" + (f", AlphaEarth annual embedding {cfg['sites'][r['site']]['year']}" if fused else ""))
                dc.update_tags(GEOAPP_CLASSES=table, source=desc)
                dp.update_tags(source=desc + "; 100 x winning class probability")
        tmp_c.replace(out_c)
        tmp_p.replace(out_p)
        tot = max(count[1:].sum(), 1)
        shares.append(dict(chunk=r["name"], site=r["site"], **{n: round(100 * count[i + 1] / tot, 2) for i, n in enumerate(CLASSES)}))
        print(f"{r['name']} ({r['site']}): {time.time() - t0:.0f} s  " + " ".join(f"{100 * count[i + 1] / tot:.1f}" for i in range(8)), flush=True)
    if shares:
        import pandas as pd
        out = data / f"pseudo_{a.tag}_class_shares.csv"          # gitignored data folder
        pd.DataFrame(shares).to_csv(out, index=False)
        print("class shares ->", out)


if __name__ == "__main__":
    main()
