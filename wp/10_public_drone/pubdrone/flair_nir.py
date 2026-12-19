"""Add the near-infrared band of the prepared FLAIR-HUB tiles, for the RGBI reference runs. Nothing here is committed.

flair_tiles kept R, G, B only. This re-reads each kept patch from the departement's remote RGBI zip
(HTTP range reads, as flair_tiles) and writes

  data_dir/tiles8/<chunk>/nir.npy   uint8 [N, 1, 512, 512]   band 4 of the BD ORTHO patch, in pos.npy order

Each re-read patch must give back exactly the stored R, G, B (else the chunk fails and nothing is written).

    python -m pubdrone.flair_nir [--workers 3] [--chunks NAME ...]
"""
import argparse
import json
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .common import load_config
from .flair_tiles import member, read_tif
from .hf import RangeFile, list_files


def nir_roi(roi, rz, cfg):
    out = Path(cfg["data_dir"]) / "tiles8" / roi["name"]
    if (out / "nir.npy").exists() or not (out / "meta.json").exists():
        return roi["name"], "cached or not prepared"
    res = cfg["flair"]["res"]
    x0, y0, x1, y1 = roi["roi_bounds"]
    pos = np.load(out / "pos.npy")
    images = np.load(out / "images.npy", mmap_mode="r")
    where = {(int(round((y1 - p["ymax"]) / res)), int(round((p["xmin"] - x0) / res))): p for p in roi["patches"]}
    nir = np.zeros((len(pos), 1, 512, 512), np.uint8)
    for k, (r, c) in enumerate(pos):
        p = where[(int(r), int(c))]
        im, _, _ = read_tif(rz.read(member(roi["domain"], "AERIAL_RGBI", roi["roi"], p["row"], p["col"])))
        if not np.array_equal(im[:3], images[k]):
            raise ValueError(f"{roi['name']} tile {k}: re-read RGB differs from images.npy")
        nir[k, 0] = im[3]
    np.save(out / "nir.npy.part.npy", nir)
    (out / "nir.npy.part.npy").rename(out / "nir.npy")
    return roi["name"], f"{len(pos)} tiles"


def do_domain(dom, rois, cfg, sizes):
    rf = RangeFile(cfg["flair"]["repo"], f"data/{dom}_AERIAL_RGBI.zip", sizes.get(f"data/{dom}_AERIAL_RGBI.zip"))
    with zipfile.ZipFile(rf) as rz:
        msgs = [nir_roi(r, rz, cfg) for r in rois]
    return dom, msgs, rf.bytes_fetched


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--chunks", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config)
    sel = json.loads((Path(cfg["data_dir"]) / "selection.json").read_text())
    sizes = {f["path"]: f["size"] for f in list_files(cfg["flair"]["repo"], Path(cfg["raw_dir"]) / "hf_tree.json")}
    by_dom = {}
    for r in sel:
        if not a.chunks or r["name"] in a.chunks:
            by_dom.setdefault(r["domain"], []).append(r)
    t0, fetched = time.time(), 0
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(do_domain, d, rs, cfg, sizes): d for d, rs in sorted(by_dom.items())}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                dom, msgs, nb = f.result()
                fetched += nb
                for name, m in msgs:
                    print(f"{name}: {m}", flush=True)
            except Exception as e:
                print(f"FAILED {futs[f]}: {str(e)[:300]}", flush=True)
            print(f"[{i}/{len(futs)} domains, {time.time() - t0:.0f} s, {fetched / 1e9:.2f} GB read]", flush=True)


if __name__ == "__main__":
    main()
