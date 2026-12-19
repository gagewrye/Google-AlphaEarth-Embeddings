"""Step 2 (FLAIR-HUB): cut the selected ROIs into WP9-format tiles. Nothing here is committed.

For every ROI in data_dir/selection.json (one ROI = one WP9 "chunk"; its departement-year = site):

  data_dir/tiles8/<chunk>/images.npy  uint8 [N, 3, 512, 512]  R, G, B of the BD ORTHO patch (never resampled)
                          labels.npy  uint8 [N, 512, 512]     official class index 0..14, 255 ignored
                          cls.npy     uint8 [N, 512, 512]     raw COSIA code 0..18
                          pos.npy     int32 [N, 2]            row, col of the patch's upper-left pixel in the ROI grid
                          meta.json   site, crs, res, left, top (ROI corner), counts, dates, checks
  data_dir/agg/<chunk>.npz           1.6 m block means of R, G, B, NIR over the ROI (NaN where no
                                      patch was read), for the registration check

The RGBI patches are read out of the departement's remote zip by HTTP range requests (one request
per patch); the label zip of the departement (20-60 MB) is downloaded whole into raw_dir/zips.
Each patch is checked: CRS EPSG:2154, 0.2 m pixels, 512 x 512, image origin equal to the metadata
bounds, label grid equal to the image grid. A patch failing a check is dropped and counted.

    python -m pubdrone.flair_tiles [--workers 6] [--domains D004-2021 ...]
"""
import argparse
import json
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .common import IGNORE, load_config
from .hf import RangeFile, download, list_files

AGG = 8          # px per aggregate cell: 1.6 m at 0.2 m


def member(dom, kind, roi, row, col):
    return f"{dom}_{kind}/{roi}/{dom}_{kind}_{roi}_{row}-{col}.tif"


def read_tif(b):
    import rasterio
    from rasterio.io import MemoryFile
    with MemoryFile(b) as m, m.open() as r:
        return r.read(), r.transform, (r.crs.to_epsg() if r.crs else None)


def check_grid(transform, epsg, shape, xmin, ymax, res, tol=1e-3):
    """Reasons a patch grid is not the expected one (empty list = fine)."""
    bad = []
    if epsg != 2154:
        bad.append(f"crs {epsg}")
    if abs(transform.a - res) > 1e-6 or abs(transform.e + res) > 1e-6 or transform.b or transform.d:
        bad.append("pixel size or rotation")
    if tuple(shape) != (512, 512):
        bad.append(f"shape {shape}")
    if abs(transform.c - xmin) > tol or abs(transform.f - ymax) > tol:
        bad.append("origin differs from metadata")
    return bad


def cut_roi(roi, dom, rgbi, lab_zip, cfg):
    out = Path(cfg["data_dir"]) / "tiles8" / roi["name"]
    if (out / "meta.json").exists():
        return roi["name"], "cached"
    res, T = cfg["flair"]["res"], cfg["tile"]
    lut = np.full(256, IGNORE, np.uint8)
    lut[:len(cfg["cosia_to_class"])] = cfg["cosia_to_class"]
    K = len(cfg["classes"])
    x0, y0, x1, y1 = roi["roi_bounds"]
    H, W = int(round((y1 - y0) / res)), int(round((x1 - x0) / res))
    agg = np.full((4, H // AGG, W // AGG), np.nan, np.float32)
    imgs, labs, raw, pos, dropped = [], [], [], [], {}
    for p in roi["patches"]:
        try:
            im, tr, ep = read_tif(rgbi.read(member(dom, "AERIAL_RGBI", roi["roi"], p["row"], p["col"])))
            lb, trl, epl = read_tif(lab_zip.read(member(dom, "AERIAL_LABEL-COSIA", roi["roi"], p["row"], p["col"])))
        except KeyError:
            dropped["missing member"] = dropped.get("missing member", 0) + 1
            continue
        bad = check_grid(tr, ep, im.shape[1:], p["xmin"], p["ymax"], res)
        if not trl.almost_equals(tr, 1e-6) or lb.shape[1:] != im.shape[1:]:
            bad.append("label grid differs from image grid")
        if im.shape[0] != 4:
            bad.append(f"{im.shape[0]} bands")
        if bad:
            for b in bad:
                dropped[b] = dropped.get(b, 0) + 1
            continue
        y = lut[lb[0]]
        if (y != IGNORE).mean() < cfg["min_labelled"]:
            dropped["under min_labelled"] = dropped.get("under min_labelled", 0) + 1
            continue
        r, c = int(round((y1 - p["ymax"]) / res)), int(round((p["xmin"] - x0) / res))
        imgs.append(im[:3])
        labs.append(y)
        raw.append(lb[0])
        pos.append((r, c))
        blk = im.astype(np.float32).reshape(4, T // AGG, AGG, T // AGG, AGG).mean((2, 4))
        agg[:, r // AGG:r // AGG + T // AGG, c // AGG:c // AGG + T // AGG] = blk
    if not imgs:
        return roi["name"], f"no usable patch {dropped}"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "images.npy", np.stack(imgs))
    labs = np.stack(labs)
    np.save(out / "labels.npy", labs)
    np.save(out / "cls.npy", np.stack(raw))
    np.save(out / "pos.npy", np.array(pos, np.int32))
    agg_dir = Path(cfg["data_dir"]) / "agg"
    agg_dir.mkdir(exist_ok=True)
    np.savez_compressed(agg_dir / f"{roi['name']}.npz", rgbn=agg.astype(np.float16), left=x0, top=y1, cell=res * AGG)
    tile_px = np.bincount(labs[labs != IGNORE], minlength=K)[:K]
    meta = dict(name=roi["name"], site=roi["site"], dept=roi["dept"], domain=dom, roi=roi["roi"], crs="EPSG:2154",
                res=res, left=x0, top=y1, shape=[H, W], n_tiles=len(imgs), n_roi_patches=roi["n_roi_patches"],
                year=roi["year"], dates=roi["dates"], split_flairhub=roi["split_flairhub"],
                class_px=tile_px.tolist(), tile_class_px=tile_px.tolist(),
                ignored_px=int((labs == IGNORE).sum()), dropped=dropped)
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return roi["name"], f"{len(imgs)} tiles, dropped {dropped}"


def do_domain(dom, rois, cfg, sizes):
    lab_path = f"data/{dom}_AERIAL_LABEL-COSIA.zip"
    zpath = download(cfg["flair"]["repo"], lab_path, Path(cfg["raw_dir"]) / "zips" / Path(lab_path).name, sizes.get(lab_path))
    rf = RangeFile(cfg["flair"]["repo"], f"data/{dom}_AERIAL_RGBI.zip", sizes.get(f"data/{dom}_AERIAL_RGBI.zip"))
    msgs = []
    with zipfile.ZipFile(zpath) as lz, zipfile.ZipFile(rf) as rz:
        for roi in rois:
            msgs.append(cut_roi(roi, dom, rz, lz, cfg))
    return dom, msgs, rf.bytes_fetched


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--domains", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config)
    data = Path(cfg["data_dir"])
    sel = json.loads((data / "selection.json").read_text())
    sizes = {f["path"]: f["size"] for f in list_files(cfg["flair"]["repo"], Path(cfg["raw_dir"]) / "hf_tree.json")}
    by_dom = {}
    for r in sel:
        if not a.domains or r["domain"] in a.domains:
            by_dom.setdefault(r["domain"], []).append(r)
    t0, fetched = time.time(), 0
    with ThreadPoolExecutor(a.workers or cfg["flair"]["workers"]) as ex:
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
    chunks = []
    for r in sel:
        m = data / "tiles8" / r["name"] / "meta.json"
        if m.exists():
            meta = json.loads(m.read_text())
            x0, y0, x1, y1 = r["roi_bounds"]
            chunks.append(dict(name=r["name"], site=r["site"], dept=r["dept"], crs="EPSG:2154", bounds=[x0, y0, x1, y1],
                               res=cfg["flair"]["res"], shape=meta["shape"], n_tiles=meta["n_tiles"], year=r["year"],
                               split_flairhub=r["split_flairhub"]))
    (data / "chunks8.json").write_text(json.dumps(chunks, indent=1))
    print(f"chunks8.json: {len(chunks)} chunks")


if __name__ == "__main__":
    main()
