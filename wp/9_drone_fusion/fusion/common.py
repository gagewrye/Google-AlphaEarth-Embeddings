"""Shared paths, the chunk list and small helpers.

The chunk list follows ml-mangrove's DroneClassification/train_multisite.py (mask_chunks, site_of,
LABEL_FIXES): every chunk folder with one image and a labels.tif, the mask rebuilt by fix_masks.py
when there is one, and the site taken from the chunk's longitude. That repo is read, never changed.
"""
import re
import subprocess
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parents[1]            # wp/9_drone_fusion
IGNORE = 255
COLUMNS = ["package", "model", "features", "split", "region", "seed", "n_labels", "metric", "value",
           "commit", "date", "notes"]


def load_config(path=None):
    cfg = yaml.safe_load(Path(path or HERE / "config.yaml").read_text())
    local = HERE / "config.local.yaml"            # this machine's paths; gitignored
    if local.exists():
        cfg.update(yaml.safe_load(local.read_text()) or {})
    for k in ("data_dir", "results_dir"):
        p = Path(cfg[k])
        cfg[k] = p if p.is_absolute() else HERE / p
    return cfg


def site_of(lon, sites):
    for name, s in sites.items():
        if s["lon"][0] <= lon < s["lon"][1]:
            return name
    return None


def parent_of(name):
    """'Chunk 3 0-1' -> '3': the flight a chunk was cut from."""
    m = re.match(r"Chunk (\d+)", name)
    return m.group(1) if m else name


def list_chunks(cfg):
    """One dict per usable chunk: name, image, mask, hand (8-class relabel or None), site, bounds, crs."""
    import rasterio
    from rasterio.warp import transform_bounds
    folders = {}
    for d in reversed([Path(p) for p in cfg["drone_dirs"]]):      # first dir wins a name clash
        if d.is_dir():
            folders.update({p.name: p for p in d.iterdir() if p.is_dir()})
    fixes = Path(cfg["label_fixes"])
    rows = []
    for name in sorted(folders):
        f = folders[name]
        images = [t for t in f.glob("*.tif") if not t.name.startswith("labels")]
        if len(images) != 1 or not (f / "labels.tif").exists():
            continue
        fixed = fixes / name / "labels.tif"
        mask = fixed if fixed.exists() else f / "labels.tif"
        with rasterio.open(images[0]) as im, rasterio.open(mask) as lb:
            if im.transform != lb.transform or im.shape != lb.shape:
                continue                                           # as train_multisite.cut_masks
            w, s, e, n = transform_bounds(im.crs, "EPSG:4326", *im.bounds)
            row = dict(name=name, image=str(images[0]), mask=str(mask), fixed=fixed.exists(),
                       crs=im.crs.to_string(), bounds=tuple(im.bounds), res=abs(im.transform.a),
                       shape=im.shape, site=site_of((w + e) / 2, cfg["sites"]))
        hand = next((f / h for h in cfg["hand_labels"] if (f / h).exists()), None)
        row["hand"] = str(hand) if hand else None
        rows.append(row)
    return rows


def list_hand_chunks(cfg):
    """Chunks with a readable hand 8-class relabel on the image grid (config `hand_labels`, first match).

    A folder is looked up in the relabelled directory first. mask = the hand label file."""
    import rasterio
    from rasterio.warp import transform_bounds
    folders = {}
    for d in [Path(p) for p in cfg["drone_dirs"]]:                 # later (relabelled) dir wins
        if d.is_dir():
            folders.update({p.name: p for p in d.iterdir() if p.is_dir()
                            if any((p / h).exists() for h in cfg["hand_labels"])})
    over = cfg.get("hand_overrides") or {}                         # chunk -> label file in the relabelled dir (round eight)
    rel = Path(cfg["drone_dirs"][-1])
    folders.update({n: rel / n for n, h in over.items() if (rel / n / h).exists()})
    rows = []
    for name in sorted(folders):
        f = folders[name]
        hand = f / over[name] if name in over and (f / over[name]).exists() else \
            next(f / h for h in cfg["hand_labels"] if (f / h).exists())
        images = [t for t in f.glob("*.tif") if "labels" not in t.name and t != hand]
        if len(images) != 1:
            continue
        try:
            with rasterio.open(images[0]) as im, rasterio.open(hand) as lb:
                if im.transform != lb.transform or im.shape != lb.shape:
                    continue
                w, s, e, n = transform_bounds(im.crs, "EPSG:4326", *im.bounds)
                rows.append(dict(name=name, image=str(images[0]), mask=str(hand), hand=str(hand), fixed=False, lut="hand",
                                 crs=im.crs.to_string(), bounds=tuple(im.bounds), res=abs(im.transform.a),
                                 shape=im.shape, site=site_of((w + e) / 2, cfg["sites"])))
        except rasterio.errors.RasterioIOError:
            continue
    return rows


def clusters(chunks, gap_m=100.0):
    """Label chunks of one site by spatial cluster: footprints closer than gap_m share a cluster."""
    n = len(chunks)
    lab = list(range(n))

    def find(i):
        while lab[i] != i:
            lab[i] = lab[lab[i]]
            i = lab[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if chunks[i]["site"] != chunks[j]["site"]:
                continue
            a, b = chunks[i]["bounds"], chunks[j]["bounds"]
            dx = max(a[0] - b[2], b[0] - a[2], 0)
            dy = max(a[1] - b[3], b[1] - a[3], 0)
            if np.hypot(dx, dy) < gap_m:
                lab[find(i)] = find(j)
    roots = sorted({find(i) for i in range(n)})
    return [roots.index(find(i)) for i in range(n)]


def counts_to_metrics(tp, fp, fn, tn):
    """Mangrove IoU, precision, recall and balanced accuracy from pixel counts."""
    tp, fp, fn, tn = (float(v) for v in (tp, fp, fn, tn))
    rec = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    return dict(mangrove_iou=tp / max(tp + fp + fn, 1), precision=tp / max(tp + fp, 1), recall=rec,
                balanced_accuracy=(rec + spec) / 2)


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=HERE, text=True).strip()
    except Exception:
        return ""
