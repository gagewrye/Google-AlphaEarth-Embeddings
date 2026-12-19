"""Step 1: inventory of the hand-relabelled drone GeoTIFFs.

Checks every single-band 8-bit GeoTIFF under --labels-dir against LABEL_KEY.txt (values 0..8),
records value counts, CRS and resolution, assigns each chunk to a site from its georeferencing
and picks the one label file per chunk that is scored (config `label_priority`).

Writes results/label_inventory.csv (value counts per file; no coordinates, no pixels).

    python -m drone_val.inventory [--labels-dir DIR] [--label-key FILE]
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .common import DRONE_CLASSES, HERE, N_DRONE, load_config, site_of


def parse_key(path):
    """LABEL_KEY.txt -> {value: name}. Lines look like '  1  mangrove     Free text...'."""
    key = {}
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"^\s{1,4}(\d)\s{2,}(.+?)(?:\s{2,}.*)?$", line)
        if m:
            key[int(m.group(1))] = m.group(2).strip()
    return key


def describe(path, sites):
    """Metadata and value counts of one GeoTIFF (dict), or a status row if unreadable."""
    import rasterio
    from rasterio.warp import transform_bounds
    row = dict(bytes=path.stat().st_size)
    if row["bytes"] == 0:
        return dict(row, status="empty file")
    with rasterio.open(path) as ds:
        row.update(bands=ds.count, dtype=ds.dtypes[0], width=ds.width, height=ds.height,
                   res_m=round(abs(ds.transform.a), 6),
                   crs=ds.crs.to_string() if ds.crs else "", nodata=ds.nodata)
        if ds.crs:
            w, s, e, n = transform_bounds(ds.crs, "EPSG:4326", *ds.bounds)
            row["site"] = site_of(row["crs"], (w + e) / 2, (s + n) / 2, sites) or "unknown"
        if ds.count != 1 or ds.dtypes[0] != "uint8":
            return dict(row, status="not single-band 8-bit")
        counts = np.bincount(ds.read(1).ravel(), minlength=256)
        tag = ds.tags().get("GEOAPP_CLASSES")
    for v in range(N_DRONE):
        row[f"n_{v}"] = int(counts[v])
    row["n_other"] = int(counts[N_DRONE:].sum())
    row["other_values"] = " ".join(str(v) for v in np.flatnonzero(counts[N_DRONE:]) + N_DRONE)
    row["matches_key"] = row["n_other"] == 0
    if tag:
        emb = {int(c["value"]): c["name"] for c in json.loads(tag)}
        row["embedded_key_matches"] = emb == DRONE_CLASSES
    row["status"] = "ok"
    return row


def pick(names, priority):
    for p in priority:
        if p in names:
            return p
    return None


def inventory(labels_dir, sites, priority):
    labels_dir = Path(labels_dir)
    rows = []
    for chunk in sorted(p for p in labels_dir.iterdir() if p.is_dir()):
        tifs = sorted(chunk.glob("*.tif"))
        desc = {t.name: describe(t, sites) for t in tifs}
        label_like = [n for n, d in desc.items() if d.get("status") == "ok" and d["matches_key"]]
        chosen = pick(label_like, priority)
        for name, d in desc.items():
            if d.get("status") == "not single-band 8-bit":
                continue  # the drone imagery itself
            rows.append(dict(chunk=chunk.name, file=name, scored=name == chosen, **d))
        if chosen is None:
            rows.append(dict(chunk=chunk.name, file="", scored=False,
                             status="no usable relabel file"))
    df = pd.DataFrame(rows)
    ints = [c for c in df if c.startswith("n_") or c in ("bytes", "bands", "width", "height")]
    df[ints] = df[ints].astype("Int64")
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config")
    ap.add_argument("--labels-dir")
    ap.add_argument("--label-key")
    ap.add_argument("--out")
    a = ap.parse_args()
    cfg = load_config(a.config)
    key = parse_key(a.label_key or cfg["label_key"])
    if key != DRONE_CLASSES:
        raise SystemExit(f"LABEL_KEY.txt does not match the mapping in common.py: {key}")
    print("LABEL_KEY.txt matches common.DRONE_CLASSES:", key)
    df = inventory(a.labels_dir or cfg["labels_dir"], cfg["sites"], cfg["label_priority"])
    out = Path(a.out or HERE / cfg["results_dir"] / "label_inventory.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    cols = ["chunk", "file", "scored", "site", "status", "matches_key"] + \
           [f"n_{v}" for v in range(N_DRONE)] + ["other_values"]
    with pd.option_context("display.width", 250, "display.max_rows", 200):
        print(df[[c for c in cols if c in df]].to_string(index=False))
    bad = df[df.scored & ~df.matches_key.fillna(False).astype(bool)]
    if len(bad):
        raise SystemExit(f"scored files with values outside the key: {list(bad.file)}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
