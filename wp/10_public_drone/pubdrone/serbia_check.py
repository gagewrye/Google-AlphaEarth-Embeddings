"""Second candidate: Serbia UAV land-cover dataset (Zenodo 14062530). Label coverage check, no download
of imagery.

The train / validation polygon shapefiles (train_val_set folder of the record's zip) are read by
range requests into raw folder <out>/shp (flat file names, nothing extracted to archive paths), and
for each site the number of polygons, labelled area and area per class are computed with a minimal
shapefile + dBASE reader (no GIS library is installed in the environment). The orthomosaic of one
site can be read with --ortho <site> to record its CRS, pixel size and footprint.

Writes results/serbia_labels.csv (one row per site and set) and, with --ortho, results/serbia_ortho.csv.

    python -m pubdrone.serbia_check [--fetch] [--ortho Zlot]
"""
import argparse
import os
import struct
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from .common import load_config, new_csv
from .hf import RangeFile

URL = "https://zenodo.org/api/records/14062530/files/Data%20all%20study%20sites.zip/content"


class ZenodoFile(RangeFile):
    def _resolve(self):
        self.url = URL


def ring_area(pts):
    a = 0.0
    for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]):
        a += x0 * y1 - x1 * y0
    return a / 2


def read_shp_areas(path):
    """Area of each polygon record (outer rings minus holes: signed shoelace, clockwise outer = negative)."""
    b = Path(path).read_bytes()
    out, pos = [], 100
    while pos + 8 <= len(b):
        n = struct.unpack(">i", b[pos + 4:pos + 8])[0] * 2
        rec = b[pos + 8:pos + 8 + n]
        pos += 8 + n
        if len(rec) < 44 or struct.unpack("<i", rec[:4])[0] not in (5, 15, 25):
            out.append(0.0)
            continue
        nparts, npts = struct.unpack("<ii", rec[36:44])
        parts = list(struct.unpack(f"<{nparts}i", rec[44:44 + 4 * nparts])) + [npts]
        p0 = 44 + 4 * nparts
        xy = struct.unpack(f"<{2 * npts}d", rec[p0:p0 + 16 * npts])
        pts = list(zip(xy[0::2], xy[1::2]))
        out.append(-sum(ring_area(pts[parts[i]:parts[i + 1]]) for i in range(nparts)))
    return out


def read_dbf(path):
    b = Path(path).read_bytes()
    nrec, hlen, rlen = struct.unpack("<IHH", b[4:12])
    fields, p = [], 32
    while b[p] != 0x0D:
        fields.append((b[p:p + 11].split(b"\0")[0].decode("latin-1"), b[p + 16]))
        p += 32
    rows = []
    for i in range(nrec):
        r = b[hlen + i * rlen: hlen + (i + 1) * rlen]
        o, row = 1, {}
        for name, ln in fields:
            row[name] = r[o:o + ln].decode("latin-1").strip()
            o += ln
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config")
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--ortho", nargs="*", default=[])
    a = ap.parse_args()
    cfg = load_config(a.config)
    root = Path(cfg["raw_dir"]).parent / "serbia"
    shp = root / "shp"
    z = None
    if a.fetch or a.ortho:
        z = zipfile.ZipFile(ZenodoFile(None, None))
    if a.fetch:
        shp.mkdir(parents=True, exist_ok=True)
        for n in z.namelist():
            base = os.path.basename(n)
            if "/train_val_set/" in n and base and ".." not in base:
                (shp / base).write_bytes(z.read(n))
    rows = []
    for f in sorted(shp.glob("*.shp")):
        kind, site = f.stem.split("_", 1)
        areas = read_shp_areas(f)
        recs = read_dbf(f.with_suffix(".dbf"))
        key = next((k for k in (recs[0] if recs else {}) if k.lower() in ("class", "classname", "class_name")),
                   next(iter(recs[0])) if recs else None)
        per = defaultdict(float)
        for r, ar in zip(recs, areas):
            per[r.get(key, "")] += ar
        rows.append(dict(site=site, set=kind, polygons=len(areas), area_m2=round(sum(areas), 1), class_field=key,
                         n_classes=len([k for k, v in per.items() if v > 0]),
                         per_class_m2=";".join(f"{k}:{v:.0f}" for k, v in sorted(per.items()))))
    out = Path(cfg["results_dir"]) / "serbia_labels.csv"
    if out.exists():
        print(f"{out} exists, not rewritten")
    else:
        pd.DataFrame(rows).to_csv(new_csv(out), index=False)
    df = pd.DataFrame(rows)
    print(df.groupby("set")[["polygons", "area_m2"]].agg(["sum", "median", "count"]))
    if a.ortho:
        import rasterio
        from rasterio.io import MemoryFile
        orows = []
        for site in a.ortho:
            name = next(n for n in z.namelist() if n.lower().endswith((".tif", ".tiff")) and site.lower() in n.lower())
            with MemoryFile(z.read(name)) as m, m.open() as r:
                orows.append(dict(site=site, file=os.path.basename(name), crs=str(r.crs), res_x=r.res[0], res_y=r.res[1],
                                  width=r.width, height=r.height, bands=r.count, dtype=r.dtypes[0],
                                  left=r.bounds.left, bottom=r.bounds.bottom, right=r.bounds.right, top=r.bounds.top,
                                  area_ha=round((r.bounds.right - r.bounds.left) * (r.bounds.top - r.bounds.bottom) / 1e4, 2)))
        o2 = Path(cfg["results_dir"]) / "serbia_ortho.csv"
        if not o2.exists():
            pd.DataFrame(orows).to_csv(new_csv(o2), index=False)
        print(pd.DataFrame(orows).to_string(index=False))


if __name__ == "__main__":
    main()
