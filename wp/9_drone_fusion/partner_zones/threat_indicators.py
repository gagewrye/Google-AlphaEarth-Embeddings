"""Pressure indicators round mangrove from the 8-class zone maps.
usage: python -I threat_indicators.py <dir with Zone_<n>.tif (class index 0..7, 255 no data)> <out.csv>   (refuses to overwrite)
Each map is read at 3 m (mode of each 10 x 10 block). Mangrove = class 0. For each zone: mangrove area, and the make-up of
the land within 30 m and within 100 m of mangrove (outside it): building, road / impervious, bare soil, low vegetation,
other tree, water, as % of that ring. Built-up = building + road + car. Also the share of mangrove that lies within 30 m of
built-up or bare ground (edge exposed to clearing or construction)."""
import csv, sys
from pathlib import Path
import numpy as np, rasterio
from rasterio.enums import Resampling
from scipy import ndimage as ndi
d, out = Path(sys.argv[1]), Path(sys.argv[2]); assert not out.exists(), "refusing to overwrite"
N = ["mangrove", "other tree", "low vegetation", "water", "bare soil / mud", "building", "road / impervious", "car"]; rows = []
for f in sorted(d.glob("Zone_???.tif")):
    with rasterio.open(f) as s:
        a = s.read(1, out_shape=(s.height // 10, s.width // 10), resampling=Resampling.mode); px = abs(s.transform.a) * 10
    ok = a != 255; man = a == 0; ha = px * px / 1e4
    dist = ndi.distance_transform_edt(~man) * px                     # metres to the nearest mangrove pixel
    r = dict(zone=f.stem, valid_ha=round(ok.sum() * ha, 1), mangrove_ha=round(man.sum() * ha, 1), mangrove_pct=round(100 * man.sum() / ok.sum(), 2))
    for R in (30, 100):
        ring = ok & ~man & (dist <= R); n = max(ring.sum(), 1)
        r[f"ring{R}_ha"] = round(ring.sum() * ha, 1)
        for k in (5, 6, 4, 2, 1, 3): r[f"ring{R}_{N[k].split(' /')[0].replace(' ', '_')}_pct"] = round(100 * (a[ring] == k).sum() / n, 2)
        r[f"ring{R}_builtup_pct"] = round(100 * np.isin(a[ring], (5, 6, 7)).sum() / n, 2)
    press = np.isin(a, (4, 5, 6, 7)); dp = ndi.distance_transform_edt(~press) * px
    r["mangrove_within30m_of_builtup_or_bare_pct"] = round(100 * (man & (dp <= 30)).sum() / max(man.sum(), 1), 2)
    rows.append(r); print(r, flush=True)
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
