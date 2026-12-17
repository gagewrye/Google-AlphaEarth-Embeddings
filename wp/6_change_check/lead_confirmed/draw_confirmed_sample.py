"""Lead: is the change report's confirmed multi-year mangrove loss real? Step 1: the sample.

Maps: the shipped model (models/change_logreg_k2.pt) run over every temporal chip of this
package's pull, all years, then report.change_maps, i.e. the change report's own rule:
  confirmed loss  mangrove in 2017 and 2018, not mangrove in 2024 and 2025, in a connected patch
                  of at least 0.5 ha (50 px)
  edge loss       the same pixel rule, patch smaller than 0.5 ha
  stable          mangrove in 2017, 2018, 2024 and 2025 (controls)
(The chip footprints of everglades, jamaica, mekong and sundarbans differ from the report's
original pull, so those regions' patches are the rule applied to a new draw of chips.)

Positive controls, independent of any map: on a random set of chips per region, pixels whose
Sentinel-2 NDVI (top of atmosphere, Cloud Score+ masked, two-year median) fell from >= 0.5 in
2017-18 to at least 0.3 lower in 2024-25, with the 3x3 neighbourhood mean falling by >= 0.25.
A labeller who looks should call these changed; the share they call changed is their sensitivity.

Per region: --n-confirmed, --n-edge, --n-stable, --n-positive pixels (shortfalls are left short),
fixed seed, mixed and given random ids. key.csv holds the stratum and maps; sheet.csv only id,
coordinates and the two periods.

usage: python lead_confirmed/draw_confirmed_sample.py   (from wp/6_change_check, PYTHONPATH=<worktree>/src)
"""
import argparse
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pyproj import Transformer
from scipy import ndimage as ndi

from mangrove_embed.deploy import Bundle
from mangrove_embed.report import M, NONE, change_maps
from mangrove_embed.seg.train import load_index

HERE = Path(__file__).resolve().parent
WP = HERE.parent
log = logging.getLogger("confirmed")
STRATA = ("confirmed_loss", "edge_loss", "stable_mangrove", "positive_control")
BEFORE, AFTER = (2017, 2019), (2024, 2026)


def region_classes(bundle, paths):
    """Classifier class per chip, year and pixel -> uint8 [n, T, H, W], NONE where a year has no embedding."""
    out = []
    for p in paths:
        x = np.load(p)["x"]
        T, _, H, W = x.shape
        ok = (np.abs(x.astype(np.float32)).sum(1) > 0).all(0)
        e = torch.from_numpy(x.astype(np.float32)).permute(0, 2, 3, 1).reshape(-1, 64)
        c = bundle.classify(e).argmax(1).astype(np.uint8).reshape(T, H, W)
        c[:, ~ok] = NONE
        out.append(c)
    return np.stack(out)


def positive_mask(nd0, nd1, start=0.5, drop=0.3, hood=0.25):
    """NDVI before / after [H, W] (nan = no clear look) -> pixels with a large, spatially coherent drop."""
    d = nd0 - nd1
    ok = np.isfinite(d)
    m = ndi.uniform_filter(np.where(ok, d, 0.0), 3, mode="nearest")
    return ok & (nd0 >= start) & (d >= drop) & (m >= hood)


def fetch_ndvi(r, px=128):
    """Two-period median NDVI for one chip footprint -> float32 [2, px, px]."""
    import ee

    def med(span):
        col = (ee.ImageCollection("COPERNICUS/S2_HARMONIZED").filterDate(f"{span[0]}-01-01", f"{span[1]}-01-01")
               .linkCollection(ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"), ["cs_cdf"]))
        return col.map(lambda i: i.normalizedDifference(["B8", "B4"]).updateMask(i.select("cs_cdf").gte(0.6))).median()

    img = ee.Image.cat([med(BEFORE).rename("b"), med(AFTER).rename("a")]).unmask(-9).toFloat()
    req = {"expression": img, "fileFormat": "NUMPY_NDARRAY",
           "grid": {"dimensions": {"width": px, "height": px},
                    "affineTransform": {"scaleX": 10, "shearX": 0, "translateX": float(r.x0),
                                        "shearY": 0, "scaleY": -10, "translateY": float(r.y1)}, "crsCode": r.crs}}
    from render_chips import _retry
    arr = _retry(lambda: ee.data.computePixels(req))
    out = np.stack([arr["b"], arr["a"]]).astype(np.float32)
    out[out < -1] = np.nan
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=str(WP.parents[1] / "models/change_logreg_k2.pt"))
    ap.add_argument("--temporal", default=str(WP / "data/temporal"))
    ap.add_argument("--cache", default=str(WP / "data/lead_confirmed"))
    ap.add_argument("--out", default=str(HERE / "results/sample"))
    ap.add_argument("--n-confirmed", type=int, default=16)
    ap.add_argument("--n-edge", type=int, default=5)
    ap.add_argument("--n-stable", type=int, default=5)
    ap.add_argument("--n-positive", type=int, default=4)
    ap.add_argument("--ndvi-chips", type=int, default=30)
    ap.add_argument("--seed", type=int, default=66)
    ap.add_argument("--project", default="intricate-web-334523")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    import sys
    sys.path.insert(0, str(WP))
    import ee
    ee.Initialize(project=a.project)
    torch.set_num_threads(2)
    out, cache = Path(a.out), Path(a.cache)
    out.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    bundle = Bundle.load(a.bundle)
    df = load_index(a.temporal)
    want = dict(confirmed_loss=a.n_confirmed, edge_loss=a.n_edge, stable_mangrove=a.n_stable, positive_control=a.n_positive)
    keys, pop = [], []
    for region, g in df.groupby("region"):
        g = g.reset_index(drop=True)
        f = cache / f"cls_{region}.npz"
        if f.exists():
            cls = np.load(f)["cls"]
        else:
            cls = region_classes(bundle, g.path)
            np.savez_compressed(f, cls=cls)
        cm = change_maps(cls)
        masks = dict(confirmed_loss=cm["loss_conf"], edge_loss=cm["loss"] & ~cm["loss_conf"],
                     stable_mangrove=cm["before"] & cm["after"])
        nf = cache / f"ndvi_{region}.npz"
        if nf.exists():
            z = np.load(nf)
            pick, nd = z["chips"], z["ndvi"]
        else:
            pick = np.sort(rng.choice(len(g), min(a.ndvi_chips, len(g)), replace=False))
            with ThreadPoolExecutor(3) as ex:
                nd = np.stack(list(ex.map(fetch_ndvi, [g.iloc[i] for i in pick])))
            np.savez_compressed(nf, chips=pick, ndvi=nd)
        pos = np.zeros(cls.shape[:1] + cls.shape[2:], bool)
        for k, ci in enumerate(pick):
            pos[ci] = positive_mask(nd[k, 0], nd[k, 1]) & cm["ok"][ci]
        masks["positive_control"] = pos
        # patch size of each loss pixel (connected loss pixels in its chip)
        size = np.zeros(pos.shape, np.int32)
        for i in range(len(cls)):
            lab, n = ndi.label(cm["loss"][i], np.ones((3, 3), bool))
            if n:
                size[i] = np.bincount(lab.ravel())[lab] * (lab > 0)
        yrs = list(range(2017, 2026))
        for s in STRATA:
            idx = np.argwhere(masks[s])
            n = min(want[s], len(idx))
            pop.append(dict(region=region, stratum=s, population_px=len(idx), sample_px=n,
                            chips_with_any=int(masks[s].any((1, 2)).sum())))
            if not n:
                continue
            sel = idx[rng.choice(len(idx), n, replace=False)]
            ch = g.iloc[sel[:, 0]]
            x = ch.x0.values + (sel[:, 2] + 0.5) * 10
            y = ch.y1.values - (sel[:, 1] + 0.5) * 10
            lon, lat = Transformer.from_crs(ch.crs.iloc[0], "EPSG:4326", always_xy=True).transform(x, y)
            c = cls[sel[:, 0], :, sel[:, 1], sel[:, 2]]
            keys.append(pd.DataFrame(dict(
                region=region, chip=ch.chip.values, chip_kind=ch.kind.values, row=sel[:, 1], col=sel[:, 2],
                crs=ch.crs.values, x=x, y=y, lon=lon, lat=lat, stratum=s, weight=len(idx) / n,
                patch_px=size[sel[:, 0], sel[:, 1], sel[:, 2]],
                map_confirmed_loss=cm["loss_conf"][sel[:, 0], sel[:, 1], sel[:, 2]],
                map_loss=cm["loss"][sel[:, 0], sel[:, 1], sel[:, 2]],
                map_stable=(cm["before"] & cm["after"])[sel[:, 0], sel[:, 1], sel[:, 2]],
                mangrove_years=["".join("M" if v == M else "-" for v in row) for row in c],
                class_2025=[bundle.names[v] if v != NONE else "none" for v in c[:, yrs.index(2025)]])))
        log.info("%s: %s", region, {p["stratum"]: (p["population_px"], p["sample_px"]) for p in pop[-4:]})
    key = pd.concat(keys, ignore_index=True)
    key = key.iloc[rng.permutation(len(key))].reset_index(drop=True)
    key.insert(0, "id", [f"cl{i:04d}" for i in range(1, len(key) + 1)])
    key["year_before"], key["year_after"] = BEFORE[0], AFTER[0]
    key["period_before"], key["period_after"] = "2017-2018", "2024-2025"
    key.round(6).to_csv(out / "key.csv", index=False)
    key[["id", "lon", "lat", "crs", "x", "y", "year_before", "year_after", "period_before", "period_after"]].round(6).to_csv(
        out / "sheet.csv", index=False)
    pd.DataFrame(pop).to_csv(out / "strata.csv", index=False)
    print(key.stratum.value_counts().to_string())


if __name__ == "__main__":
    main()
