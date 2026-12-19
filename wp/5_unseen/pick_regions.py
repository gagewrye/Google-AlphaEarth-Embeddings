"""
Label statistics for candidate unseen-region boxes, used to choose the WP5 test regions BEFORE
any model is trained or scored (no embeddings or predictions are read here).

For every candidate box: area per label class (ha, counted at 100 m on the same 11-class label
image the pipeline samples: GMW v3 2020 mangrove anywhere in the box, the other classes within
5 km of mangrove), and the great-circle distance from the box centre to the nearest training
box centre in configs/default.yaml.

    python wp/5_unseen/pick_regions.py            # -> wp/5_unseen/results/candidates.csv
"""
import argparse
import math
from pathlib import Path

import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

# [west, south, east, north], setting. Written down before any counts were pulled.
CANDIDATES = {
    # arid coasts
    "qeshm":            ([55.2, 26.5, 56.2, 27.2], "arid: Persian Gulf, Hara forest, Iran"),
    "red_sea_farasan":  ([41.5, 16.5, 42.9, 17.5], "arid: Red Sea, Farasan Islands and Jizan"),
    "nw_australia":     ([114.0, -22.6, 115.3, -21.4], "arid: Exmouth Gulf to Onslow, Pilbara"),
    # far from every training box
    "saloum":           ([-16.9, 13.3, -16.0, 14.2], "far: Saloum and Gambia estuaries, Senegal"),
    "guinea_bissau":    ([-16.5, 11.6, -15.0, 12.4], "far: Guinea-Bissau rias, mangrove rice"),
    "fiji":             ([177.2, -18.3, 178.8, -17.2], "far: Viti Levu, Pacific high island"),
    "colombia_pacific": ([-78.9, 1.6, -77.8, 2.8], "far: Narino, very wet Pacific coast"),
    # a mangrove type or neighbouring land cover not in training
    "guayas":           ([-80.4, -3.4, -79.6, -2.1], "new cover: Gulf of Guayaquil, shrimp ponds, dry forest"),
    "nz_northland":     ([173.2, -36.6, 174.6, -35.0], "new type: temperate Avicennia at its southern limit"),
    "madagascar_west":  ([46.0, -16.3, 47.4, -15.4], "new cover: Mahajamba and Betsiboka, dry forest, red sediment"),
}


def centre(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def haversine_km(a, b):
    """Great-circle distance between two (lon, lat) points."""
    lon1, lat1, lon2, lat2 = map(math.radians, (*a, *b))
    h = (math.sin((lat2 - lat1) / 2) ** 2
         + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2)
    return 2 * 6371.0 * math.asin(math.sqrt(h))


def nearest_training(box, training):
    """(name, km) of the training box whose centre is closest to this box's centre."""
    d = {n: haversine_km(centre(box), centre(b)) for n, b in training.items()}
    n = min(d, key=d.get)
    return n, d[n]


def class_hectares(box, cfg):
    """{class name: ha} for one box, from a frequency histogram of the label image at 100 m."""
    import ee
    from mangrove_embed import CLASS_NAMES
    from mangrove_embed.extract import _with_retry, build_images
    proj, _, labels, _ = build_images(box, cfg)
    hist = labels.reduceRegion(ee.Reducer.frequencyHistogram(), ee.Geometry.Rectangle(box),
                               crs=proj.crs(), scale=100, maxPixels=1e10, tileScale=4)
    h = _with_retry(lambda: hist.getInfo()).get("class") or {}
    return {CLASS_NAMES[int(float(k)) - 1]: round(v) for k, v in h.items()}  # 100 m px = 1 ha


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=str(HERE / "results" / "candidates.csv"))
    a = ap.parse_args()
    import ee
    from mangrove_embed import CLASS_NAMES, config
    cfg = config.load(str(REPO / "configs" / "default.yaml"))
    training = yaml.safe_load(open(REPO / "configs" / "default.yaml"))["regions"]
    ee.Initialize(project=cfg.project)
    rows = []
    for name, (box, setting) in CANDIDATES.items():
        near, km = nearest_training(box, training)
        ha = class_hectares(box, cfg)
        rows.append(dict(candidate=name, setting=setting, bbox=" ".join(map(str, box)),
                         nearest_training=near, nearest_km=round(km),
                         **{f"{c}_ha": ha.get(c, 0) for c in CLASS_NAMES}))
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(df.drop(columns=["setting", "bbox"]).to_string(index=False))
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
