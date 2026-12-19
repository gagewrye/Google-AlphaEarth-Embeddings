"""Shared constants and helpers for WP3 (drone-label validation).

Nothing here reads the private drone data; paths to it are always parameters of the scripts.
"""
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parents[1]   # wp/3_drone
DEFAULT_CONFIG = HERE / "config.yaml"

# LABEL_KEY.txt (8-class land cover of the 0.1 m drone chunks). 0 = no data / unlabelled.
DRONE_CLASSES = {1: "mangrove", 2: "other tree", 3: "low vegetation", 4: "water",
                 5: "bare soil / mud", 6: "building", 7: "road / impervious", 8: "car"}
N_DRONE = 9  # values 0..8

# Scored targets: drone classes whose fractional cover is the truth, and the classes of the
# 11-class map (mangrove_embed.CLASS_NAMES, 1-based) that count as a positive prediction.
# The 11-class scheme has no road class: built_up (6) is the only class that can answer for
# buildings, roads or both, so all three are scored against it.
TARGETS = {
    "mangrove":   dict(drone=(1,), model=(1,)),
    "water":      dict(drone=(4,), model=(4,)),      # permanent water; intertidal masked out
    "building":   dict(drone=(6,), model=(6,)),
    "road":       dict(drone=(7,), model=(6,)),
    "impervious": dict(drone=(6, 7), model=(6,)),    # building + road / impervious
}
THRESHOLDS = (0.3, 0.5, 0.7)

SUMMARY_COLUMNS = ["package", "model", "features", "split", "region", "seed", "n_labels",
                   "metric", "value", "commit", "date", "notes"]


def load_config(path=None):
    with open(path or DEFAULT_CONFIG) as f:
        return yaml.safe_load(f)


def site_of(crs, lon, lat, sites):
    """Site whose CRS and lon/lat box contain the footprint centre, else None."""
    for name, s in sites.items():
        w, so, e, n = s["bbox"]
        if str(crs) == s["crs"] and w <= lon <= e and so <= lat <= n:
            return name
    return None


def binary_metrics(truth, pred):
    """IoU, precision, recall and balanced accuracy of two boolean arrays."""
    t, p = np.asarray(truth, bool).ravel(), np.asarray(pred, bool).ravel()
    tp, fp = int((t & p).sum()), int((~t & p).sum())
    fn, tn = int((t & ~p).sum()), int((~t & ~p).sum())
    nan = float("nan")
    rec = tp / (tp + fn) if tp + fn else nan
    spec = tn / (tn + fp) if tn + fp else nan
    return dict(iou=tp / (tp + fp + fn) if tp + fp + fn else nan,
                precision=tp / (tp + fp) if tp + fp else nan, recall=rec,
                balanced_accuracy=(rec + spec) / 2 if tp + fn and tn + fp else nan,
                n=int(t.size), n_pos=tp + fn, n_pred=tp + fp)
