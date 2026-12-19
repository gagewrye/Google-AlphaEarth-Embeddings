"""Paths, config and small helpers shared by the WP10 scripts.

load_config merges two generated files from data_dir when they exist: sites.json (one entry per
departement: flight year, Sentinel-2 windows, years) and splits.json (`splits8`, as WP9's config).
"""
import json
import subprocess
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parents[1]            # wp/10_public_drone
IGNORE = 255


def load_config(path=None):
    cfg = yaml.safe_load(Path(path or HERE / "config.yaml").read_text())
    for k in ("data_dir", "results_dir", "raw_dir"):
        if k in cfg:
            p = Path(cfg[k])
            cfg[k] = p if p.is_absolute() else HERE / p
    data = Path(cfg["data_dir"])
    if (data / "sites.json").exists():
        cfg["sites"] = json.loads((data / "sites.json").read_text())
    if (data / "splits.json").exists():
        cfg["splits8"] = json.loads((data / "splits.json").read_text())
    return cfg


def utm_epsg(lon, lat):
    """EPSG code of the WGS 84 UTM zone holding lon, lat (the AlphaEarth tiles' native grid)."""
    zone = int((lon + 180) // 6) + 1
    return (32600 if lat >= 0 else 32700) + zone


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=HERE, text=True).strip()
    except Exception:
        return ""


def new_csv(path):
    """Refuse to overwrite a results CSV (project rule); returns the path."""
    path = Path(path)
    if path.exists():
        raise SystemExit(f"{path} exists; results CSVs are never overwritten. Remove it by hand or pick a new name.")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
