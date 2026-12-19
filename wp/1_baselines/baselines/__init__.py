"""WP1: Google-matched baselines for the AlphaEarth mangrove paper (see ../README.md)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # wp/1_baselines
SHARED_DATA = Path(r"A:\Desktop\AlphaEarth\repo\data")
DATA = ROOT / "data"                                # gitignored; everything this package pulls
RESULTS = ROOT / "results"
YEAR = 2020
PROJECT = "intricate-web-334523"

SUMMARY_COLUMNS = ["package", "model", "features", "split", "region", "seed", "n_labels",
                   "metric", "value", "commit", "date", "notes"]
