import sys
from pathlib import Path

PKG = Path(__file__).resolve().parents[3]           # wp/3_drone
for p in (PKG, PKG / "tests", PKG.parents[1] / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
