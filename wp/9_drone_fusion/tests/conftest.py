import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # wp/9_drone_fusion
for p in (ROOT, ROOT.parents[1] / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
