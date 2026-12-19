import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # wp/10_public_drone
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
