"""Wrapper so fusion.train8 can be run with python -I (isolated mode drops the cwd from sys.path)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    from fusion.train8 import main
    main(sys.argv[1:])
