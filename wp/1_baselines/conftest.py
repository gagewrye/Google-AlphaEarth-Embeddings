import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))           # `import baselines`
collect_ignore = ["weights", "data", ".venv", "logs"]    # local, gitignored; not this package's tests
