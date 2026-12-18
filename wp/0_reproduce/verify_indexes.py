"""Check chip index files against the sha256 hashes recorded with the recovered October indexes
(`chip_indexes_original/README.md` on branch `origin/chip-indexes-original`).

  python verify_indexes.py <chips_dir> --set chips2|chips [--regions ...]

--set chips2: the README table (four LORO regions from `data/chips2`, seven others from
`data/chips`). --set chips: the receptive-field sweep set, where jamaica, mekong and sundarbans
have their own hashes (the "not copied here" list). Exits 1 on any mismatch or missing file.
"""
import argparse
import hashlib
import re
import subprocess
import sys
from pathlib import Path

REF = "origin/chip-indexes-original:chip_indexes_original/README.md"
ROW = re.compile(r"^\|\s*(\w+)\s*\|\s*\d+\s*\|\s*`data/(chips2?)/\w+/index\.csv`.*\|\s*([0-9a-f]{64})\s*\|\s*$")
EXTRA = re.compile(r"`data/chips/(\w+)/index\.csv`,\s*\d+ rows,\s*([0-9a-f]{64})")


def parse_hashes(text):
    """README text -> {"chips2": {region: sha}, "chips": {region: sha}}. "chips2" is the README's
    table (what the LORO runs used); "chips" replaces the three regions listed separately."""
    table = {}
    for line in text.splitlines():
        m = ROW.match(line)
        if m:
            table[m.group(1)] = m.group(3)
    extra = dict(EXTRA.findall(text))
    sweep = {r: h for r, h in table.items() if r != "everglades"}   # data/chips had no everglades
    sweep.update(extra)
    return {"chips2": table, "chips": sweep}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


FOOTPRINT = ["chip", "kind", "x0", "y1", "region", "crs"]


def same_footprints(a, b):
    """True when two index tables name the same chips at the same grid corners (lon / lat, which
    are derived and may differ in the last printed digit, are not compared)."""
    return len(a) == len(b) and bool((a[FOOTPRINT].reset_index(drop=True)
                                      == b[FOOTPRINT].reset_index(drop=True)).all().all())


def verify(chips_dir, expected, regions=None, reference=None):
    """-> list of problems (empty = every requested region's index.csv matches its hash).
    reference: {region: DataFrame of the recorded index}; where given, an index whose bytes
    differ but whose footprints are the same is accepted (a re-pulled index of the same chips)."""
    import pandas as pd
    problems = []
    for r in regions or sorted(expected):
        f = Path(chips_dir) / r / "index.csv"
        if r not in expected:
            problems.append(f"{r}: no recorded hash")
        elif not f.exists():
            problems.append(f"{r}: {f} missing")
        elif sha(f) != expected[r] and reference and r in reference and                 same_footprints(pd.read_csv(f), reference[r]):
            print(f"{r}: file differs from the recorded one, footprints identical")
        elif sha(f) != expected[r]:
            problems.append(f"{r}: sha256 {sha(f)[:12]}... differs from recorded {expected[r][:12]}...")
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("chips_dir")
    ap.add_argument("--set", choices=["chips2", "chips"], required=True)
    ap.add_argument("--regions", nargs="*")
    ap.add_argument("--same-footprints-ok", action="store_true",
                    help="accept an index whose bytes differ from the recorded file when chip ids, "
                         "kinds and grid corners are identical (the Dec 16 pull of unchanged regions)")
    a = ap.parse_args()
    repo = Path(__file__).resolve().parents[2]
    text = subprocess.run(["git", "-C", str(repo), "show", REF], capture_output=True, text=True,
                          encoding="utf-8", check=True).stdout
    import io
    import pandas as pd
    hashes = parse_hashes(text)
    reference = {}
    if a.same_footprints_ok:
        for r in hashes["chips2"]:
            if a.set == "chips" and hashes["chips"].get(r) != hashes["chips2"][r]:
                continue   # the sweep set's own jamaica / mekong / sundarbans were not recovered
            csv = subprocess.run(["git", "-C", str(repo), "show", REF.replace("README.md", f"{r}/index.csv")],
                                 capture_output=True, text=True, encoding="utf-8", check=True).stdout
            reference[r] = pd.read_csv(io.StringIO(csv))
    problems = verify(a.chips_dir, hashes[a.set], a.regions, reference)
    for p in problems:
        print("MISMATCH", p)
    print(f"{a.chips_dir} [{a.set}]: " + ("FAILED" if problems else "all index hashes match"))
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
