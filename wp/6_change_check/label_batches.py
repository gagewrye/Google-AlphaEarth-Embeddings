"""Step 3 of the blind check: hand the sheet and chips to labellers in batches, collect labels.

make     splits the sheet into batches of --size ids (random, fixed seed) and builds one folder
         per batch in --dest, OUTSIDE this repository (so a labeller working in that folder has
         no key, predictions or code next to it): sheet.csv (id, lon, lat, year_before,
         year_after only), INSTRUCTIONS.md (labelling/INSTRUCTIONS.md, verbatim) and chips/.
         A random --dup share of the ids is put into extra batches for a second, independent
         labeller. Writes results/labels/batches.csv (id, batch, round).
collect  reads every batch's labels.csv, checks ids and vocabulary, and writes
         results/labels/labels_round1.csv (every id once) and labels_round2.csv (the repeats).

Each batch folder is labelled by a separate fresh agent that is given only that folder's path.

usage: python label_batches.py make --dest <folder outside the repo> | collect --dest <same>
"""
import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
COLS = ["id", "changed", "from_class", "to_class", "cause", "tide_stage_artifact", "canopy_damage", "confidence", "note"]
CLASSES = {"woody", "herbaceous", "water", "intertidal", "bare", "built", "pond", "unclear"}
VOCAB = dict(changed={"yes", "no", "unclear"}, from_class=CLASSES, to_class=CLASSES,
             cause={"none", "tide_stage", "phenology_or_noise", "storm_damage", "clearing_conversion", "erosion",
                    "accretion_colonisation", "flooding_drying", "other"},
             tide_stage_artifact={"yes", "no"}, canopy_damage={"none", "partial", "severe", "na"},
             confidence={"high", "medium", "low"})


def plan(ids, size, dup, seed):
    """-> DataFrame(id, batch, round). Round 1: every id once. Round 2: a random `dup` share."""
    rng = np.random.default_rng(seed)
    ids = np.array(ids)
    first = rng.permutation(ids)
    second = rng.permutation(rng.choice(ids, int(round(dup * len(ids))), replace=False))
    rows, b = [], 0
    for rnd, seq in ((1, first), (2, second)):
        for i in range(0, len(seq), size):
            b += 1
            rows += [dict(id=v, batch=f"batch_{b:02d}", round=rnd) for v in seq[i:i + size]]
    return pd.DataFrame(rows)


def read_labels(path, expect):
    """One batch's labels.csv -> cleaned DataFrame; raises on missing ids or unknown words."""
    d = pd.read_csv(path, dtype=str, keep_default_na=False)
    d.columns = [c.strip() for c in d.columns]
    miss = [c for c in COLS if c not in d.columns]
    if miss:
        raise ValueError(f"{path}: missing columns {miss}")
    d = d[COLS].apply(lambda s: s.str.strip())
    for c, ok in VOCAB.items():
        d[c] = d[c].str.lower()
        bad = sorted(set(d[c]) - ok)
        if bad:
            raise ValueError(f"{path}: {c} has values outside the instructions: {bad}")
    if sorted(d.id) != sorted(expect):
        raise ValueError(f"{path}: ids differ from the batch sheet "
                         f"(missing {sorted(set(expect) - set(d.id))[:5]}, extra {sorted(set(d.id) - set(expect))[:5]})")
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make", "collect"])
    ap.add_argument("--dest", required=True)
    ap.add_argument("--sheet", default=str(HERE / "results/sample/sheet.csv"))
    ap.add_argument("--chips", default=str(HERE / "data/label_chips"))
    ap.add_argument("--out", default=str(HERE / "results/labels"))
    ap.add_argument("--size", type=int, default=44)
    ap.add_argument("--dup", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=6)
    ap.add_argument("--instructions", default=str(HERE / "labelling/INSTRUCTIONS.md"))
    ap.add_argument("--allow-inside", action="store_true")
    a = ap.parse_args()
    dest, out = Path(a.dest), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if HERE.parents[1] in dest.resolve().parents and not a.allow_inside:
        raise SystemExit("--dest must be outside the repository: labellers must not sit next to the key "
                         "(--allow-inside for a gitignored data folder; the labeller is still given only its batch folder)")
    if a.cmd == "make":
        sheet = pd.read_csv(a.sheet)
        p = plan(sheet.id, a.size, a.dup, a.seed)
        p.to_csv(out / "batches.csv", index=False)
        for b, g in p.groupby("batch"):
            d = dest / b
            (d / "chips").mkdir(parents=True, exist_ok=True)
            keep = [c for c in sheet.columns if c not in ("id", "crs", "x", "y")]        # coordinates and periods only
            sheet.set_index("id").loc[g.id, keep].round(5).to_csv(d / "sheet.csv")
            shutil.copy(a.instructions, d / "INSTRUCTIONS.md")
            for i in g.id:
                shutil.copy(Path(a.chips) / f"{i}.png", d / "chips" / f"{i}.png")
        print(p.groupby(["round", "batch"]).size().to_string())
    else:
        p = pd.read_csv(out / "batches.csv")
        for rnd in (1, 2):
            parts = []
            for b, g in p[p["round"] == rnd].groupby("batch"):
                parts.append(read_labels(dest / b / "labels.csv", list(g.id)).assign(batch=b))
            if parts:
                d = pd.concat(parts, ignore_index=True).sort_values("id")
                d.to_csv(out / f"labels_round{rnd}.csv", index=False)
                print(f"round {rnd}: {len(d)} labels, changed = {d.changed.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
