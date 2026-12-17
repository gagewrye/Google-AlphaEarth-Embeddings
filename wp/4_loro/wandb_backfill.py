"""
Find folds that have results on disk but no W&B run (a queue died on a W&B timeout before
run_loro.py retried) and log each as a finished run from its stored metrics.

  python wp/4_loro/wandb_backfill.py [--dry-run]

Runs are matched by name, <train_set>/<folder>/holdout_<region>, in project
alphaearth-mangrove-paper, group wp4. Backfilled runs carry the tag `backfill` and say so in
their description; they hold the fold's test metrics only (no training curves).
"""
import argparse
import json
from pathlib import Path


def fold_names(results_dir):
    """{W&B run name: fold json path} for every fold on disk."""
    out = {}
    for js in sorted(Path(results_dir).glob("runs/*/*/holdout_*.json")):
        out[f"{js.parent.parent.name}/{js.parent.name}/{js.stem}"] = js
    return out


def missing(folds, logged_names):
    return {n: p for n, p in folds.items() if n not in set(logged_names)}


def summary_of(js):
    d = json.loads(Path(js).read_text())
    summ = {}
    for region, m in d["test"].items():
        for k, v in m.items():
            if not isinstance(v, dict):
                summ[f"test/{region}/{k}"] = v
                summ[f"test/{k}"] = v
    return d, summ


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--results", default=str(Path(__file__).parent / "results"))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    import wandb
    from aggregate import parse_folder
    from run_loro import DESCRIBE, WB_GROUP, WB_PROJECT
    from mangrove_embed.wb import log_run
    api = wandb.Api(timeout=120)
    runs = api.runs(f"{api.default_entity}/{WB_PROJECT}", filters={"group": WB_GROUP})
    logged = [r.name for r in runs if r.state in ("finished", "running")]
    folds = fold_names(a.results)
    todo = missing(folds, logged)
    print(f"{len(folds)} folds on disk, {len(set(logged) & set(folds))} with a W&B run, "
          f"{len(todo)} missing")
    for name, js in todo.items():
        print("  missing:", name)
        if a.dry_run:
            continue
        train_set, folder, tag = name.split("/")
        model, seed = parse_folder(folder)
        d, summ = summary_of(js)
        region = tag.removeprefix("holdout_")
        note = (f"BACKFILL from the stored fold file (the original W&B log failed): WP4 LORO "
                f"{train_set}: {DESCRIBE[model]}; hold out {region}, seed {seed}")
        log_run(WB_PROJECT, None, WB_GROUP, name, "loro",
                dict(d.get("model_info", {}), model=model, seed=seed, holdout=region, train_set=train_set,
                     description=note, backfill=True),
                summ, tags=["wp4", train_set, model, "backfill"])
