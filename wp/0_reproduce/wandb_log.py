"""Record every WP0 training run in W&B after the fact, from the result files.

Project `alphaearth-mangrove-paper`, group `wp0`, one W&B run per results folder and split, with
the run's config, its per-epoch validation history (train-seg), its test metrics and a one-line
note saying what the run tests. Logging after the fact keeps the reproduction commands exactly as
the README gives them (no extra flags) and keeps a W&B outage from killing a training job.

Runs already listed in results/wandb_runs.csv are skipped, so this can be rerun as results arrive.

usage (from wp/0_reproduce/): python wandb_log.py [--dry-run]
"""
import argparse
import json
import re
from pathlib import Path

import pandas as pd

PROJECT, GROUP = "alphaearth-mangrove-paper", "wp0"
RES = Path("results")
ORIG = Path("orig/results")   # reruns on the recovered original chip indexes
LEDGER = RES / "wandb_runs.csv"

NOTES = [  # first matching pattern wins
    (r"^loro_fcn_rf1_all$", "WP0 rerun: per-pixel FCN (10 m, width 184), LORO 4 regions, seed 42; pairs with loro_fcn_pc (README fig. 2 right)"),
    (r"^loro_fcn_pc$", "WP0 rerun: dilated FCN (630 m), LORO 4 regions, seed 42 (README fig. 2 right)"),
    (r"^loro_fcn_rf1_s\d$", "WP0 rerun: per-pixel FCN (10 m), LORO 4 regions (README table 2.1)"),
    (r"^loro_fcn_s\d$", "WP0 rerun: dilated FCN (630 m), LORO 4 regions (README table 2.1)"),
    (r"^loro$", "WP0 rerun: SegFormer-B0, LORO 4 regions, seed 42 (README table 2.1)"),
    (r"^rf_sweep_", "WP0 rerun: FCN receptive-field sweep, Mekong held out, 9 training regions (README fig. 2 left)"),
    (r"^pixel_", "WP0 rerun: per-pixel kNN / logreg / sklearn MLP, LORO 4 regions (README table 2.1)"),
    (r"^pooled_pixel_logreg_no_mexpac", "WP0 rerun: logreg, pooled 10 regions on train-seg's splits (results README 4)"),
    (r"^pooled_pixel_logreg", "WP0 rerun: logreg, pooled 11 regions"),
    (r"^pooled_fcn_rf1_no_mexpac", "WP0 rerun: per-pixel FCN, pooled 10 regions without mexico_pacific; scored on Baja north (README 2.3)"),
    (r"^pooled_mlp_h128-64_bn_do0\.1_ctx", "WP0 rerun: regularized MLP + mean-pooled context, pooled 10 regions (results README 2)"),
    (r"^pooled_mlp_h128-64_bn_do0\.1_no_mexpac", "WP0 rerun: regularized MLP 128-64 + BN + dropout, pooled 10 regions; scored on Baja north (README 2.3)"),
    (r"^pooled_mlp_h128-64_bn_do0\.1_s0$", "WP0 rerun: regularized MLP pooled on all 11 regions, the frozen label model of the change run"),
    (r"^pooled_mlp_h128-64_no_mexpac", "WP0 rerun: MLP 128-64 without regularization, pooled 10 regions; scored on Baja north (README 2.3)"),
    (r"^change_logreg_k2_y\d+_.*sweep", "WP0 rerun: change-forecaster training variant (results README 6 variants table)"),
    (r"^change_logreg_k2", "WP0 rerun: change forecast, logreg maps as targets, 2 prior years (README 2.4 robustness)"),
    (r"^change_model", "WP0 rerun: change forecast, regularized-MLP maps as targets (README fig. 4)"),
    (r"^change_clf", "WP0 rerun: change forecast, classifier maps as targets (results README 6)"),
    (r"^change_k", "WP0 rerun: change forecast on GMW-based labels, forecast 2020 (README 2.4 first bullet)"),
]


def note(folder):
    return next((n for pat, n in NOTES if re.search(pat, folder)), "WP0 rerun")


def flat(d, prefix):
    return {f"{prefix}/{k}": v for k, v in d.items() if isinstance(v, (int, float)) and v == v}


def jobs():
    yield from _jobs(RES, "", "")
    if ORIG.exists():
        yield from _jobs(ORIG, "orig/", " [original October chip indexes]")


def _jobs(RES, pre, suffix):
    """(key, name, job_type, config, history rows, summary) for every finished run on disk."""
    for js in sorted((RES / "model_comparison").glob("*/*.json")):
        j = json.loads(js.read_text())
        folder = js.parent.name
        summ = {}
        for region, m in j.get("test", {}).items():
            summ.update(flat(m, f"test/{region}"))
        cfg = {**j.get("config", {}), **j.get("model_info", {}), "split": j.get("tag"),
               "train_chips": j.get("train_chips"), "val_chips": j.get("val_chips")}
        if "best_epoch" in j:
            summ.update(best_epoch=j["best_epoch"], **{"val/best_mangrove_iou": j["val_mangrove_iou"]})
        yield (f"{pre}model_comparison/{folder}/{js.stem}", f"{pre}{folder}/{js.stem}",
               "pooled" if js.stem == "pooled" else "loro", cfg, j.get("history", []), summ,
               folder, suffix)
    for js in sorted((RES / "change").glob("change_*/change.json")):
        j = json.loads(js.read_text())
        folder = js.parent.name
        summ = {}
        for m, info in j.get("methods", {}).items():
            summ.update(flat(info.get("test", {}), f"test/{m}"))
        cfg = {**j.get("config", {}), "test_year": j.get("test_year"), "chips": j.get("chips")}
        yield (f"{pre}change/{folder}", f"{pre}{folder}", "change", cfg, [], summ, folder, suffix)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    done = pd.read_csv(LEDGER) if LEDGER.exists() else pd.DataFrame(columns=["key", "name", "url", "notes"])
    have, rows = set(done.key), []
    todo = [j for j in jobs() if j[0] not in have]
    print(f"{len(have)} runs already logged, {len(todo)} to log")
    if a.dry_run:
        for key, *_ , folder, suffix in todo:
            print(" ", key, "|", note(folder) + suffix)
        return
    import wandb
    for key, name, job_type, cfg, hist, summ, folder, suffix in todo:
        run = wandb.init(project=PROJECT, group=GROUP, name=name, job_type=job_type, config=cfg,
                         notes=note(folder) + suffix, tags=["wp0", "reproduction", job_type],
                         reinit="finish_previous", settings=wandb.Settings(silent=True))
        for h in hist:
            run.log({"epoch": h["epoch"], "train/loss": h["loss"],
                     "val/mangrove_iou": h["val_mangrove_iou"], "val/miou": h["val_miou"]},
                    step=h["epoch"])
        run.summary.update(summ)
        rows.append(dict(key=key, name=name, url=run.url, notes=note(folder) + suffix))
        run.finish()
        pd.concat([done, pd.DataFrame(rows)], ignore_index=True).to_csv(LEDGER, index=False)
    print(f"logged {len(rows)} runs -> {LEDGER}")


if __name__ == "__main__":
    main()
