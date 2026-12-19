"""Runs a list of training runs one after another, each in its own process; finished runs are skipped.

    python -m fusion.queue main        # 4 arms + shuffled-training control, 4 splits, seeds 0-2
    python -m fusion.queue designs     # AlphaEarth then Sentinel-2 with film and early (full-channel) fusion
    python -m fusion.queue eight       # 8-class runs on the hand relabels (train8.py)
    python -m fusion.queue headline --arm drone_ae --fusion bottleneck   # SegFormer pair, Jaccard loss
"""
import argparse
import subprocess
import sys
import time

from .common import HERE, load_config

SPLITS = ["loso_la_paz", "loso_puerto_san_carlos", "loso_jamaica", "within"]
BASE_ARMS = ["drone", "drone_s2", "drone_ae", "drone_both"]   # the arms of rounds one to four (config also has round five's)
R5 = ["--out-sub", "runs8_temporal"]
R6 = ["--out-sub", "runs8_r6"]
R6_NOTE = "Round six (last before freezing the fusion experiments)."
R7 = ["--out-sub", "runs8_r7"]
R7_NOTE = ("Round seven: input dropout on the 8-class fusion designs; scored with the embedding present and missing "
           "(mean-filled), paired against the existing drone-only runs.")


def stage(name, cfg, a):
    seeds = cfg["seeds"]
    if name == "main":
        runs = [["--split", sp, "--arm", arm, "--seed", str(s)] for sp in SPLITS for s in seeds for arm in BASE_ARMS]
        runs += [["--split", sp, "--arm", "drone_both", "--seed", str(s), "--shuffle-train"] for sp in SPLITS for s in seeds]
        return runs
    if name == "designs":
        return [["--split", sp, "--arm", arm, "--seed", str(s), "--fusion", f]
                for arm in ("drone_ae", "drone_s2") for sp in SPLITS for s in seeds for f in ("film", "early")]
    if name == "eight":
        runs = [["--split", sp, "--arm", arm, "--seed", str(s)] for sp in cfg["splits8"] for s in seeds for arm in BASE_ARMS]
        return [["@train8"] + r for r in runs]
    if name == "headline":
        base = ["--arch", "segformer", "--bce-weight", "0", "--batch", "8", "--lr", "6e-5"]
        return [base + ["--split", sp, "--arm", arm, "--seed", str(s)] + (["--fusion", a.fusion] if arm != "drone" else [])
                for sp in (a.splits or SPLITS) for s in seeds for arm in ("drone", a.arm)]
    if name == "headline_fuselr":      # follow-up: the fused SegFormer again with the fusion block at 10x the learning rate
        base = ["--arch", "segformer", "--bce-weight", "0", "--batch", "8", "--lr", "6e-5", "--fusion-lr-mult", "10"]
        return [base + ["--split", sp, "--arm", a.arm, "--seed", str(s), "--fusion", a.fusion] for sp in (a.splits or SPLITS) for s in seeds]
    if name == "dropout":              # ResNet18 bottleneck, drone + AlphaEarth, satellite input dropped in training
        return [["--split", sp, "--arm", "drone_ae", "--seed", str(s), "--aux-dropout", str(p)]
                for p in (0.3, 0.5) for sp in SPLITS[:3] for s in seeds]
    if name == "headline_multi":       # second SegFormer attempt: inject at every decode-head input
        base = ["--arch", "segformer", "--bce-weight", "0", "--batch", "8", "--lr", "6e-5", "--fusion", "multi"]
        return [base + ["--split", sp, "--arm", "drone_ae", "--seed", str(s)] for sp in SPLITS[:3] for s in seeds]
    if name == "long":                 # baseline strength: drone only and drone + AlphaEarth at twice the schedule
        return [["--split", sp, "--arm", arm, "--seed", str(s), "--epochs", str(2 * cfg["epochs"])]
                for sp in SPLITS[:3] for s in seeds for arm in ("drone", "drone_ae")]
    if name == "hicks_pixel":          # per-pixel form of Hicks et al.'s hybrid: satellite vector joined just before the output
        return [["--split", sp, "--arm", arm, "--seed", str(s), "--fusion", "late"]
                for sp in SPLITS for s in seeds for arm in ("drone_ae", "drone_s2")]
    if name == "hicks_tile":           # their tile classifier and its drone-only baseline (hybrid_tile.py)
        return [["@hybrid_tile", "--split", sp, "--arm", arm, "--seed", str(s)]
                for sp in SPLITS for s in seeds for arm in ("drone", "drone_s2", "drone_ae")]
    # round five (temporal), 8-class: trained on another year's input; several years as one input; a random year per crop
    if name == "t_offyear":
        return [["@train8", "--split", sp, "--arm", arm, "--seed", str(s), "--train-year", ty] + R5
                for ty in ("+2", "2025") for arm in ("drone_ae", "drone_s2") for sp in cfg["splits8"] for s in seeds]
    if name == "t_multi":
        return [["@train8", "--split", sp, "--arm", arm, "--seed", str(s)] + R5
                for arm in ("drone_aem", "drone_ae3") for sp in cfg["splits8"] for s in seeds]
    if name == "t_aug":
        return [["@train8", "--split", sp, "--arm", arm, "--seed", str(s), "--year-aug", "2017-2025"] + R5
                for arm in ("drone_ae", "drone_s2") for sp in cfg["splits8"] for s in seeds]
    if name in ("dropout_designs", "dropout_designs_05"):   # owner's follow-up: input dropout with FiLM and late fusion
        p = "0.3" if name == "dropout_designs" else "0.5"
        runs = [["--split", sp, "--arm", "drone_ae", "--seed", str(s), "--fusion", f, "--aux-dropout", p]
                for f in ("film", "late") for sp in SPLITS[:3] for s in seeds]
        return runs + [["@missing", "--only", f"film_drop{p}", f"late_drop{p}", "--out", "dropout_designs.csv"]]
    # round six: fusion point on the 8 classes; the deliverable candidate (FiLM, 30% input dropout, 3-year AlphaEarth stack)
    if name in ("r6_fusion8", "r6_fusion8_s2"):
        arm, designs = ("drone_ae", ("early", "film", "late")) if name == "r6_fusion8" else ("drone_s2", ("film", "late"))
        return [["@train8", "--split", sp, "--arm", arm, "--seed", str(s), "--fusion", f, "--note", R6_NOTE] + R6
                for f in designs for sp in cfg["splits8"] for s in seeds]
    if name == "r6_candidate":
        runs = [["--split", sp, "--arm", "drone_ae3", "--seed", str(s), "--fusion", "film", "--aux-dropout", "0.3", "--note",
                 R6_NOTE + " Deliverable candidate; dropout withholds the whole 192-channel stack at once."]
                for sp in SPLITS[:3] for s in seeds]
        return runs + [["@missing", "--only", "ae3_film_drop0.3", "--out", "candidate_missing.csv"],
                       ["@temporal", "--task", "binary", "--set", "r6"]]
    if name == "r6_candidate8":
        runs = [["@train8", "--split", sp, "--arm", arm, "--seed", str(s), "--fusion", "film", "--aux-dropout", "0.3", "--note", R6_NOTE] + R6
                for arm in ("drone_ae3", "drone_ae") for sp in cfg["splits8"] for s in seeds]
        return runs + [["@temporal", "--task", "eight", "--set", "r6"]]
    # round seven: whole-input dropout on the 8 classes; seed-major so that a stopped queue leaves whole seeds
    if name in ("r7_dropout8", "r7_late05"):
        p, designs = ("0.3", ("late", "film", "bottleneck")) if name == "r7_dropout8" else ("0.5", ("late",))
        return [["@train8", "--split", sp, "--arm", "drone_ae", "--seed", str(s), "--fusion", f, "--aux-dropout", p, "--note", R7_NOTE] + R7
                for s in seeds for f in designs for sp in cfg["splits8"]]
    if name == "r7_early":             # coordinator's addition: early (full-channel) fusion with dropout 0.3
        return [["@train8", "--split", sp, "--arm", "drone_ae", "--seed", str(s), "--fusion", "early", "--aux-dropout", "0.3",
                 "--note", R7_NOTE + " Addition r7b: early fusion, for comparison with the public-data result."] + R7
                for s in seeds for sp in cfg["splits8"]]
    if name == "t_eval":               # every checkpoint at every year 2017-2025 (fusion.temporal)
        return [["@temporal", "--task", t] for t in ("eight", "binary")]
    raise SystemExit(f"unknown stage {name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stages", nargs="+")
    ap.add_argument("--config")
    ap.add_argument("--arm", default="drone_ae")
    ap.add_argument("--fusion", default="bottleneck")
    ap.add_argument("--splits", nargs="*")
    ap.add_argument("--budget-h", type=float, help="start no new run once the queue has used this many hours")
    a = ap.parse_args()
    cfg = load_config(a.config)
    t0 = time.time()
    for st in a.stages:
        for args in stage(st, cfg, a):
            if a.budget_h and (time.time() - t0) / 3600 >= a.budget_h:
                print(f"[queue] budget of {a.budget_h} h reached; not started: {' '.join(args)}", flush=True)
                continue
            module = {"@train8": "fusion.train8", "@hybrid_tile": "fusion.hybrid_tile", "@temporal": "fusion.temporal",
                      "@missing": "fusion.missing"}.get(args[0], "fusion.train")
            args = [x for x in args if not x.startswith("@")]
            cmd = [sys.executable, "-m", module, *args] + (["--config", a.config] if a.config else [])
            t = time.time()
            code = subprocess.call(cmd, cwd=HERE)
            print(f"[queue] {' '.join(args)} -> exit {code}, {time.time() - t:.0f} s (total {(time.time() - t0) / 3600:.2f} h)", flush=True)
    print(f"[queue] finished in {(time.time() - t0) / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
