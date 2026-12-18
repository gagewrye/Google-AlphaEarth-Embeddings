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


def stage(name, cfg, a):
    seeds = cfg["seeds"]
    if name == "main":
        runs = [["--split", sp, "--arm", arm, "--seed", str(s)] for sp in SPLITS for s in seeds for arm in cfg["arms"]]
        runs += [["--split", sp, "--arm", "drone_both", "--seed", str(s), "--shuffle-train"] for sp in SPLITS for s in seeds]
        return runs
    if name == "designs":
        return [["--split", sp, "--arm", arm, "--seed", str(s), "--fusion", f]
                for arm in ("drone_ae", "drone_s2") for sp in SPLITS for s in seeds for f in ("film", "early")]
    if name == "eight":
        runs = [["--split", sp, "--arm", arm, "--seed", str(s)] for sp in cfg["splits8"] for s in seeds for arm in cfg["arms"]]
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
    raise SystemExit(f"unknown stage {name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stages", nargs="+")
    ap.add_argument("--config")
    ap.add_argument("--arm", default="drone_ae")
    ap.add_argument("--fusion", default="bottleneck")
    ap.add_argument("--splits", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config)
    t0 = time.time()
    for st in a.stages:
        for args in stage(st, cfg, a):
            module = {"@train8": "fusion.train8", "@hybrid_tile": "fusion.hybrid_tile"}.get(args[0], "fusion.train")
            args = [x for x in args if not x.startswith("@")]
            cmd = [sys.executable, "-m", module, *args] + (["--config", a.config] if a.config else [])
            t = time.time()
            code = subprocess.call(cmd, cwd=HERE)
            print(f"[queue] {' '.join(args)} -> exit {code}, {time.time() - t:.0f} s (total {(time.time() - t0) / 3600:.2f} h)", flush=True)
    print(f"[queue] finished in {(time.time() - t0) / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
