"""Runs a list of training runs one after another, each in its own process; finished runs are skipped.

    python -m fusion.queue main        # 4 arms + shuffled-training control, 4 splits, seeds 0-2
    python -m fusion.queue designs     # AlphaEarth then Sentinel-2 with film and early (full-channel) fusion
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
    if name == "headline":
        base = ["--arch", "segformer", "--bce-weight", "0", "--batch", "8", "--lr", "6e-5"]
        return [base + ["--split", sp, "--arm", arm, "--seed", str(s)] + (["--fusion", a.fusion] if arm != "drone" else [])
                for sp in (a.splits or SPLITS) for s in seeds for arm in ("drone", a.arm)]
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
            cmd = [sys.executable, "-m", "fusion.train", *args] + (["--config", a.config] if a.config else [])
            t = time.time()
            code = subprocess.call(cmd, cwd=HERE)
            print(f"[queue] {' '.join(args)} -> exit {code}, {time.time() - t:.0f} s (total {(time.time() - t0) / 3600:.2f} h)", flush=True)
    print(f"[queue] finished in {(time.time() - t0) / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
