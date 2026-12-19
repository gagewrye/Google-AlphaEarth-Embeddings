"""The WP10 FLAIR-HUB training queue: every run of the addendum, in priority order, one at a time.

Stops starting runs once the GPU time used (wall time of the runs started by this queue, plus
--used-h from before) and the expected time of the next run would pass --budget-h. Runs that
finished already are skipped by train_lc itself. Log: data_dir/../logs/queue_lc.csv.

    python -m pubdrone.queue_lc [--budget-h 7.8] [--only P1 P2a ...] [--dry]
"""
import argparse
import csv
import os
import subprocess
import sys
import time
from pathlib import Path

from .common import HERE, load_config

SEEDS = (0, 1, 2)
ARMS = ("drone", "drone_s2", "drone_ae", "drone_both")
SWEEP_D = (2, 5, 15, 56)


def pid_alive(pid):
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
    return f" {pid} " in out


def jobs():
    """[(phase, args)] in priority order."""
    out = []
    for s in SEEDS:                                              # 1: official split, WP9 arm set, full evaluation
        out += [("P1", ["--split", "official", "--arm", a, "--seed", str(s), "--eval", "full"]) for a in ARMS]
        out.append(("P1", ["--split", "official", "--arm", "drone_ae", "--seed", str(s), "--eval", "full", "--shuffle-train"]))

    def sweep(arms, draws, ds):
        return [["--split", "official", "--arm", a, "--seed", str(s), "--eval", "core", "--n-domains", str(d), "--draw", str(r)]
                for r in draws for d in ds for s in SEEDS for a in arms]
    out += [("P2a", j) for j in sweep(("drone", "drone_ae"), (0,), SWEEP_D)]          # 2: diversity sweep, one draw
    # owner's addition (queued after P2a, the stage running when it came): {RGB, RGBI} x {none, + AlphaEarth}, then + Sentinel-2
    out += [("P5", ["--split", "official", "--arm", a, "--seed", str(s), "--eval", "full", "--rgbi"])
            for a in ("drone", "drone_ae") for s in SEEDS]
    out += [("P5s2", ["--split", "official", "--arm", "drone_s2", "--seed", str(s), "--eval", "full", "--rgbi"]) for s in SEEDS]
    out += [("P2b", j) for j in sweep(("drone", "drone_ae"), (1, 2), (2, 5))]         #    more domain draws where few
    out += [("P2c", j) for j in sweep(("drone_s2",), (0,), SWEEP_D)]                  #    + Sentinel-2 arm
    out += [("P4", ["--split", "region0", "--arm", a, "--seed", str(s), "--eval", "core"]) for s in SEEDS for a in ARMS]
    out += [("P6", j) for j in sweep(("drone_s2",), (1, 2), (2, 5))]
    out += [("P7", j) for j in sweep(("drone", "drone_ae"), (1, 2), (15, 56))]        # spare budget: every d with 3 draws
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config")
    ap.add_argument("--budget-h", type=float, default=7.8)
    ap.add_argument("--used-h", type=float, default=0.0)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--wait-pid", type=int, help="start only after this process (a run of an earlier queue) has exited")
    a = ap.parse_args()
    cfg = load_config(a.config)
    while a.wait_pid and pid_alive(a.wait_pid):
        time.sleep(10)
    log = Path(cfg["data_dir"]).parent / "logs" / "queue_lc.csv"
    log.parent.mkdir(parents=True, exist_ok=True)
    new = not log.exists()
    used, last = a.used_h * 3600, {}
    todo = [(p, j) for p, j in jobs() if not a.only or p in a.only]
    print(f"{len(todo)} jobs", flush=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    with open(log, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["phase", "args", "start", "seconds", "returncode", "used_h"])
        for k, (phase, args) in enumerate(todo, 1):
            key = (phase, "--rgbi" in args, args[args.index("--eval") + 1])
            est = last.get(key, 400)
            if used + est > a.budget_h * 3600:
                print(f"budget: {used / 3600:.2f} h used, next run needs about {est / 60:.0f} min; stopping before {phase} {args}", flush=True)
                break
            cmd = [sys.executable, "-m", "pubdrone.train_lc", "--classes", "coarse"] + args + (["--config", a.config] if a.config else [])
            print(f"[{k}/{len(todo)}] {phase} {' '.join(args)}", flush=True)
            if a.dry:
                continue
            t0 = time.time()
            rc = subprocess.run(cmd, cwd=HERE, env=env, creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)).returncode
            dt = time.time() - t0
            if dt > 60:                      # a run that was done already takes seconds and costs nothing
                used += dt
                last[key] = dt
            w.writerow([phase, " ".join(args), time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t0)), round(dt), rc, round(used / 3600, 3)])
            f.flush()
            print(f"    rc {rc}, {dt:.0f} s, {used / 3600:.2f} GPU-h used", flush=True)


if __name__ == "__main__":
    main()
