"""The WP10 FLAIR-HUB training queue: every run of the addendum, in priority order, one at a time.

Guards (checked before every run; the queue stops cleanly, starting nothing more, when one fails):
  - budget: GPU time used (wall time of the runs started here, plus --used-h from before) and the
    expected time of the next run must stay under --budget-h;
  - memory: free physical memory must be at least --min-free-gb (16), and the previous run's peak
    working set (summed over its process tree, sampled every 3 s) must not have exceeded --max-run-gb (12).
  While a run goes, its tree is sampled every 3 s; if it passes --max-run-gb or free memory falls below
  --kill-free-gb (8), the run is killed and the queue stops.
Runs that finished already are skipped by train_lc itself. Logs: data_dir/../logs/queue_lc.csv and,
per run, results/lc_run_memory_<start time>.csv (peak working set and private bytes of the tree).

    python -m pubdrone.queue_lc [--budget-h 7.8] [--only P5 ...] [--max-runs N] [--dry]
    python -m pubdrone.queue_lc --only F1 F2 F1d F3 --budget-h 6     # round 3: fusion points and input dropout
"""
import argparse
import csv
import os
import subprocess
import sys
import time
from pathlib import Path

from . import winmem
from .common import HERE, load_config, new_csv

SEEDS = (0, 1, 2)
ARMS = ("drone", "drone_s2", "drone_ae", "drone_both")
SWEEP_D = (2, 5, 15, 56)
GB = 2 ** 30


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
    # owner's 2x2 {RGB, RGBI} x {none, + AlphaEarth} (RGB cells are P1), then RGBI + Sentinel-2
    # (RGBI + AlphaEarth seed 0 with the full evaluation: the memory-measurement run; the rest need only "core")
    out += [("P5", ["--split", "official", "--arm", a, "--seed", str(s), "--eval", "full" if a == "drone" or s == 0 else "core",
                    "--rgbi"]) for a in ("drone", "drone_ae") for s in SEEDS]
    out += [("P5s2", ["--split", "official", "--arm", "drone_s2", "--seed", str(s), "--eval", "core", "--rgbi"]) for s in SEEDS]
    out += [("P2b", j) for j in sweep(("drone", "drone_ae"), (1, 2), (2, 5))]         # domain draws 1-2
    out += [("P7", j) for j in sweep(("drone", "drone_ae"), (1, 2), (15, 56))]
    out += [("P2c", j) for j in sweep(("drone_s2",), (0,), SWEEP_D)]                  # Sentinel-2 sweep arm
    out += [("P4", ["--split", "region0", "--arm", a, "--seed", str(s), "--eval", "core"]) for s in SEEDS for a in ARMS]
    out += [("P6", j) for j in sweep(("drone_s2",), (1, 2), (2, 5))]
    out += fusion_jobs()
    return out


FUSION_NOTE = ("WP10 round 3: WP9's fusion-point and input-dropout comparison repeated on FLAIR-HUB; "
               "scored with the embedding present and missing (training mean).")


def fusion_jobs():
    """Round 3 (WP9 design test on public data), RGB + AlphaEarth flight year, core evaluation (present, missing,
    shuffled). The image-only and bottleneck runs without dropout exist already (P1, P2a) and are skipped by train_lc.
      F1   early, bottleneck, FiLM, late without dropout, official split
      F2   bottleneck, FiLM, late with whole-input dropout 0.3, official split
      F1d  task F1 on a second data draw: sweep draw 0 with all 56 training domains and 400 tiles
      F3   late with dropout 0.5, official split
      F4   follow-up: seeds 3-4 for image only, late and bottleneck (dropout 0 and 0.3), official split
      F5   follow-up: early with dropout 0.3, seeds 0-4, official split"""
    base = ["--split", "official", "--arm", "drone_ae", "--eval", "core", "--note", FUSION_NOTE]
    out = [("F1", base + ["--fusion", f, "--seed", str(s)]) for f in ("early", "bottleneck", "film", "late") for s in SEEDS]
    out += [("F2", base + ["--fusion", f, "--seed", str(s), "--aux-dropout", "0.3"]) for f in ("film", "late", "bottleneck") for s in SEEDS]
    out += [("F1d", base + ["--fusion", f, "--seed", str(s), "--n-domains", "56", "--draw", "0"])
            for f in ("early", "bottleneck", "film", "late") for s in SEEDS]
    out += [("F3", base + ["--fusion", "late", "--seed", str(s), "--aux-dropout", "0.5"]) for s in SEEDS]
    more = (3, 4)
    out += [("F4", ["--split", "official", "--arm", "drone", "--eval", "core", "--note", FUSION_NOTE, "--seed", str(s)]) for s in more]
    out += [("F4", base + ["--fusion", f, "--seed", str(s)] + (["--aux-dropout", "0.3"] if p else []))
            for f in ("late", "bottleneck") for p in (0, 1) for s in more]
    out += [("F5", base + ["--fusion", "early", "--seed", str(s), "--aux-dropout", "0.3"]) for s in SEEDS + more]
    return out


def watch(cmd, env, max_run, kill_free, every=3.0):
    """Run cmd, sampling its process tree. Returns (returncode, peak working set, peak private, min free, killed reason)."""
    p = subprocess.Popen(cmd, cwd=HERE, env=env, creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
    peak_ws = peak_pv = 0
    min_free, why = winmem.available_bytes(), ""
    while p.poll() is None:
        ws, pv, _ = winmem.tree_memory(p.pid)
        free = winmem.available_bytes()
        peak_ws, peak_pv, min_free = max(peak_ws, ws), max(peak_pv, pv), min(min_free, free)
        if ws > max_run or free < kill_free:
            why = f"working set {ws / GB:.1f} GB" if ws > max_run else f"free memory {free / GB:.1f} GB"
            winmem.kill_tree(p.pid)
            p.wait()
            break
        time.sleep(every)
    return p.wait(), peak_ws, peak_pv, min_free, why


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config")
    ap.add_argument("--budget-h", type=float, default=7.8)
    ap.add_argument("--used-h", type=float, default=0.0)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--max-runs", type=int, default=0, help="stop after this many runs that actually ran (0: no limit)")
    ap.add_argument("--min-free-gb", type=float, default=16)
    ap.add_argument("--max-run-gb", type=float, default=12)
    ap.add_argument("--kill-free-gb", type=float, default=8)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--wait-pid", type=int, help="start only after this process (a run of an earlier queue) has exited")
    a = ap.parse_args()
    cfg = load_config(a.config)
    while a.wait_pid and pid_alive(a.wait_pid):
        time.sleep(10)
    log = Path(cfg["data_dir"]).parent / "logs" / "queue_lc.csv"
    log.parent.mkdir(parents=True, exist_ok=True)
    new = not log.exists()
    used, last, ran, prev_peak = a.used_h * 3600, {}, 0, 0
    todo = [(p, j) for p, j in jobs() if not a.only or p in a.only]
    print(f"{len(todo)} jobs", flush=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    mem_path = None if a.dry else new_csv(Path(cfg["results_dir"]) / f"lc_run_memory_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    with open(log, "a", newline="") as f, (open(mem_path, "w", newline="") if mem_path else open(os.devnull, "w")) as g:
        w, wm = csv.writer(f), csv.writer(g)
        if new:
            w.writerow(["phase", "args", "start", "seconds", "returncode", "used_h"])
        wm.writerow(["phase", "args", "seconds", "returncode", "peak_working_set_gb", "peak_private_gb", "min_free_gb", "killed"])
        for k, (phase, args) in enumerate(todo, 1):
            key = (phase, "--rgbi" in args, args[args.index("--eval") + 1])
            est = last.get(key, 400)
            free = winmem.available_bytes() / GB
            stop = (f"budget: {used / 3600:.2f} h used, next run needs about {est / 60:.0f} min" if used + est > a.budget_h * 3600
                    else f"memory: {free:.1f} GB free < {a.min_free_gb}" if free < a.min_free_gb
                    else f"memory: previous run peaked at {prev_peak / GB:.1f} GB > {a.max_run_gb}" if prev_peak > a.max_run_gb * GB
                    else f"--max-runs {a.max_runs} reached" if a.max_runs and ran >= a.max_runs else "")
            if stop:
                print(f"STOP ({stop}) before {phase} {' '.join(args)}", flush=True)
                break
            cmd = [sys.executable, "-m", "pubdrone.train_lc", "--classes", "coarse"] + args + (["--config", a.config] if a.config else [])
            print(f"[{k}/{len(todo)}] {phase} {' '.join(args)} ({free:.1f} GB free)", flush=True)
            if a.dry:
                continue
            t0 = time.time()
            rc, pws, ppv, mfree, why = watch(cmd, env, a.max_run_gb * GB, a.kill_free_gb * GB)
            dt = time.time() - t0
            if dt > 60:                      # a run that was done already takes seconds and costs nothing
                used += dt
                last[key] = dt
                ran += 1
                prev_peak = pws
                wm.writerow([phase, " ".join(args), round(dt), rc, round(pws / GB, 2), round(ppv / GB, 2), round(mfree / GB, 1), why])
                g.flush()
            w.writerow([phase, " ".join(args), time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t0)), round(dt), rc, round(used / 3600, 3)])
            f.flush()
            print(f"    rc {rc}, {dt:.0f} s, peak {pws / GB:.1f} GB working set / {ppv / GB:.1f} GB private, "
                  f"{used / 3600:.2f} GPU-h used", flush=True)
            if why:
                print(f"STOP (run killed: {why})", flush=True)
                break


if __name__ == "__main__":
    main()
