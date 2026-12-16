"""
WP7: pooled evaluation against block size, with distance buffers as the stricter check.

  python wp/7_leakage/wp7_sweep.py cache                      # chips -> one memmap (once)
  python wp/7_leakage/wp7_sweep.py splits                     # geometry of every split (no training)
  python wp/7_leakage/wp7_sweep.py run --exp blocks --models logreg --jobs 6
  python wp/7_leakage/wp7_sweep.py run --exp blocks --models fcn_rf1 mlp_bn
  python wp/7_leakage/wp7_sweep.py run --exp buffer --models logreg --jobs 6

Every run writes <runs_dir>/<run id>.parquet (one row per test chip: confusion counts, distance to
the nearest training chip) and <run id>.json (split sizes, settings). Finished runs are skipped,
so the command resumes. `wp7_tables.py` turns the run files into the CSVs and figures under results/.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

import wp7_leakage as L  # noqa: E402

WANDB = dict(project="alphaearth-mangrove-paper", group="wp7")


def load_config(path):
    cfg = yaml.safe_load(Path(path).read_text())
    for k in ("cache_dir", "runs_dir"):
        cfg[k] = str((HERE / cfg[k]).resolve()) if not Path(cfg[k]).is_absolute() else cfg[k]
    return cfg


def run_id(s):
    rid = f"{s['model']}_b{s['block_deg']:g}_ss{s['split_seed']}_ms{s['model_seed']}"
    if s["buffer_km"]:
        rid += f"_buf{s['buffer_km']:g}" + ("_ctrl" if s["control"] else "")
    return rid


def specs(cfg, exp, models):
    out = []
    e = cfg["experiments"][exp]
    for m in models:
        grid = e["torch"] if m in L.TORCH_MODELS else e["sklearn"]
        for b in grid["block_deg"]:
            for ss, ms in grid["seeds"]:
                for buf in grid.get("buffer_km", [0]):
                    for ctrl in ([False, True] if buf else [False]):
                        out.append(dict(exp=exp, model=m, block_deg=float(b), split_seed=int(ss),
                                        model_seed=int(ms), buffer_km=float(buf), control=ctrl))
    return out


def build_roles(df, s, cfg):
    """Roles for one run spec, plus per-test-chip distance to the nearest train/val chip."""
    role, block, origin = L.make_split(df, s["block_deg"], s["split_seed"], cfg["test_frac"],
                                       cfg["val_frac"])
    base = role.copy()
    if s["buffer_km"]:
        buffered = L.apply_buffer(df, base, s["buffer_km"])
        role = buffered
        if s["control"]:
            rng = np.random.default_rng([s["split_seed"], int(s["buffer_km"] * 100), 7])
            role = L.random_drop(df, base, buffered, rng)
    fit = np.isin(role, ["train", "val"])
    dist, overlap = L.nearest_km(df, role == "test", fit)
    return role, origin, dist, overlap


def split_stats(df, role, dist, overlap):
    test = role == "test"
    n = df.groupby("region").size()
    tr = df[role == "train"].groupby("region").size().reindex(n.index, fill_value=0)
    return dict(n_chips=int(len(df)), train_chips=int((role == "train").sum()),
                val_chips=int((role == "val").sum()), test_chips=int(test.sum()),
                dropped_chips=int((role == "drop").sum()),
                test_frac=float(test.mean()),
                test_frac_region_min=float((df[test].groupby("region").size() / n).min()),
                test_frac_region_max=float((df[test].groupby("region").size() / n).max()),
                train_chips_region_min=int(tr.min()), regions_without_train=int((tr == 0).sum()),
                nearest_train_km_median=float(np.median(dist[np.isfinite(dist)])) if np.isfinite(dist).any() else float("inf"),
                nearest_train_km_p10=float(np.quantile(dist[np.isfinite(dist)], 0.1)) if np.isfinite(dist).any() else float("inf"),
                test_chips_overlapping_train=float(overlap.mean()))


DESCRIBE = ("WP7 leakage check: pooled {model}, {block} blocks, test = 20% of each region's chips "
            "by whole blocks (split seed {ss}), model seed {ms}{buf}. Tests whether pooled IoU "
            "depends on how far test chips are from training chips.")


def describe(s):
    block = f"{s['block_deg']:g} deg (~{s['block_deg'] * L.KM_PER_DEG:.0f} km)" if s["block_deg"] else "single-chip"
    buf = ""
    if s["buffer_km"]:
        buf = (f", control: as many train chips dropped at random as a {s['buffer_km']:g} km buffer drops"
               if s["control"] else f", train chips within {s['buffer_km']:g} km of a test chip dropped")
    return DESCRIBE.format(model=s["model"], block=block, ss=s["split_seed"], ms=s["model_seed"], buf=buf)


def one(s, cfg, device=None, wandb=True):
    rid = run_id(s)
    runs = Path(cfg["runs_dir"])
    runs.mkdir(parents=True, exist_ok=True)
    if (runs / f"{rid}.json").exists():
        return rid, "skip"
    t0 = time.time()
    df = L.load_index(cfg["chips_dir"])
    cache = L.ChipCache(cfg["cache_dir"])
    role, origin, dist, overlap = build_roles(df, s, cfg)
    if s["model"] in L.TORCH_MODELS:
        wb = dict(WANDB, name=rid, notes=describe(s), tags=["wp7", s["exp"]]) if wandb else None
        per_chip, info = L.run_torch(cache, df, role, s["model"], s["model_seed"],
                                     runs / "torch" / rid, "pooled", epochs=cfg["epochs"],
                                     device=device, wandb=wb)
    else:
        per_chip, info = L.run_sklearn(cache, df, role, s["model"], s["model_seed"],
                                       cfg["n_train_per_region"], cfg["n_val"])
    per_chip["nearest_train_km"] = dist
    per_chip["overlaps_train"] = overlap
    summ = L.summarise(per_chip)
    meta = dict(run=rid, **s, origin=list(origin), **split_stats(df, role, dist, overlap), **info,
                seconds=round(time.time() - t0, 1), description=describe(s),
                scores=summ.set_index("region")[["mangrove_iou", "balanced_accuracy"]].round(5).to_dict("index"))
    if wandb and s["model"] not in L.TORCH_MODELS:
        from mangrove_embed.wb import log_run
        flat = {f"test/{r}/{k}": v for r, m in meta["scores"].items() for k, v in m.items()}
        log_run(WANDB["project"], None, WANDB["group"], rid, "pooled",
                {k: v for k, v in meta.items() if k != "scores"}, flat, tags=["wp7", s["exp"], s["model"]])
    per_chip.to_parquet(runs / f"{rid}.parquet", index=False)
    (runs / f"{rid}.json").write_text(json.dumps(meta, indent=1))
    return rid, (f"IoU region-mean {meta['scores']['region_mean']['mangrove_iou']:.3f} micro "
                 f"{meta['scores']['micro']['mangrove_iou']:.3f} ({meta['seconds']:.0f}s)")


def _one(args):
    L.limit_resources()
    os.environ.setdefault("WANDB_SILENT", "true")
    return one(*args)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["cache", "splits", "run"])
    ap.add_argument("--config", default=str(HERE / "config.yaml"))
    ap.add_argument("--exp", default="blocks")
    ap.add_argument("--models", nargs="*", default=["logreg"])
    ap.add_argument("--jobs", type=int, default=1, help="parallel processes (sklearn models only)")
    ap.add_argument("--device")
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--limit", type=int, help="only the first N runs (smoke test)")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    L.limit_resources()

    if a.cmd == "cache":
        df = L.load_index(cfg["chips_dir"])
        c = L.build_cache(df, cfg["cache_dir"])
        print(f"{len(c.paths)} chips cached -> {cfg['cache_dir']}  x {c.x.shape}")
        return
    if a.cmd == "splits":
        df = L.load_index(cfg["chips_dir"])
        rows = []
        for exp in cfg["experiments"]:
            seen = set()
            for s in specs(cfg, exp, ["logreg"]):
                key = (s["block_deg"], s["split_seed"], s["buffer_km"], s["control"])
                if key in seen:
                    continue
                seen.add(key)
                role, origin, dist, overlap = build_roles(df, s, cfg)
                rows.append(dict(exp=exp, block_deg=s["block_deg"], split_seed=s["split_seed"],
                                 buffer_km=s["buffer_km"], control=s["control"],
                                 **split_stats(df, role, dist, overlap)))
        out = pd.DataFrame(rows)
        (HERE / "results").mkdir(exist_ok=True)
        out.to_csv(HERE / "results" / "split_geometry.csv", index=False)
        print(out.groupby(["exp", "block_deg", "buffer_km", "control"]).mean(numeric_only=True)
              .drop(columns=["split_seed", "n_chips"]).round(3).to_string())
        return

    todo = specs(cfg, a.exp, a.models)[: a.limit]
    sk = [s for s in todo if s["model"] not in L.TORCH_MODELS]
    th = [s for s in todo if s["model"] in L.TORCH_MODELS]
    print(f"{len(sk)} sklearn runs, {len(th)} torch runs")
    wandb = not a.no_wandb
    if a.jobs > 1 and sk:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(a.jobs) as ex:
            futs = [ex.submit(_one, (s, cfg, None, wandb)) for s in sk]
            for f in as_completed(futs):
                print(*f.result(), flush=True)
    else:
        for s in sk:
            print(*one(s, cfg, None, wandb), flush=True)
    for s in th:
        print(*one(s, cfg, a.device, wandb), flush=True)


if __name__ == "__main__":
    main()
