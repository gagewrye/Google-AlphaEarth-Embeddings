"""
WP4: leave-one-region-out over every region, several seeds, resumable fold by fold.

Each fold is one call into the package's own LORO code, so splits and settings are exactly those
of `mangrove compare-pixel` (knn, logreg, pixel_mlp) and `mangrove train-seg` / `bench` (the rest):

  knn                    compare-pixel knn       k=5, cosine
  logreg                 compare-pixel logreg    715 params
  pixel_mlp              compare-pixel mlp       sklearn 128-64, no BatchNorm / dropout
  mlp_h128-64            train-seg --model mlp --mlp-hidden 128,64
  mlp_h128-64_bn_do0.1   ... --mlp-norm --mlp-dropout 0.1     (the regularized MLP)
  fcn_rf1                train-seg --model fcn --fcn-dilations 0,0,0,0,0   (per-pixel FCN, 10 m)
  fcn_rf63               train-seg --model fcn                             (dilated FCN, 630 m)
  segformer              train-seg                                         (SegFormer-B0)

Train sets
  all11   hold out one region, train on the other 10 (the WP4 deliverable)
  orig4   the README's protocol: only Everglades, Jamaica, Mekong and Sundarbans exist; hold out
          one, train on the other 3. Control for the README comparison.

Folds run in the order given: seeds outermost, then models, then held-out regions, so a queue of
cheap models finishes for every region before an expensive one starts. A fold whose
holdout_<region>.json exists is skipped. Wall time, commit and date of each fold go to
<results_dir>/timing.csv.

  python wp/4_loro/run_loro.py --config wp/4_loro/config.yaml --models knn logreg pixel_mlp \
      --seeds 0 1 2 --wandb
"""
import argparse
import csv
import datetime
import logging
import os
import subprocess
import time
from dataclasses import replace
from pathlib import Path

# The PC is shared: the whole queue stays within CPU_CAP cores (BLAS/OpenMP threads, kNN n_jobs
# and DataLoader workers all count). Set before numpy / torch are imported.
CPU_CAP = int(os.environ.get("WP4_THREADS", 3))   # e.g. 1 for the GPU job + 2 for a CPU job
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = str(CPU_CAP)
os.environ.setdefault("WANDB_INIT_TIMEOUT", "300")
LOADER_WORKERS = 0     # chips come from an uncompressed memmap cache, read in the main process

log = logging.getLogger("wp4")


def apply_caps():
    """Below-normal priority (inherited by DataLoader workers), capped threads, and kNN without
    its n_jobs=-1 (BLAS already uses CPU_CAP threads; predictions are unchanged)."""
    if os.name == "nt":
        import ctypes
        k = ctypes.windll.kernel32
        k.SetPriorityClass(k.GetCurrentProcess(), 0x00004000)   # BELOW_NORMAL_PRIORITY_CLASS
    else:
        os.nice(5)
    from mangrove_embed import pixel
    if not getattr(pixel.make, "_wp4_capped", False):
        make = pixel.make

        def capped(name, seed=0):
            m = make(name, seed)
            if name == "knn":
                m.set_params(n_jobs=1)
            return m
        capped._wp4_capped = True
        pixel.make = capped

ORIG4 = ("everglades", "jamaica", "mekong", "sundarbans")
PIXEL = {"knn": "knn", "logreg": "logreg", "pixel_mlp": "mlp"}   # ours -> compare-pixel's name
SEG = {
    "mlp_h128-64": dict(model="mlp", mlp_hidden=(128, 64)),
    "mlp_h128-64_bn_do0.1": dict(model="mlp", mlp_hidden=(128, 64), mlp_norm=True, mlp_dropout=0.1),
    "fcn_rf1": dict(model="fcn", fcn_dilations=(0, 0, 0, 0, 0)),
    "fcn_rf63": dict(model="fcn", fcn_dilations=(1, 2, 4, 8, 16)),
    "segformer": dict(model="segformer"),
}
MODELS = list(PIXEL) + list(SEG)
DESCRIBE = {
    "knn": "kNN k=5 cosine on chip pixels",
    "logreg": "logistic regression on chip pixels",
    "pixel_mlp": "sklearn MLP 128-64 on chip pixels, no BatchNorm or dropout",
    "mlp_h128-64": "per-pixel MLP 128-64 (1x1 convs), no regularization",
    "mlp_h128-64_bn_do0.1": "per-pixel MLP 128-64 with BatchNorm and dropout 0.1",
    "fcn_rf1": "per-pixel FCN (all 1x1 blocks, 10 m receptive field)",
    "fcn_rf63": "dilated FCN, 630 m receptive field",
    "segformer": "SegFormer-B0, ADE-pretrained, 64-band stem",
}
WB_PROJECT, WB_GROUP = "alphaearth-mangrove-paper", "wp4"
TIMING_COLS = ["train_set", "model", "folder", "seed", "region", "seconds", "device", "commit",
               "date"]


def use_chip_cache(chips_dir, cache_dir):
    """Serve train-seg's chips from one uncompressed float16 memmap instead of 3,300 compressed
    npz files. Decompressing those every epoch, not the GPU, set the fold time (18 min for every
    model, MLP and SegFormer alike). Values, dtype conversion and augmentation are unchanged."""
    import json
    import numpy as np
    import torch
    from mangrove_embed.seg import train as seg
    cache_dir = Path(cache_dir)
    paths = list(seg.load_index(chips_dir).path)
    meta = cache_dir / "paths.json"
    if not meta.exists() or json.loads(meta.read_text()) != paths:
        cache_dir.mkdir(parents=True, exist_ok=True)
        d0 = np.load(paths[0])
        x = np.lib.format.open_memmap(cache_dir / "x.npy", "w+", d0["x"].dtype,
                                      (len(paths), *d0["x"].shape))
        y = np.lib.format.open_memmap(cache_dir / "y.npy", "w+", d0["y"].dtype,
                                      (len(paths), *d0["y"].shape))
        for i, p in enumerate(paths):
            d = np.load(p)
            x[i], y[i] = d["x"], d["y"]
        x.flush(); y.flush()
        del x, y
        meta.write_text(json.dumps(paths))
        log.info("chip cache: %d chips -> %s", len(paths), cache_dir)
    X = np.load(cache_dir / "x.npy", mmap_mode="r")
    Y = np.load(cache_dir / "y.npy", mmap_mode="r")
    index = {p: i for i, p in enumerate(paths)}

    def getitem(self, i):   # ChipDataset.__getitem__ with the np.load swapped for the memmap
        j = index[self.paths[i]]
        x = torch.from_numpy(np.asarray(X[j]).astype(np.float32))
        y = np.asarray(Y[j]).astype(np.int64)
        y = torch.from_numpy(np.where(y == seg.IGNORE, seg.IGNORE, y - 1))
        if self.augment:
            k = int(torch.randint(0, 4, ()))
            x, y = torch.rot90(x, k, (1, 2)), torch.rot90(y, k, (0, 1))
            if torch.rand(()) < 0.5:
                x, y = x.flip(2), y.flip(1)
        return x.contiguous(), y.contiguous()
    seg.ChipDataset.__getitem__ = getitem


def _retry(fn, what, tries=3, wait_s=60, fatal=True):
    """W&B and the shared GPU fail now and then; a fold should not take the queue down."""
    for i in range(tries):
        try:
            return fn()
        except Exception as e:   # noqa: BLE001
            log.warning("%s failed (%d/%d): %s", what, i + 1, tries, str(e)[:300])
            if i + 1 == tries:
                if fatal:
                    raise
                return None
            time.sleep(wait_s)


def pixel_folder(model, seed):
    """compare-pixel's folder name (seed 0 is unsuffixed there)."""
    return f"pixel_{PIXEL[model]}" + (f"_s{seed}" if seed else "")


def seg_config(model, seed, chips_dir, out_dir, **overrides):
    from mangrove_embed.seg.train import TrainConfig
    tc = TrainConfig(chips_dir=str(chips_dir), out_dir=str(out_dir), seed=seed, name_seed=True,
                     workers=LOADER_WORKERS)
    return replace(tc, **SEG[model], **overrides)


def folder_of(model, seed):
    if model in PIXEL:
        return pixel_folder(model, seed)
    from mangrove_embed.seg.train import run_name
    return run_name(seg_config(model, seed, "", ""), "loro")


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=Path(__file__).parent).stdout.strip()
    except OSError:
        return ""


def _record(results_dir, **row):
    path = Path(results_dir) / "timing.csv"
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=TIMING_COLS)
        if new:
            w.writeheader()
        w.writerow(row)


def wait_for_gpu(min_free_mb, poll_s=60):
    """Block until the GPU has min_free_mb free (it is shared). No-op without nvidia-smi."""
    while min_free_mb:
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free",
                                  "--format=csv,noheader,nounits"], capture_output=True, text=True)
            free = int(out.stdout.split()[0])
        except (OSError, ValueError, IndexError):
            return
        if free >= min_free_mb:
            return
        log.info("GPU has %d MB free, need %d; waiting", free, min_free_mb)
        time.sleep(poll_s)


def run_queue(chips_dir, results_dir, models, seeds, train_set="all11", holdouts=None, wandb=False,
              min_free_mb=0, n_train=30_000, n_test=100_000, limit_hours=None, **seg_overrides):
    """Run every missing (seed, model, held-out region) fold. Returns the number of folds run.
    limit_hours: stop starting new GPU folds once this many GPU hours are logged in timing.csv."""
    from mangrove_embed import pixel
    from mangrove_embed.seg import train as seg
    from mangrove_embed.wb import log_run, metric_summary

    regions = sorted(seg.load_index(chips_dir).region.unique())
    if train_set == "orig4":
        regions = [r for r in regions if r in ORIG4]
    elif train_set != "all11":
        raise ValueError(train_set)
    targets = [r for r in regions if not holdouts or r in holdouts]
    out_dir = Path(results_dir) / "runs" / train_set
    out_dir.mkdir(parents=True, exist_ok=True)
    commit, n_run = git_commit(), 0
    restrict = regions if train_set == "orig4" else None

    for seed in seeds:
        for model in models:
            folder = folder_of(model, seed)
            for r in targets:
                if (out_dir / folder / f"holdout_{r}.json").exists():
                    continue
                note = (f"WP4 LORO {train_set}: {DESCRIBE[model]}; hold out {r}, train on the "
                        f"other {len(regions) - 1} regions, seed {seed}")
                t0 = time.time()
                if model in PIXEL:
                    device = "cpu"
                    res = pixel.run(str(chips_dir), str(out_dir), [PIXEL[model]], holdout=r,
                                    n_train_per_region=n_train, n_test=n_test, seed=seed,
                                    regions=restrict)
                    if wandb:
                        row = res[PIXEL[model]].iloc[0].to_dict()
                        m = {k: v for k, v in row.items() if k not in ("protocol", "region")}
                        summ = metric_summary({r: m})
                        summ.update({f"test/{k}": v for k, v in m.items()})
                        _retry(lambda: log_run(
                            WB_PROJECT, None, WB_GROUP, f"{train_set}/{folder}/holdout_{r}", "loro",
                            dict(model=model, seed=seed, holdout=r, train_set=train_set,
                                 n_train_per_region=n_train, description=note),
                            summ, tags=["wp4", train_set, model]), "W&B log", fatal=False)
                else:
                    if limit_hours is not None and gpu_hours(results_dir) >= limit_hours:
                        log.warning("GPU budget of %.1f h reached; stopping before %s s%d %s",
                                    limit_hours, model, seed, r)
                        return n_run
                    wait_for_gpu(min_free_mb)
                    import torch
                    torch.set_num_threads(1 if seg_overrides.get("workers", LOADER_WORKERS) else CPU_CAP)
                    tc = seg_config(model, seed, chips_dir, out_dir, **seg_overrides)
                    if wandb:
                        tc = replace(tc, wandb=True, wandb_project=WB_PROJECT, wandb_group=WB_GROUP,
                                     wandb_name=f"{train_set}/{folder}", wandb_notes=note,
                                     wandb_tags=("wp4", train_set, model))
                    _retry(lambda: seg.run(tc, "loro", r, restrict), f"{folder} {r}")
                    device = str(seg._device(tc))
                    ckpt = out_dir / folder / f"holdout_{r}_best.pt"
                    if ckpt.exists():   # nothing downstream reads it; 33 folds x 8 models add up
                        ckpt.unlink()
                _record(results_dir, train_set=train_set, model=model, folder=folder, seed=seed,
                        region=r, seconds=round(time.time() - t0, 1), device=device, commit=commit,
                        date=datetime.date.today().isoformat())
                n_run += 1
    return n_run


def gpu_hours(results_dir):
    path = Path(results_dir) / "timing.csv"
    if not path.exists():
        return 0.0
    with open(path, newline="") as f:
        return sum(float(r["seconds"]) for r in csv.DictReader(f)
                   if r["device"].startswith("cuda")) / 3600


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", default=str(Path(__file__).parent / "config.yaml"))
    ap.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--train-set", choices=["all11", "orig4"], default="all11")
    ap.add_argument("--holdouts", nargs="*", help="only these held-out regions (default: all)")
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--min-free-mb", type=int, default=8000,
                    help="wait until the shared GPU has this much free memory before a GPU fold")
    ap.add_argument("--limit-hours", type=float,
                    help="stop starting GPU folds once timing.csv holds this many GPU hours")
    ap.add_argument("--no-cache", action="store_true",
                    help="read the npz chips directly, with DataLoader workers (slow)")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--loader-workers", type=int)
    ap.add_argument("--device")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")
    from mangrove_embed import config
    apply_caps()
    cfg = config.load(a.config)
    if not a.no_cache and set(a.models) & set(SEG):
        use_chip_cache(f"{cfg.data_dir}/chips", Path(__file__).parent / "data" / "chips_cache")
    elif a.loader_workers is None:
        a.loader_workers = max(CPU_CAP - 1, 0)
    over = {k: v for k, v in dict(epochs=a.epochs, workers=None if a.loader_workers is None else min(a.loader_workers, max(CPU_CAP - 1, 0)),
                                  device=a.device).items() if v is not None}
    n = run_queue(f"{cfg.data_dir}/chips", cfg.results_dir, a.models, a.seeds, a.train_set,
                  a.holdouts, a.wandb, a.min_free_mb, limit_hours=a.limit_hours, **over)
    print(f"ran {n} folds; GPU hours logged so far: {gpu_hours(cfg.results_dir):.2f}")


if __name__ == "__main__":
    main()
