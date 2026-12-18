"""Land-cover training on a public dataset: WP9's train8.py with the class list taken from config.

NOT RUN IN WP10 (no training in this work package). It is here so the prepared FLAIR-HUB tiles can
go through the same path as WP9's 8-class runs:

    python -m pubdrone.train_lc --split dept_fold0 --arm drone_ae --seed 0 [--classes coarse]

Differences from WP9 fusion/train8.py (everything else is the same code, copied):
  - classes: config `classes` (15 official FLAIR-HUB classes) or, with --classes coarse, the 11
    coarse classes, mapped from the stored labels by config `coarse.lut` on the fly;
  - splits come from data_dir/splits.json (pubdrone.splits) and list chunk names, as WP9's splits8;
  - data.py and model.py are the WP9 copies in this package (wp9_data.py, wp9_model.py);
  - results/runs_lc/<name>.json and data_dir/ckpt_lc/<name>.pt.
"""
import argparse
import json
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from .common import IGNORE, git_commit, load_config
from .wp9_data import AuxStore, Tiles, finish
from .wp9_model import build, multiclass_loss

# --- copied from WP9 fusion/train.py ---------------------------------------------------------
SHIFT_DIRS = [(1, 0), (-1, 0), (0, 1), (0, -1)]
DATE_TAGS = [-2, -1, 1, 2, "off"]
AUX_CH = dict(s2=13, ae=64, aem=64, ae3=192)   # aem / ae3: WP9 multi-year AlphaEarth inputs


def seed_worker(seed, k):
    np.random.seed(seed * 1000 + k)


def variants_for(inputs, shift_px):
    """[(name, spec)] of the evaluation variants for an arm's inputs."""
    if not inputs:
        return [("base", {})]
    out = [("base", {}), ("shuffle", {i: ("flight", (0, 0), True) for i in inputs})]
    if len(inputs) > 1:
        out += [(f"shuffle:{i}", {i: ("flight", (0, 0), True)}) for i in inputs]
    for i in inputs:
        for m in shift_px:
            out += [(f"shift:{i}:{dx * m},{dy * m}", {i: ("flight", (dx * m, dy * m), False)}) for dx, dy in SHIFT_DIRS]
        out += [(f"date:{i}:{t}", {i: (t, (0, 0), False)}) for t in DATE_TAGS if not (i == "ae" and t == "off")]
    return out
# ----------------------------------------------------------------------------------------------


def variants8(inputs, shift_px):
    out = variants_for(inputs, shift_px)
    if inputs:
        extra = [("mean", {i: ("mean", (0, 0), False) for i in inputs})]
        if len(inputs) > 1:
            extra += [(f"mean:{i}", {i: ("mean", (0, 0), False)}) for i in inputs]
        out = out[:1] + extra + out[1:]
    return out


def class_list(cfg, which):
    """(class names, lut over stored label values or None)."""
    if which == "coarse":
        lut = np.full(256, IGNORE, np.int64)
        lut[:len(cfg["coarse"]["lut"])] = cfg["coarse"]["lut"]
        return cfg["coarse"]["classes"], lut
    return cfg["classes"], None


def class_weights(train, K, lut=None, power=0.5):
    """(pixel share)^-power per class over the training tiles (0 for a class with no training pixel)."""
    px = np.zeros(K)
    for c, root in train.roots.items():
        v = np.array(json.loads((root / "meta.json").read_text())["tile_class_px"], float)
        if lut is None:
            px += v[:K]
        else:
            for i, n in enumerate(v):
                if lut[i] != IGNORE:
                    px[lut[i]] += n
    share = px / px.sum()
    w = np.where(px > 0, share.clip(1e-3) ** -power, 0)
    return w / (share * w).sum(), px


@torch.no_grad()
def evaluate(model, ds, n_variants, K, device, lut=None, batch=16, workers=4):
    """{site: int64 [V, K, K]} confusion matrices (rows = truth)."""
    model.eval()
    sites = sorted({ds.site_of(i) for i in range(len(ds))})
    cm = {s: torch.zeros(n_variants, K * K, dtype=torch.long, device=device) for s in sites}
    early = getattr(model, "fusion", "") == "early" and model.aux_ch
    lut_t = torch.as_tensor(lut, device=device) if lut is not None else None
    for x, y, aux, _, idx in DataLoader(ds, batch_size=batch, num_workers=workers, shuffle=False):
        x, y, aux = finish(x.to(device), False), y.to(device).long(), aux.to(device)
        if lut_t is not None:
            y = lut_t[y]
        site_b = [ds.site_of(int(i)) for i in idx]
        with torch.autocast("cuda", enabled=device.type == "cuda"):
            feats = None if early else model.encode(x)
            for v in range(n_variants):
                pred = (model(x, aux[:, v]) if early else model.decode(feats, aux[:, v])).argmax(1)
                for s in set(site_b):
                    m = torch.tensor([b == s for b in site_b], device=device)
                    yy, pp = y[m], pred[m]
                    ok = yy != IGNORE
                    cm[s][v] += torch.bincount(yy[ok] * K + pp[ok], minlength=K * K)
    return {s: c.view(n_variants, K, K).cpu().numpy() for s, c in cm.items()}


def iou_from(cm, min_px=1):
    cm = np.asarray(cm, float)
    tp = np.diag(cm)
    iou = tp / np.maximum(cm.sum(0) + cm.sum(1) - tp, 1)
    return np.where(cm.sum(1) >= min_px, iou, np.nan)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config")
    ap.add_argument("--split", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fusion", default=None)
    ap.add_argument("--classes", choices=["official", "coarse"], default="official")
    ap.add_argument("--shuffle-train", action="store_true")
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    fusion = a.fusion or cfg["fusion"]
    inputs = cfg["arms"][a.arm]
    CLASSES, lut = class_list(cfg, a.classes)
    K = len(CLASSES)
    name = "_".join(["resnet18", f"lc{K}", a.arm] + ([fusion] if inputs else []) + (["shuftrain"] if a.shuffle_train else [])
                    + [a.split, f"s{a.seed}"])
    out = Path(cfg["results_dir"]) / "runs_lc" / f"{name}.json"
    if out.exists() and not a.force:
        print(f"{name}: done already")
        return
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = Path(cfg["data_dir"])
    chunks = json.loads((data / "chunks8.json").read_text())
    by_name = {c["name"]: c for c in chunks}
    test_names = list(cfg["splits8"][a.split]["test"])
    train_names = [n for n in cfg["splits8"][a.split].get("train") or by_name if n not in test_names]
    assert not set(train_names) & set(test_names) and set(train_names + test_names) <= set(by_name)
    store = AuxStore(data, [by_name[n] for n in train_names], cfg["sites"], inputs)
    test_store = AuxStore(data, [by_name[n] for n in test_names], cfg["sites"], inputs, ["flight"] + DATE_TAGS)
    norm = {i: store.stats(train_names, i) for i in inputs}
    train = Tiles(data, train_names, inputs, store, norm, True, cfg["crop"], shuffle_aux=a.shuffle_train, sub="tiles8")
    variants = variants8(inputs, cfg["shift_px"])
    test = Tiles(data, test_names, inputs, test_store, norm, False, variants=[v for _, v in variants],
                 max_per_chunk=cfg.get("eval_tiles_per_chunk"), sub="tiles8")
    available = {s: {n: all(spec[i][0] == "mean" or test_store.has(c, i, spec[i][0]) for i in spec for c in test_names
                            if by_name[c]["site"] == s) for n, spec in variants} for s in cfg["sites"]}
    site = np.array([train.site_of(i) for i in range(len(train))])
    w = np.zeros(len(train))
    for s in np.unique(site):
        w[site == s] = 1 / (site == s).sum()
    workers = cfg["workers"]
    loader = DataLoader(train, batch_size=cfg["batch"], sampler=WeightedRandomSampler(w.tolist(), cfg["crops_per_epoch"], replacement=True),
                        num_workers=workers, drop_last=True, pin_memory=True, persistent_workers=workers > 0,
                        worker_init_fn=partial(seed_worker, a.seed))
    weights, train_px = class_weights(train, K, lut)
    model = build("resnet18", sum(AUX_CH[i] for i in inputs), fusion, cfg.get("pretrained", True), n_out=K).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg["lr"], total_steps=cfg["epochs"] * len(loader), pct_start=0.05, anneal_strategy="cos")
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    wt = torch.tensor(weights, dtype=torch.float32, device=device)
    lut_t = torch.as_tensor(lut, device=device) if lut is not None else None
    what = {"drone": "aerial RGB only (baseline)", "drone_s2": "aerial + Sentinel-2", "drone_ae": "aerial + AlphaEarth",
            "drone_both": "aerial + Sentinel-2 + AlphaEarth"}.get(a.arm, a.arm)
    notes = (f"WP10 FLAIR-HUB land cover ({K} classes): {what}{', ' + fusion + ' fusion' if inputs else ''}"
             f"{', satellite input shuffled between tiles in training (capacity control)' if a.shuffle_train else ''}; "
             f"resnet18, split {a.split}, seed {a.seed}.")
    run = None
    if not a.no_wandb:
        import wandb
        run = wandb.init(project=cfg["wandb_project"], group=cfg["wandb_group"], name=name, notes=notes,
                         config=dict(task=f"lc{K}", arm=a.arm, inputs=inputs, fusion=fusion if inputs else "none", split=a.split,
                                     seed=a.seed, shuffle_train=a.shuffle_train, epochs=cfg["epochs"], crops_per_epoch=cfg["crops_per_epoch"],
                                     batch=cfg["batch"], lr=cfg["lr"], n_train_tiles=len(train), n_test_tiles=len(test),
                                     class_weights=dict(zip(CLASSES, weights.round(3).tolist())), commit=git_commit()))
    print(f"=== {name}: {len(train)} train tiles, {len(test)} test tiles, {len(variants)} variants", flush=True)
    epoch_s = []
    for ep in range(cfg["epochs"]):
        model.train()
        t0, tot = time.time(), 0.0
        for x, y, aux in loader:
            x, y, aux = finish(x.to(device, non_blocking=True), True), y.to(device).long(), aux.to(device)
            if lut_t is not None:
                y = lut_t[y]
            with torch.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(x, aux)
            loss = multiclass_loss(logits, y, wt)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += float(loss.detach())
        epoch_s.append(time.time() - t0)
        print(f"{name} epoch {ep + 1}: loss {tot / len(loader):.4f}, {epoch_s[-1]:.0f} s", flush=True)
        if run:
            run.log({"epoch": ep + 1, "train/loss": tot / len(loader), "train/epoch_s": epoch_s[-1]})
    (data / "ckpt_lc").mkdir(exist_ok=True)
    torch.save(model.state_dict(), data / "ckpt_lc" / f"{name}.pt")
    t_eval = time.time()
    cm = evaluate(model, test, len(variants), K, device, lut, cfg["batch"], workers)
    res = dict(name=name, arm=a.arm, inputs=inputs, fusion=fusion if inputs else "none", split=a.split, seed=a.seed,
               shuffle_train=a.shuffle_train, train_chunks=train_names, test_chunks=test_names, classes=CLASSES,
               variants=[n for n, _ in variants], available=available, class_weights=weights.tolist(), train_class_px=train_px.tolist(),
               confusion={s: c.tolist() for s, c in cm.items()}, epoch_s=epoch_s, eval_s=time.time() - t_eval,
               commit=git_commit(), date=time.strftime("%Y-%m-%d"), n_params=sum(p.numel() for p in model.parameters()))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res))
    flat = {}
    for s, c in cm.items():
        iou = iou_from(c[0])
        print(f"{name} {s}: mIoU(present) {np.nanmean(iou):.4f}", flush=True)
        flat.update({f"test/{s}/base/iou/{n}": float(v) for n, v in zip(CLASSES, iou) if not np.isnan(v)})
        flat[f"test/{s}/base/miou_present"] = float(np.nanmean(iou))
    if run:
        run.summary.update(flat)
        run.finish()


if __name__ == "__main__":
    main()
