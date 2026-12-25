"""Step 4: train one arm on one split and score it, with every evaluation-time control.

    python -m fusion.train --split loso_la_paz --arm drone_ae --seed 0

Arms differ only in the satellite input (config `arms`); splits, schedule, augmentation and loss
are the same for all. The final epoch is scored (no model selection on test data). Scored once
per run, on a fixed subset of each held-out chunk's tiles, whole 512 px tiles at 0.1 m:

  base                         the inputs as they should be
  shuffle[:input]              satellite map of a different tile (all inputs, or one)
  shift:<input>:<dx>,<dy>      that input read dx, dy satellite pixels off (1 and 2 px, four directions)
  date:<input>:<tag>           that input from another year (-2..+2) or, for s2, the off-season window

Writes results/runs/<name>.json (pixel counts and metrics per site and variant; per-chunk counts;
edge / interior, canopy-cover and hand-class breakdowns for `base`) and data/ckpt/<name>.pt.
W&B gets scalars only.
"""
import argparse
import json
import os
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from .common import IGNORE, counts_to_metrics, git_commit, load_config
from .data import AuxStore, Tiles, edge_mask, finish
from .model import build, jaccard_bce

SHIFT_DIRS = [(1, 0), (-1, 0), (0, 1), (0, -1)]
DATE_TAGS = [-2, -1, 1, 2, "off"]
AUX_CH = dict(s2=13, ae=64, aem=64, ae3=192)   # aem / ae3: multi-year AlphaEarth (data.AuxStore)
COVER_BINS = [("none", -1, 0), ("sparse", 0, 0.2), ("mixed", 0.2, 0.8), ("dense", 0.8, 1.01)]


def seed_worker(seed, k):
    np.random.seed(seed * 1000 + k)


def make_splits(chunks, cfg):
    """{split: (train chunk names, test chunk names)}. LOSO per site, plus `within`: the chunks
    listed in config `within_holdout` (whole spatial clusters) held out of every site at once."""
    names = [c["name"] for c in chunks]
    out = {}
    for s in cfg["sites"]:
        test = [c["name"] for c in chunks if c["site"] == s]
        out[f"loso_{s}"] = ([n for n in names if n not in test], test)
    held = [n for v in cfg.get("within_holdout", {}).values() for n in v]
    out["within"] = ([n for n in names if n not in held], held)
    return out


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


def confusion(pred, y, mask=None):
    """[tp, fp, fn, tn] over labelled pixels (and mask)."""
    v = y != IGNORE
    if mask is not None:
        v = v & mask
    g = y == 1
    return torch.stack([(pred & g & v).sum(), (pred & ~g & v).sum(), (~pred & g & v).sum(), (~pred & ~g & v).sum()])


@torch.no_grad()
def evaluate(model, ds, names, device, batch=16, workers=4, edge_px=10, amp=True):
    """Counts per site and variant, and the base-variant breakdowns. names: variant names of ds.variants."""
    model.eval()
    sites = sorted({ds.site_of(i) for i in range(len(ds))})
    cnt = {s: torch.zeros(len(names), 4, dtype=torch.long, device=device) for s in sites}
    strata = {s: {k: torch.zeros(4, dtype=torch.long, device=device) for k in ["edge", "interior"] + [b[0] for b in COVER_BINS]}
              for s in sites}
    cls_fp = {s: torch.zeros(9, 2, dtype=torch.long, device=device) for s in sites}      # per hand class: predicted mangrove, total
    chunk = {}
    early = (getattr(model, "fusion", "") == "early" and model.aux_ch) or getattr(model, "aux_in_encoder", False)
    loader = DataLoader(ds, batch_size=batch, num_workers=workers, shuffle=False)
    for x, y, aux, cls, idx in loader:
        x, y, aux, cls = finish(x.to(device), False), y.to(device).long(), aux.to(device), cls.to(device).long()
        site_b = [ds.site_of(int(i)) for i in idx]
        with torch.autocast("cuda", enabled=amp and device.type == "cuda"):
            feats = None if early else model.encode(x)
            for v in range(len(names)):
                a = aux[:, v]
                logits = model(x, a) if early else model.decode(feats, a)
                pred = logits[:, 0] > 0
                for s in set(site_b):
                    m = torch.tensor([b == s for b in site_b], device=device)
                    cnt[s][v] += confusion(pred[m], y[m])
                    if v:
                        continue
                    e = edge_mask(y[m], edge_px)
                    strata[s]["edge"] += confusion(pred[m], y[m], e)
                    strata[s]["interior"] += confusion(pred[m], y[m], ~e)
                    lab = y[m] != IGNORE
                    frac = ((y[m] == 1).sum((1, 2)) / lab.sum((1, 2)).clamp_min(1)).float()
                    for k, lo, hi in COVER_BINS:
                        t = (frac > lo) & (frac <= hi)
                        if t.any():
                            strata[s][k] += confusion(pred[m][t], y[m][t])
                    neg = (y[m] == 0)
                    c = cls[m]
                    cls_fp[s][:, 0] += torch.bincount(c[neg & pred[m]], minlength=9)[:9]
                    cls_fp[s][:, 1] += torch.bincount(c[neg], minlength=9)[:9]
                if not v:
                    for b, i in enumerate(idx):
                        name = ds.index[int(i)][0]
                        chunk[name] = chunk.get(name, 0) + confusion(pred[b], y[b]).cpu().numpy()
    out = {"sites": {}, "chunks": {k: v.tolist() for k, v in chunk.items()}}
    total = torch.zeros(len(names), 4, dtype=torch.long, device=device)
    for s in sites:
        total += cnt[s]
        out["sites"][s] = dict(
            variants={n: dict(counts=cnt[s][v].tolist(), **counts_to_metrics(*cnt[s][v].tolist())) for v, n in enumerate(names)},
            strata={k: dict(counts=c.tolist(), **counts_to_metrics(*c.tolist())) for k, c in strata[s].items()},
            class_fp={str(k): cls_fp[s][k].tolist() for k in range(9) if int(cls_fp[s][k, 1])})
    out["sites"]["overall"] = dict(
        variants={n: dict(counts=total[v].tolist(), **counts_to_metrics(*total[v].tolist())) for v, n in enumerate(names)})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config")
    ap.add_argument("--split", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fusion", default=None, help="bottleneck | film | early (default: config)")
    ap.add_argument("--arch", default="resnet18", choices=["resnet18", "segformer"])
    ap.add_argument("--shuffle-train", action="store_true", help="capacity control: train with the satellite map of a random tile")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--crops", type=int)
    ap.add_argument("--batch", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--bce-weight", type=float, default=1.0, help="0 = Jaccard loss only")
    ap.add_argument("--fusion-lr-mult", type=float, default=1.0, help="learning rate of the fusion block (and of low-rank updates and "
                    "satellite projections) as a multiple of --lr")
    ap.add_argument("--lora", type=int, default=0, help="SegFormer: rank of low-rank updates on every encoder block (needed by --fusion clora)")
    ap.add_argument("--lora-on", default="all", help="which encoder linear layers get the low-rank updates: all, attn, mlp")
    ap.add_argument("--freeze", action="store_true", help="SegFormer: the encoder's pretrained weights do not train")
    ap.add_argument("--variants", default="", help="comma list of evaluation variants to keep (default all), e.g. base,shuffle")
    ap.add_argument("--aux-dropout", type=float, default=0.0,
                    help="share of training crops whose satellite input is replaced by its mean (zeros after standardising)")
    ap.add_argument("--name")
    ap.add_argument("--note", default="")
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    default_epochs = cfg["epochs"]
    for k, v in (("epochs", a.epochs), ("crops_per_epoch", a.crops), ("batch", a.batch), ("lr", a.lr)):
        if v is not None:
            cfg[k] = v
    fusion = a.fusion or cfg["fusion"]
    inputs = cfg["arms"][a.arm]
    name = a.name or "_".join([a.arch, a.arm] + ([fusion] if inputs else []) + (["shuftrain"] if a.shuffle_train else [])
                              + ([f"lora{a.lora}{a.lora_on if a.lora_on != 'all' else ''}"] if a.lora else []) + (["frz"] if a.freeze else [])
                              + ([f"fuselr{a.fusion_lr_mult:g}"] if a.fusion_lr_mult != 1 else [])
                              + ([f"drop{a.aux_dropout:g}"] if a.aux_dropout else [])
                              + ([f"ep{cfg['epochs']}"] if cfg["epochs"] != default_epochs else []) + [a.split, f"s{a.seed}"])
    out = Path(cfg["results_dir"]) / "runs" / f"{name}.json"
    if out.exists() and not a.force:
        print(f"{name}: done already")
        return
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = Path(cfg["data_dir"])
    chunks = json.loads((data / "chunks.json").read_text())
    train_names, test_names = make_splits(chunks, cfg)[a.split]
    by_name = {c["name"]: c for c in chunks}
    store = AuxStore(data, [by_name[n] for n in train_names], cfg["sites"], inputs)
    test_store = AuxStore(data, [by_name[n] for n in test_names], cfg["sites"], inputs, ["flight"] + DATE_TAGS)
    norm = {i: store.stats([n for n in train_names if store.has(n, i, "flight")], i) for i in inputs}
    train = Tiles(data, train_names, inputs, store, norm, True, cfg["crop"], shuffle_aux=a.shuffle_train)
    variants = variants_for(inputs, cfg["shift_px"])
    if a.variants:
        variants = [v for v in variants if v[0] in a.variants.split(",")]
    test = Tiles(data, test_names, inputs, test_store, norm, False, variants=[v for _, v in variants],
                 max_per_chunk=cfg["eval_tiles_per_chunk"])
    # date variants a site has no raster for fall back to the flight year: record which are real
    available = {s: {n: all(test_store.has(c, i, spec[i][0]) for i in spec for c in test_names if by_name[c]["site"] == s)
                     for n, spec in variants} for s in cfg["sites"]}

    # each training site gets the same share of every epoch; tiles are uniform within a site
    site = np.array([train.site_of(i) for i in range(len(train))])
    w = np.zeros(len(train))
    for s in np.unique(site):
        w[site == s] = 1 / (site == s).sum()
    sampler = WeightedRandomSampler(w.tolist(), cfg["crops_per_epoch"], replacement=True)
    workers = cfg["workers"]

    loader = DataLoader(train, batch_size=cfg["batch"], sampler=sampler, num_workers=workers, drop_last=True,
                        pin_memory=True, persistent_workers=workers > 0, worker_init_fn=partial(seed_worker, a.seed))
    aux_ch = sum(AUX_CH[i] for i in inputs)
    model = build(a.arch, aux_ch, fusion, cfg.get("pretrained", True), lora=a.lora, freeze=a.freeze, lora_on=a.lora_on).to(device)
    new = lambda n: n.startswith(("fuse.", "aux_proj.")) or "lora_" in n
    fuse = [p for n, p in model.named_parameters() if new(n) and p.requires_grad]
    rest = [p for n, p in model.named_parameters() if not new(n) and p.requires_grad]
    groups = [dict(params=rest, lr=cfg["lr"])] + ([dict(params=fuse, lr=cfg["lr"] * a.fusion_lr_mult)] if fuse else [])
    opt = torch.optim.AdamW(groups, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps = cfg["epochs"] * len(loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [g["lr"] for g in groups], total_steps=steps, pct_start=0.05, anneal_strategy="cos")
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    what = {"drone": "drone RGB only (baseline)", "drone_s2": "drone + Sentinel-2", "drone_ae": "drone + AlphaEarth",
            "drone_both": "drone + Sentinel-2 + AlphaEarth", "drone_ae3": "drone + AlphaEarth 3-year stack (Y-1, Y, Y+1)",
            "drone_aem": "drone + AlphaEarth mean 2017-2025"}.get(a.arm, a.arm)
    notes = (f"WP9: {what}{', ' + fusion + ' fusion' if inputs else ''}"
             f"{', satellite input shuffled between tiles in training (capacity control)' if a.shuffle_train else ''}; "
             f"{a.arch}, split {a.split}, seed {a.seed}."
             f"{' Schedule of ' + str(cfg['epochs']) + ' epochs instead of ' + str(default_epochs) + '.' if cfg['epochs'] != default_epochs else ''}"
             f"{' Fusion block at ' + format(a.fusion_lr_mult, 'g') + 'x the learning rate.' if a.fusion_lr_mult != 1 else ''}"
             f"{' Satellite input dropped (set to its mean) for ' + format(a.aux_dropout, 'g') + ' of training crops.' if a.aux_dropout else ''} {a.note}").strip()
    run = None
    if not a.no_wandb:
        import wandb
        run = wandb.init(project=cfg["wandb_project"], group=cfg["wandb_group"], name=name, notes=notes,
                         config=dict(arm=a.arm, inputs=inputs, fusion=fusion if inputs else "none", arch=a.arch,
                                     split=a.split, seed=a.seed, shuffle_train=a.shuffle_train, epochs=cfg["epochs"],
                                     crops_per_epoch=cfg["crops_per_epoch"], batch=cfg["batch"], lr=cfg["lr"],
                                     n_train_tiles=len(train), n_test_tiles=len(test), commit=git_commit()))
    print(f"=== {name}: {len(train)} train tiles, {len(test)} test tiles, {len(variants)} variants", flush=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    epoch_s = []
    for ep in range(cfg["epochs"]):
        model.train()
        t0, tot = time.time(), 0.0
        for x, y, aux in loader:
            x, y, aux = finish(x.to(device, non_blocking=True), True), y.to(device).long(), aux.to(device)
            if a.aux_dropout and aux.shape[1]:
                aux = aux * (torch.rand(aux.shape[0], 1, 1, 1, device=device) >= a.aux_dropout)
            with torch.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(x, aux)
            loss = jaccard_bce(logits, y, bce_weight=a.bce_weight)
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
    train_mem = torch.cuda.max_memory_allocated() / 2 ** 30 if device.type == "cuda" else 0
    (data / "ckpt").mkdir(exist_ok=True)
    torch.save(model.state_dict(), data / "ckpt" / f"{name}.pt")
    t0 = time.time()
    res = evaluate(model, test, [n for n, _ in variants], device, cfg["batch"], workers, cfg["edge_px"])
    res.update(name=name, arm=a.arm, inputs=inputs, fusion=fusion if inputs else "none", arch=a.arch, split=a.split,
               seed=a.seed, shuffle_train=a.shuffle_train, train_chunks=train_names, test_chunks=test_names,
               available=available, epoch_s=epoch_s, eval_s=time.time() - t0, train_peak_gb=train_mem,
               n_params=sum(p.numel() for p in model.parameters()), commit=git_commit(),
               date=time.strftime("%Y-%m-%d"), config={k: cfg[k] for k in ("epochs", "crops_per_epoch", "batch", "lr", "crop", "tile")},
               bce_weight=a.bce_weight, fusion_lr_mult=a.fusion_lr_mult, aux_dropout=a.aux_dropout, lora=a.lora, lora_on=a.lora_on, freeze=a.freeze,
               n_trainable=sum(p.numel() for p in model.parameters() if p.requires_grad))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    for s, r in res["sites"].items():
        b = r["variants"]["base"]
        print(f"{name} {s}: IoU {b['mangrove_iou']:.4f} P {b['precision']:.4f} R {b['recall']:.4f} BA {b['balanced_accuracy']:.4f}", flush=True)
    if run:
        flat = {f"test/{s}/{v}/{m}": r["variants"][v][m] for s, r in res["sites"].items() for v in r["variants"]
                for m in ("mangrove_iou", "precision", "recall", "balanced_accuracy")}
        run.summary.update(flat)
        run.finish()


if __name__ == "__main__":
    main()
