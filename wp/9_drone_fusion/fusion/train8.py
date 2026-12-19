"""8-class land cover on the hand-relabelled chunks: the same four arms and fusion as the binary runs.

    python -m fusion.train8 --split to_baja --arm drone_ae --seed 0

Labels are the hand relabels only (data/tiles8, cut by `python -m fusion.tiles --hand`); model
pseudo-labels are never read. Loss, identical for every arm: cross-entropy with class weights
proportional to (training pixel share)^-0.5 (share floored at 0.1%), plus soft Jaccard averaged over the classes present
in the batch. Everything else (ResNet18 U-Net, bottleneck fusion, crops, schedule) is as in train.py.

Scored on every tile of the held-out chunks: an 8 x 8 confusion matrix (rows = hand class,
columns = prediction) per site and variant. Variants: base; shuffle, shuffle:<input>;
mean, mean:<input> (the input replaced by its training mean, as if it were missing);
shift:<input>:<dx>,<dy>; date:<input>:<tag>.

Writes results/runs8/<name>.json (confusion matrices only) and data/ckpt8/<name>.pt.

Round five (temporal) options, which also change the run name and go to results/<--out-sub>:
  --train-year +2 | -1 | 2025   train (and score `base`) with the satellite input of another year:
                                a signed offset from each site's flight year, or a calendar year
  --year-aug 2017-2025          each training crop reads a random year of that range; scored with the
                                flight year. Normalisation statistics come from the training year(s).
Evaluation at every year is done afterwards by fusion.temporal.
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
from .data import AuxStore, Tiles, finish
from .model import build, multiclass_loss
from .train import AUX_CH, DATE_TAGS, seed_worker, variants_for

CLASSES = ["mangrove", "other tree", "low vegetation", "water", "bare soil / mud", "building", "road / impervious", "car"]
K = len(CLASSES)


def variants8(inputs, shift_px):
    out = variants_for(inputs, shift_px)
    if inputs:
        extra = [("mean", {i: ("mean", (0, 0), False) for i in inputs})]
        if len(inputs) > 1:
            extra += [(f"mean:{i}", {i: ("mean", (0, 0), False)}) for i in inputs]
        out = out[:1] + extra + out[1:]
    return out


def class_weights(train, power=0.5):
    """(pixel share)^-power per class over the training tiles (0 for a class with no training pixel)."""
    px = np.zeros(K)
    for c, root in train.roots.items():
        px += np.array(json.loads((root / "meta.json").read_text())["tile_class_px"], float)
    share = px / px.sum()
    w = np.where(px > 0, share.clip(1e-3) ** -power, 0)       # a class under 0.1% of pixels is not weighted up further
    return w / (share * w).sum(), px                           # the average labelled pixel has weight 1


@torch.no_grad()
def evaluate8(model, ds, n_variants, device, batch=16, workers=4):
    """{site: int64 [V, K, K]} confusion matrices (rows = truth)."""
    model.eval()
    sites = sorted({ds.site_of(i) for i in range(len(ds))})
    cm = {s: torch.zeros(n_variants, K * K, dtype=torch.long, device=device) for s in sites}
    early = getattr(model, "fusion", "") == "early" and model.aux_ch
    for x, y, aux, _, idx in DataLoader(ds, batch_size=batch, num_workers=workers, shuffle=False):
        x, y, aux = finish(x.to(device), False), y.to(device).long(), aux.to(device)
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


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config")
    ap.add_argument("--split", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fusion", default=None)
    ap.add_argument("--shuffle-train", action="store_true")
    ap.add_argument("--train-year", help="+N / -N (offset from the flight year) or a calendar year")
    ap.add_argument("--year-aug", help="random training year per crop from this range, e.g. 2017-2025")
    ap.add_argument("--aux-dropout", type=float, default=0.0, help="share of training crops whose whole satellite input is set to its mean")
    ap.add_argument("--out-sub", default="runs8", help="folder under results/ for the run file")
    ap.add_argument("--note", default="")
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    fusion = a.fusion or cfg["fusion"]
    inputs = cfg["arms"][a.arm]
    train_tags, eval_tag, ytag = train_tags_for(a.train_year, a.year_aug)
    name = "_".join(["resnet18", "8class", a.arm] + ([fusion] if inputs else []) + (["shuftrain"] if a.shuffle_train else [])
                    + ([ytag] if ytag else []) + ([f"drop{a.aux_dropout:g}"] if a.aux_dropout else []) + [a.split, f"s{a.seed}"])
    out = Path(cfg["results_dir"]) / a.out_sub / f"{name}.json"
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
    store = AuxStore(data, [by_name[n] for n in train_names], cfg["sites"], inputs, train_tags)
    test_store = AuxStore(data, [by_name[n] for n in test_names], cfg["sites"], inputs,
                          list(dict.fromkeys(["flight", eval_tag] + DATE_TAGS)))
    norm = {i: store.stats(train_names, i, train_tags) for i in inputs}
    train = Tiles(data, train_names, inputs, store, norm, True, cfg["crop"], shuffle_aux=a.shuffle_train, sub="tiles8",
                  train_tags=train_tags)
    variants = variants8(inputs, cfg["shift_px"]) if not ytag else [(n, v) for n, v in variants8(inputs, cfg["shift_px"])
                                                                     if not n.startswith(("date", "shift"))]
    test = Tiles(data, test_names, inputs, test_store, norm, False, variants=[v for _, v in variants], sub="tiles8",
                 train_tags=[eval_tag])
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
    weights, train_px = class_weights(train)
    model = build("resnet18", sum(AUX_CH[i] for i in inputs), fusion, cfg.get("pretrained", True), n_out=K).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg["lr"], total_steps=cfg["epochs"] * len(loader), pct_start=0.05, anneal_strategy="cos")
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    wt = torch.tensor(weights, dtype=torch.float32, device=device)
    what = {"drone": "drone RGB only (baseline)", "drone_s2": "drone + Sentinel-2", "drone_ae": "drone + AlphaEarth",
            "drone_both": "drone + Sentinel-2 + AlphaEarth", "drone_ae3": "drone + AlphaEarth 3-year stack (Y-1, Y, Y+1)",
            "drone_aem": "drone + AlphaEarth mean 2017-2025"}.get(a.arm, a.arm)
    notes = (f"WP9 8-class land cover on hand relabels: {what}{', ' + fusion + ' fusion' if inputs else ''}"
             f"{', satellite input shuffled between tiles in training (capacity control)' if a.shuffle_train else ''}; "
             f"resnet18, split {a.split}, seed {a.seed}."
             f"{' Round five (temporal): trained on the satellite input of ' + ytag_text(a) + '.' if ytag else ''}"
             f"{' Whole satellite input (all channels) set to its training mean for ' + format(a.aux_dropout, 'g') + ' of training crops.' if a.aux_dropout else ''} {a.note}").strip()
    run = None
    if not a.no_wandb:
        import wandb
        run = wandb.init(project=cfg["wandb_project"], group=cfg["wandb_group"], name=name, notes=notes,
                         config=dict(task="8class", arm=a.arm, inputs=inputs, train_tags=[str(t) for t in train_tags], fusion=fusion if inputs else "none", split=a.split,
                                     seed=a.seed, shuffle_train=a.shuffle_train, aux_dropout=a.aux_dropout, epochs=cfg["epochs"], crops_per_epoch=cfg["crops_per_epoch"],
                                     batch=cfg["batch"], lr=cfg["lr"], n_train_tiles=len(train), n_test_tiles=len(test),
                                     class_weights=dict(zip(CLASSES, weights.round(3).tolist())), commit=git_commit()))
    print(f"=== {name}: {len(train)} train tiles, {len(test)} test tiles, {len(variants)} variants; weights {weights.round(2).tolist()}", flush=True)
    epoch_s = []
    for ep in range(cfg["epochs"]):
        model.train()
        t0, tot = time.time(), 0.0
        for x, y, aux in loader:
            x, y, aux = finish(x.to(device, non_blocking=True), True), y.to(device).long(), aux.to(device)
            with torch.autocast("cuda", enabled=device.type == "cuda"):
                if a.aux_dropout and aux.shape[1]:   # one draw per crop: the whole input (every channel, every year of a stack) at once
                    aux = aux * (torch.rand(aux.shape[0], 1, 1, 1, device=device) >= a.aux_dropout)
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
    (data / "ckpt8").mkdir(exist_ok=True)
    torch.save(model.state_dict(), data / "ckpt8" / f"{name}.pt")
    cm = evaluate8(model, test, len(variants), device, cfg["batch"], workers)
    res = dict(name=name, arm=a.arm, inputs=inputs, fusion=fusion if inputs else "none", split=a.split, seed=a.seed, aux_dropout=a.aux_dropout,
               shuffle_train=a.shuffle_train, train_tags=[str(t) for t in train_tags], eval_tag=str(eval_tag), train_chunks=train_names, test_chunks=test_names, classes=CLASSES,
               variants=[n for n, _ in variants], available=available, class_weights=weights.tolist(), train_class_px=train_px.tolist(),
               confusion={s: c.tolist() for s, c in cm.items()}, epoch_s=epoch_s, commit=git_commit(), date=time.strftime("%Y-%m-%d"),
               n_params=sum(p.numel() for p in model.parameters()))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res))
    flat = {}
    for s, c in cm.items():
        iou = iou_from(c[0])
        print(f"{name} {s}: mIoU(present) {np.nanmean(iou):.4f} mangrove {iou[0]:.4f}", flush=True)
        flat.update({f"test/{s}/base/iou/{n}": float(v) for n, v in zip(CLASSES, iou) if not np.isnan(v)})
        flat[f"test/{s}/base/miou_present"] = float(np.nanmean(iou))
    if run:
        run.summary.update(flat)
        run.finish()


def train_tags_for(train_year=None, year_aug=None):
    """(training tags, tag `base` is scored with, name part) for the round-five options."""
    if year_aug:
        lo, _, hi = year_aug.partition("-")
        return [f"y{y}" for y in range(int(lo), int(hi or lo) + 1)], "flight", f"yaug{lo}-{hi or lo}"
    if train_year:
        if train_year[0] in "+-":
            t = int(train_year)
            return [t], t, f"tr{train_year}"
        return [f"y{int(train_year)}"], f"y{int(train_year)}", f"tr{int(train_year)}"
    return ["flight"], "flight", ""


def ytag_text(a):
    if a.year_aug:
        return f"a random year per crop from {a.year_aug}"
    return f"{a.train_year} years from the flight year" if a.train_year[0] in "+-" else f"year {a.train_year} at every site"


def iou_from(cm, min_px=1):
    """Per-class IoU from a confusion matrix (rows = truth); NaN for classes with fewer than min_px true pixels."""
    cm = np.asarray(cm, float)
    tp = np.diag(cm)
    iou = tp / np.maximum(cm.sum(0) + cm.sum(1) - tp, 1)
    return np.where(cm.sum(1) >= min_px, iou, np.nan)


if __name__ == "__main__":
    main()
