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

import torch.nn.functional as F

from .common import IGNORE, git_commit, load_config
from .data import AuxStore, Tiles, finish
from .external import Mixed, ext_tag, ext_text, make_ext, mixed_weights, parse_ext
from .loss_mlm import active_boundary_loss, mlm_loss
from .model import build, multiclass_loss, set_gsd, trainable_state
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
    set_gsd(model, 0.1)                                  # the drone test tiles
    sites = sorted({ds.site_of(i) for i in range(len(ds))})
    cm = {s: torch.zeros(n_variants, K * K, dtype=torch.long, device=device) for s in sites}
    early = getattr(model, "fusion", "") == "early" and model.aux_ch
    for x, y, aux, _, idx in DataLoader(ds, batch_size=batch, num_workers=workers, shuffle=False):
        x, y, aux = finish(x.to(device), False), y.to(device).long(), aux.to(device)
        site_b = [ds.site_of(int(i)) for i in idx]
        with torch.autocast("cuda", enabled=device.type == "cuda"):
            feats = None if early else model.encode(x)
            for v in range(n_variants):
                pred = (model(x, aux[:, v]) if early else model.decode(feats, aux[:, v]))[:, :K].argmax(1)   # [:K]: a fine-code head may follow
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
    ap.add_argument("--arch", default="resnet18", help="resnet18, or a frozen DINOv3 backbone with a trained decoder: dinov3_vitl16_sat")
    ap.add_argument("--shuffle-train", action="store_true")
    ap.add_argument("--train-year", help="+N / -N (offset from the flight year) or a calendar year")
    ap.add_argument("--year-aug", help="random training year per crop from this range, e.g. 2017-2025")
    ap.add_argument("--aux-dropout", type=float, default=0.0, help="share of training crops whose whole satellite input is set to its mean")
    ap.add_argument("--ext", default="", help="external training data as shares of all crops, e.g. floodnet=0.125,oem=0.125 "
                    "(fusion.external; also oem_noagri, drone03). The step count is unchanged: the drone share shrinks.")
    ap.add_argument("--loss", default="", help="'' = CE + Jaccard over present classes (default); mlm = the ml-mangrove JaccardLoss; "
                    "mlm_abl0.3 = mlm with a working Active Boundary Loss at weight 0.3; abl0.3 = default loss with its Jaccard term "
                    "replaced by 0.7 Jaccard + 0.3 boundary (fusion.loss_mlm)")
    ap.add_argument("--fine", type=float, default=0.0, help="weight of a second head on the agent fine codes (needs agent in --ext); "
                    "the model then has K + n_fine outputs, the first K are the 8 classes")
    ap.add_argument("--gsd", action="store_true", help="tell the model the resolution: log2(metres per pixel / 0.1) as one more "
                    "channel at the fusion point (drone crops 0.1 m, zone / agent crops 0.3 m)")
    ap.add_argument("--gsd-aug", type=float, default=0.0, help="with --gsd: share of batches shrunk by a random factor 1-2 "
                    "(image area-averaged, labels nearest), so the resolution input takes values between the two native ones")
    ap.add_argument("--lora", type=int, default=0, help="SegFormer: rank of low-rank updates on every encoder block (needed by --fusion clora)")
    ap.add_argument("--lora-on", default="all", help="which encoder linear layers get the low-rank updates: all, attn, mlp")
    ap.add_argument("--freeze", action="store_true", help="SegFormer: the encoder's pretrained weights do not train")
    ap.add_argument("--fusion-lr-mult", type=float, default=1.0, help="learning rate of fusion blocks, low-rank updates and satellite projections as a multiple of the base rate")
    ap.add_argument("--lr", type=float, help="base learning rate (default: config)")
    ap.add_argument("--batch", type=int, help="batch size (default: config)")
    ap.add_argument("--wandb-group", default=None, help="W&B group (default: config wandb_group)")
    ap.add_argument("--out-sub", default="runs8", help="folder under results/ for the run file")
    ap.add_argument("--note", default="")
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    for k, v in (("lr", a.lr), ("batch", a.batch)):
        if v is not None:
            cfg[k] = v
    fusion = a.fusion or cfg["fusion"]
    inputs = cfg["arms"][a.arm]
    train_tags, eval_tag, ytag = train_tags_for(a.train_year, a.year_aug)
    ext = parse_ext(a.ext)
    name = "_".join([a.arch, "8class", a.arm] + ([fusion] if inputs else []) + (["shuftrain"] if a.shuffle_train else [])
                    + ([ytag] if ytag else []) + ([f"drop{a.aux_dropout:g}"] if a.aux_dropout else [])
                    + ([f"lora{a.lora}{a.lora_on if a.lora_on != 'all' else ''}"] if a.lora else []) + (["frz"] if a.freeze else []) + ([f"fuselr{a.fusion_lr_mult:g}"] if a.fusion_lr_mult != 1 else [])
                    + ([f"lr{a.lr:g}"] if a.lr else []) + ([f"b{a.batch}"] if a.batch else [])
                    + ([ext_tag(ext)] if ext else []) + ([f"loss{a.loss}"] if a.loss else []) + ([f"fine{a.fine:g}"] if a.fine else []) + ([f"gsd{'aug' + format(a.gsd_aug, 'g') if a.gsd_aug else ''}"] if a.gsd else []) + [a.split, f"s{a.seed}"])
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
    train_ds, parts = train, []
    if ext:     # external crops: same step count, the drone tiles keep their site-balanced weights within 1 - sum(shares)
        parts = [make_ext(k, cfg["crop"], sum(AUX_CH[i] for i in inputs), data, train_names, train, store, norm, inputs, fine=bool(a.fine)) for k in ext]
        train_ds = Mixed([train] + parts, y16=bool(a.fine))
        w = mixed_weights(w, parts, ext)
        seen = torch.zeros(len(parts) + 1, K + 1, dtype=torch.long, device=device)     # pixels per source and class (K = ignore)
        crops_with = torch.zeros(len(parts) + 1, K + 1, dtype=torch.long, device=device)  # crops per source with the class; K = all crops
    loader = DataLoader(train_ds, batch_size=cfg["batch"], sampler=WeightedRandomSampler(w.tolist(), cfg["crops_per_epoch"], replacement=True),
                        num_workers=workers, drop_last=True, pin_memory=True, persistent_workers=workers > 0,
                        worker_init_fn=partial(seed_worker, a.seed))
    weights, train_px = class_weights(train)
    n_fine = 0
    if a.fine:
        assert any(k.startswith("agent") for k in ext), "--fine needs an agent source in --ext"
        ameta = json.loads((data / ("agentz_v2" if "agent_m2" in ext else "agentz") / "meta.json").read_text())
        n_fine = len(ameta["fine"])
        fpx = np.array(ameta["fine_px_train"], float)
        wf = torch.tensor((fpx / fpx.sum()).clip(1e-3) ** -0.5, dtype=torch.float32, device=device)   # as the 8-class weights
    model = build(a.arch, sum(AUX_CH[i] for i in inputs), fusion, cfg.get("pretrained", True), n_out=K + n_fine, gsd=a.gsd, lora=a.lora, freeze=a.freeze, lora_on=a.lora_on).to(device)
    if a.gsd:
        assert not a.fine and (not ext or all(k.startswith(("zone", "agent")) or k == "drone03" for k in ext)), "--gsd: external sources must be 0.3 m"
    else:
        assert not a.gsd_aug
    new = lambda n: a.fusion_lr_mult != 1 and (n.startswith(("fuse.", "aux_proj.")) or "lora_" in n)
    groups = [dict(params=[p for n, p in model.named_parameters() if p.requires_grad and not new(n)], lr=cfg["lr"]),
              dict(params=[p for n, p in model.named_parameters() if p.requires_grad and new(n)], lr=cfg["lr"] * a.fusion_lr_mult)]
    groups = [g for g in groups if g["params"]]
    opt = torch.optim.AdamW(groups, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [g["lr"] for g in groups], total_steps=cfg["epochs"] * len(loader), pct_start=0.05, anneal_strategy="cos")
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    wt = torch.tensor(weights, dtype=torch.float32, device=device)
    what = {"drone": "drone RGB only (baseline)", "drone_s2": "drone + Sentinel-2", "drone_ae": "drone + AlphaEarth",
            "drone_both": "drone + Sentinel-2 + AlphaEarth", "drone_ae3": "drone + AlphaEarth 3-year stack (Y-1, Y, Y+1)",
            "drone_aem": "drone + AlphaEarth mean 2017-2025"}.get(a.arm, a.arm)
    notes = (f"WP9 8-class land cover on hand relabels: {what}{', ' + fusion + ' fusion' if inputs else ''}"
             f"{', satellite input shuffled between tiles in training (capacity control)' if a.shuffle_train else ''}; "
             f"{a.arch}{' (backbone frozen, decoder trained)' if a.arch != 'resnet18' else ''}, split {a.split}, seed {a.seed}."
             f"{' Round five (temporal): trained on the satellite input of ' + ytag_text(a) + '.' if ytag else ''}"
             f"{' Whole satellite input (all channels) set to its training mean for ' + format(a.aux_dropout, 'g') + ' of training crops.' if a.aux_dropout else ''}"
             f"{' External training data: ' + ext_text(ext) + ' (FloodNet and OpenEarthMap crops have no embedding: fed the missing input); same step count.' if ext else ''}"
             f"{' Loss test: ' + a.loss + ' (fusion/loss_mlm.py).' if a.loss else ''}"
             f"{' Second head: ' + str(n_fine) + ' agent fine codes, cross-entropy weight ' + format(a.fine, 'g') + ' on agent crops only.' if a.fine else ''}"
             f"{' Resolution input: log2(metres per pixel / 0.1) as one more channel at the fusion point' + (', and ' + format(a.gsd_aug, 'g') + ' of batches shrunk by a random factor 1-2' if a.gsd_aug else '') + '.' if a.gsd else ''} {a.note}").strip()
    run = None
    if not a.no_wandb:
        import wandb
        run = wandb.init(project=cfg["wandb_project"], group=a.wandb_group or cfg["wandb_group"], name=name, notes=notes,
                         config=dict(task="8class", arch=a.arch, arm=a.arm, inputs=inputs, train_tags=[str(t) for t in train_tags], fusion=fusion if inputs else "none", split=a.split,
                                     seed=a.seed, fine=a.fine, loss=a.loss or "default", shuffle_train=a.shuffle_train, aux_dropout=a.aux_dropout, epochs=cfg["epochs"], crops_per_epoch=cfg["crops_per_epoch"],
                                     batch=cfg["batch"], lr=cfg["lr"], n_train_tiles=len(train), n_test_tiles=len(test),
                                     class_weights=dict(zip(CLASSES, weights.round(3).tolist())), commit=git_commit(),
                                     **(dict(ext=ext, ext_tag=ext_tag(ext)) if ext else {})))
    print(f"=== {name}: {len(train)} train tiles, {len(test)} test tiles, {len(variants)} variants; weights {weights.round(2).tolist()}", flush=True)
    epoch_s = []
    for ep in range(cfg["epochs"]):
        model.train()
        t0, tot = time.time(), 0.0
        for batch in loader:
            x, y, aux = batch[:3]
            x, y, aux = finish(x.to(device, non_blocking=True), True), y.to(device).long(), aux.to(device)
            if a.fine:                                   # high byte: fine code index + 1 (0 = none); low byte: 8-class label
                yf = torch.where(y >> 8 > 0, (y >> 8) - 1, IGNORE)
                y = y & 255
            if ext:
                src = batch[3].to(device).long().view(-1, 1, 1).expand_as(y)
                yk = torch.where(y == IGNORE, K, y)
                seen += torch.bincount((src * (K + 1) + yk).reshape(-1), minlength=seen.numel()).view_as(seen)
                oh = F.one_hot(yk, K + 1).amax((1, 2))                       # [B, K + 1]: class present in the crop
                oh[:, K] = 1
                crops_with.index_add_(0, batch[3].to(device).long(), oh)
            if a.gsd:
                g = torch.where(batch[3].to(device) == 0, 0.1, 0.3) if ext else torch.full((len(x),), 0.1, device=device)
                if a.gsd_aug and np.random.rand() < a.gsd_aug:
                    sz = int(round(x.shape[-1] / np.random.uniform(1, 2) / 32)) * 32
                    g = g * (x.shape[-1] / sz)
                    x = F.interpolate(x, (sz, sz), mode="area")
                    y = F.interpolate(y[:, None].float(), (sz, sz), mode="nearest")[:, 0].long()
                set_gsd(model, g)
            with torch.autocast("cuda", enabled=device.type == "cuda"):
                if a.aux_dropout and aux.shape[1]:   # one draw per crop: the whole input (every channel, every year of a stack) at once
                    aux = aux * (torch.rand(aux.shape[0], 1, 1, 1, device=device) >= a.aux_dropout)
                logits = model(x, aux)
            if a.fine:
                lfine, logits = logits[:, K:].float(), logits[:, :K]
            if "agent_t" in ext or "agent_mt" in ext:    # label K = mangrove or other tree: train the sum of the two probabilities
                anyt = y == K
                if bool(anyt.any()):
                    logits = logits.float()
                    both = torch.logsumexp(logits[:, :2], 1)
                    logits = torch.cat([torch.where(anyt, torch.full_like(both, -30.0), logits[:, 0])[:, None],
                                        torch.where(anyt, both, logits[:, 1])[:, None], logits[:, 2:]], 1)
                    y = torch.where(anyt, 1, y)
            if not a.loss:
                loss = multiclass_loss(logits, y, wt)
            elif a.loss.startswith("mlm"):
                loss = mlm_loss(logits, y, wt, float(a.loss.partition("abl")[2] or 0))
            else:                                    # abl<b>: default CE + [(1 - b) Jaccard(present) + b boundary]
                b_ = float(a.loss[3:])
                lf = logits.float()
                loss = F.cross_entropy(lf, y, weight=wt, ignore_index=IGNORE) + (1 - b_) * (multiclass_loss(lf, y, wt) - F.cross_entropy(lf, y, weight=wt, ignore_index=IGNORE)) + b_ * active_boundary_loss(lf, y, IGNORE)
            if a.fine and bool((yf != IGNORE).any()):
                loss = loss + a.fine * F.cross_entropy(lfine, yf, weight=wf, ignore_index=IGNORE)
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
    torch.save(trainable_state(model), data / "ckpt8" / f"{name}.pt")
    cm = evaluate8(model, test, len(variants), device, cfg["batch"], workers)
    res = dict(name=name, lora=a.lora, lora_on=a.lora_on, freeze=a.freeze, fusion_lr_mult=a.fusion_lr_mult, lr=cfg["lr"], batch=cfg["batch"], gsd=a.gsd, gsd_aug=a.gsd_aug, fine=a.fine, n_fine=n_fine, loss=a.loss or "default", arch=a.arch, arm=a.arm, inputs=inputs, fusion=fusion if inputs else "none", split=a.split, seed=a.seed, aux_dropout=a.aux_dropout,
               shuffle_train=a.shuffle_train, train_tags=[str(t) for t in train_tags], eval_tag=str(eval_tag), train_chunks=train_names, test_chunks=test_names, classes=CLASSES,
               variants=[n for n, _ in variants], available=available, class_weights=weights.tolist(), train_class_px=train_px.tolist(),
               confusion={s: c.tolist() for s, c in cm.items()}, epoch_s=epoch_s, commit=git_commit(), date=time.strftime("%Y-%m-%d"),
               n_params=sum(p.numel() for p in model.parameters()), n_trained=sum(p.numel() for p in model.parameters() if p.requires_grad))
    if ext:
        res.update(ext=ext, ext_sources=["drone"] + list(ext), seen_class_px=seen.cpu().tolist(), crops_with_class=crops_with.cpu().tolist())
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
