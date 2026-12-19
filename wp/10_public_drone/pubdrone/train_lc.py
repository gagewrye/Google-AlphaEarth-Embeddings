"""Land-cover training on FLAIR-HUB: WP9's train8.py with the class list taken from config.

    python -m pubdrone.train_lc --split official --arm drone_ae --seed 0 --classes coarse [--eval full]
    python -m pubdrone.train_lc --split official --arm drone_ae --seed 0 --classes coarse \
        --n-domains 5 --draw 1 --train-tiles 400            # training-diversity sweep

Differences from WP9 fusion/train8.py (everything else is the same code, copied):
  - classes: config `classes` (15 official FLAIR-HUB classes) or, with --classes coarse, the 11
    coarse classes, mapped from the stored labels by config `coarse.lut` on the fly;
  - splits come from data_dir/splits.json (pubdrone.splits) and list chunk names, as WP9's splits8;
  - data.py and model.py are the WP9 copies in this package (wp9_data.py, wp9_model.py);
  - evaluation variants (--eval): "core" = input present, shuffled between tiles, missing (training
    mean); "full" adds per-input missing / shuffled for the two-input arm, Sentinel-2 from the flight
    year -2, -1, +1, +2 and the off-season window, and AlphaEarth of every calendar year 2017-2025.
    WP9's shift variants are not run;
  - training-diversity sweep (--n-domains d --draw k --train-tiles N): see pick_domains();
  - --rgbi: R, G, B and near-infrared (data_dir/tiles8/<chunk>/nir.npy from pubdrone.flair_nir) as a
    4-channel image; the new first-layer channel starts as a copy of the red filter;
  - --aux-dropout p (WP9 train8's whole-input dropout, round 3 of WP10): for a share p of training crops
    the whole satellite input is set to its training mean (zero after standardising), one draw per crop;
  - results/runs_lc/<name>.json and data_dir/ckpt_lc/<name>.pt.
"""
import argparse
import gc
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

AE_YEARS = list(range(2017, 2026))


def variants8(inputs, shift_px):
    out = variants_for(inputs, shift_px)
    if inputs:
        extra = [("mean", {i: ("mean", (0, 0), False) for i in inputs})]
        if len(inputs) > 1:
            extra += [(f"mean:{i}", {i: ("mean", (0, 0), False)}) for i in inputs]
        out = out[:1] + extra + out[1:]
    return out


def variants_lc(inputs, which="full"):
    """Evaluation variants. core: base, mean (input missing), shuffle. full: core plus the per-input
    versions, Sentinel-2 date offsets and AlphaEarth calendar years (yYYYY tags, never substituted)."""
    if not inputs:
        return [("base", {})]
    if which == "core":
        return [("base", {}), ("mean", {i: ("mean", (0, 0), False) for i in inputs}),
                ("shuffle", {i: ("flight", (0, 0), True) for i in inputs})]
    out = [v for v in variants8(inputs, []) if not v[0].startswith("date:ae")]
    if "ae" in inputs:
        out += [(f"year:ae:{y}", {"ae": (f"y{y}", (0, 0), False)}) for y in AE_YEARS]
    return out


def split_variants(variants):
    """(core, [(tag, variants)]): core variants read only the flight-year rasters (or none: mean); every
    other variant changes one input to one other tag, and they are grouped by that tag so each extra
    year or window is loaded once, on its own."""
    core, groups = [], {}
    for n, spec in variants:
        tags = {t for t, _, _ in spec.values() if t not in ("flight", "mean")}
        if not tags:
            core.append((n, spec))
            continue
        assert len(tags) == 1, n
        groups.setdefault(tags.pop(), []).append((n, spec))
    return core, list(groups.items())


def note_available(available, variants, store, test_names, by_name):
    """available[site][variant]: every raster the variant asks for exists for every test chunk of the site
    (otherwise a non-explicit tag silently fell back to the flight year)."""
    for s in available:
        cs = [c for c in test_names if by_name[c]["site"] == s]
        for n, spec in variants:
            available[s][n] = all(spec[i][0] == "mean" or store.has(c, i, spec[i][0]) for i in spec for c in cs)


def class_list(cfg, which):
    """(class names, lut over stored label values or None)."""
    if which == "coarse":
        lut = np.full(256, IGNORE, np.int64)
        lut[:len(cfg["coarse"]["lut"])] = cfg["coarse"]["lut"]
        return cfg["coarse"]["classes"], lut
    return cfg["classes"], None


def class_weights(train, K, lut=None, power=0.5, px_official=None):
    """(pixel share)^-power per class over the training tiles (0 for a class with no training pixel).
    px_official: pixel counts per stored (official) class; default the chunks' meta.json counts."""
    if px_official is None:
        px_official = sum(np.array(json.loads((root / "meta.json").read_text())["tile_class_px"], float)
                          for root in train.roots.values())
    v = np.asarray(px_official, float)
    px = np.zeros(K)
    if lut is None:
        px += v[:K]
    else:
        for i, n in enumerate(v):
            if lut[i] != IGNORE:
                px[lut[i]] += n
    share = px / px.sum()
    w = np.where(px > 0, share.clip(1e-3) ** -power, 0)
    return w / (share * w).sum(), px


def pick_domains(tiles_per_domain, n_domains, draw, n_tiles):
    """Training-diversity sweep: which domains and how many tiles from each.

    Domains (departement-years) are put in a random order (seed 1000 + draw); the first n_domains are
    used, so for one draw the subsets are nested (2 in 5 in 15 in all). The two leading places go to the
    first domains in that order with at least n_tiles / 2 tiles, so a 2-domain draw can fill its quota.
    Every run gets exactly n_tiles training tiles: floor(n_tiles / n_domains) per domain, the remainder
    one each to the leading domains. Returns [(domain, quota)]."""
    doms = sorted(tiles_per_domain)
    order = [doms[i] for i in np.random.default_rng(1000 + draw).permutation(len(doms))]
    lead = [d for d in order if tiles_per_domain[d] >= -(-n_tiles // 2)][:2]
    order = lead + [d for d in order if d not in lead]
    chosen = order[:n_domains]
    q, r = divmod(n_tiles, len(chosen))
    out = [(d, q + (k < r)) for k, d in enumerate(chosen)]
    short = [d for d, n in out if tiles_per_domain[d] < n]
    if short:
        raise ValueError(f"domains with fewer tiles than their quota: {short}")
    return out


def subsample_tiles(index, site_of, quotas, draw):
    """Positions in `index` kept for the sweep: `quota` tiles per domain at random (seed 2000 + draw)."""
    rng = np.random.default_rng(2000 + draw)
    keep = []
    for d, n in quotas:
        pos = [k for k in range(len(index)) if site_of(k) == d]
        keep += rng.choice(pos, n, replace=False).tolist()
    return sorted(keep)


class _Stack4:
    """R, G, B memmap [N, 3, H, W] and NIR memmap [N, 1, H, W] read as one [N, 4, H, W] array."""

    def __init__(self, rgb, nir):
        self.rgb, self.nir = rgb, nir
        self.shape = (rgb.shape[0], 4) + rgb.shape[2:]

    def __getitem__(self, k):
        return np.concatenate([np.asarray(self.rgb[k]), np.asarray(self.nir[k])], 0)


class FileRows:
    """Rows of a .npy file read with plain file reads (no memory map), so the pages of the 24 GB tile
    files never count against the process. a[t] and a[t, ...] read row t only; picklable (the file is
    reopened in each worker)."""

    def __init__(self, path):
        self.path = str(path)
        with open(self.path, "rb") as f:
            version = np.lib.format.read_magic(f)
            read = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
            shape, fortran, dtype = read(f)
            self.offset = f.tell()
        assert not fortran
        self.shape, self.dtype = shape, np.dtype(dtype)
        self.row_shape = shape[1:]
        self.row_bytes = int(np.prod(self.row_shape)) * self.dtype.itemsize
        self._f = None

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if k != "_f"} | {"_f": None}

    def __getitem__(self, k):
        t, rest = (k[0], k[1:]) if isinstance(k, tuple) else (k, ())
        if self._f is None:
            self._f = open(self.path, "rb", buffering=0)
        self._f.seek(self.offset + int(t) * self.row_bytes)
        row = np.frombuffer(self._f.read(self.row_bytes), self.dtype).reshape(self.row_shape)
        return row[rest] if rest else row


class TilesF(Tiles):
    """WP9 Tiles with the tile arrays read by FileRows instead of memory maps."""

    def _arrays(self, c):
        if c not in self._mm:
            r = self.roots[c]
            self._mm[c] = tuple(FileRows(r / f) for f in ("images.npy", "labels.npy", "cls.npy"))
        return self._mm[c]


class TilesRGBI(TilesF):
    def _arrays(self, c):
        if c not in self._mm or not isinstance(self._mm[c][0], _Stack4):
            im, lb, cl = super()._arrays(c)
            self._mm[c] = (_Stack4(im, FileRows(self.roots[c] / "nir.npy")), lb, cl)
        return self._mm[c]


def nir_stats(data, chunks):
    v = np.concatenate([np.load(data / "tiles8" / c / "nir.npy", mmap_mode="r")[::10, 0, ::16, ::16].ravel() for c in chunks])
    v = v.astype(np.float32) / 255
    return float(v.mean()), float(v.std() + 1e-6)


def finish_rgbi(x, train, nir_ms):
    """finish() on R, G, B; the NIR band scaled to 0-1, brightness x U(0.7, 1.3) in training, standardised."""
    rgb = finish(x[:, :3], train)
    n = x[:, 3:].float() / 255
    if train:
        n = (n * torch.empty(x.shape[0], 1, 1, 1, device=x.device).uniform_(0.7, 1.3)).clamp(0, 1)
    return torch.cat([rgb, (n - nir_ms[0]) / nir_ms[1]], 1)


def widen_stem(model):
    """First convolution 3 -> 4 input channels; the NIR filter starts as a copy of the red one."""
    old = model.stem[0]
    new = torch.nn.Conv2d(4, old.out_channels, old.kernel_size, old.stride, old.padding, bias=False)
    with torch.no_grad():
        new.weight[:, :3] = old.weight
        new.weight[:, 3] = old.weight[:, 0]
    model.stem[0] = new
    return model


@torch.no_grad()
def evaluate(model, ds, n_variants, K, device, lut=None, batch=16, workers=4, prep=None):
    """{site: int64 [V, K, K]} confusion matrices (rows = truth)."""
    prep = prep or (lambda x: finish(x, False))
    model.eval()
    sites = sorted({ds.site_of(i) for i in range(len(ds))})
    cm = {s: torch.zeros(n_variants, K * K, dtype=torch.long, device=device) for s in sites}
    early = getattr(model, "fusion", "") == "early" and model.aux_ch
    lut_t = torch.as_tensor(lut, device=device) if lut is not None else None
    for x, y, aux, _, idx in DataLoader(ds, batch_size=batch, num_workers=workers, shuffle=False):
        x, y, aux = prep(x.to(device)), y.to(device).long(), aux.to(device)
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


def run_name(K, arm, fusion, inputs, a):
    parts = ["resnet18" + ("_rgbi" if a.rgbi else ""), f"lc{K}", arm] + ([fusion] if inputs else [])
    parts += (["shuftrain"] if a.shuffle_train else []) + ([f"drop{a.aux_dropout:g}"] if getattr(a, "aux_dropout", 0) else []) + [a.split]
    if a.n_domains:
        parts.append(f"d{a.n_domains}r{a.draw}n{a.train_tiles}")
    return "_".join(parts + [f"s{a.seed}"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config")
    ap.add_argument("--split", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fusion", default=None)
    ap.add_argument("--classes", choices=["official", "coarse"], default="official")
    ap.add_argument("--eval", choices=["core", "full"], default="full")
    ap.add_argument("--n-domains", type=int, default=0, help="training-diversity sweep: number of training domains")
    ap.add_argument("--draw", type=int, default=0, help="sweep: domain draw")
    ap.add_argument("--train-tiles", type=int, default=400, help="sweep: training tiles per run")
    ap.add_argument("--rgbi", action="store_true")
    ap.add_argument("--shuffle-train", action="store_true")
    ap.add_argument("--aux-dropout", type=float, default=0.0, help="share of training crops whose whole satellite input is set to its mean")
    ap.add_argument("--note", default="", help="extra sentence for the W&B description")
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    t_start = time.time()
    cfg = load_config(a.config)
    fusion = a.fusion or cfg["fusion"]
    inputs = cfg["arms"][a.arm]
    CLASSES, lut = class_list(cfg, a.classes)
    K = len(CLASSES)
    name = run_name(K, a.arm, fusion, inputs, a)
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
    quotas = None
    if a.n_domains:
        per_dom = {}
        for n in train_names:
            per_dom[by_name[n]["site"]] = per_dom.get(by_name[n]["site"], 0) + by_name[n]["n_tiles"]
        quotas = pick_domains(per_dom, a.n_domains, a.draw, a.train_tiles)
        keep = {d for d, _ in quotas}
        train_names = [n for n in train_names if by_name[n]["site"] in keep]
    store = AuxStore(data, [by_name[n] for n in train_names], cfg["sites"], inputs)
    test_chunks = [by_name[n] for n in test_names]
    test_store = AuxStore(data, test_chunks, cfg["sites"], inputs)          # flight year only; other years later, one at a time
    norm = {i: store.stats(train_names, i) for i in inputs}
    TilesC = TilesRGBI if a.rgbi else TilesF
    train = TilesC(data, train_names, inputs, store, norm, True, cfg["crop"], shuffle_aux=a.shuffle_train, sub="tiles8")
    px_official = None
    if quotas:
        keep = subsample_tiles(train.index, train.site_of, quotas, a.draw)
        train.index = [train.index[k] for k in keep]
        train.perm = np.random.default_rng(1).permutation(len(train.index))
        px_official = np.zeros(len(cfg["classes"]))
        for c, t in train.index:     # labels read directly: an open memmap in train._mm would be pickled to the workers
            y = np.asarray(np.load(train.roots[c] / "labels.npy", mmap_mode="r")[t])
            px_official += np.bincount(y[y != IGNORE], minlength=len(cfg["classes"]))[:len(cfg["classes"])]
    core, groups = split_variants(variants_lc(inputs, a.eval))
    variants = core + [v for _, vs in groups for v in vs]
    test = TilesC(data, test_names, inputs, test_store, norm, False, variants=[v for _, v in core],
                  max_per_chunk=cfg.get("eval_tiles_per_chunk"), sub="tiles8")
    test_sites = sorted({by_name[c]["site"] for c in test_names})
    available = {s: {} for s in test_sites}
    note_available(available, core, test_store, test_names, by_name)
    site = np.array([train.site_of(i) for i in range(len(train))])
    w = np.zeros(len(train))
    for s in np.unique(site):
        w[site == s] = 1 / (site == s).sum()
    workers = cfg["workers"]
    loader = DataLoader(train, batch_size=cfg["batch"], sampler=WeightedRandomSampler(w.tolist(), cfg["crops_per_epoch"], replacement=True),
                        num_workers=workers, drop_last=True, pin_memory=True, persistent_workers=workers > 0,
                        worker_init_fn=partial(seed_worker, a.seed))
    weights, train_px = class_weights(train, K, lut, px_official=px_official)
    model = build("resnet18", sum(AUX_CH[i] for i in inputs), fusion, cfg.get("pretrained", True), n_out=K)
    nir_ms = None
    if a.rgbi:
        model = widen_stem(model)
        nir_ms = nir_stats(data, train_names)
    model = model.to(device)
    prep = (lambda x, tr: finish_rgbi(x, tr, nir_ms)) if a.rgbi else finish
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg["lr"], total_steps=cfg["epochs"] * len(loader), pct_start=0.05, anneal_strategy="cos")
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    wt = torch.tensor(weights, dtype=torch.float32, device=device)
    lut_t = torch.as_tensor(lut, device=device) if lut is not None else None
    what = {"drone": "aerial only (baseline)", "drone_s2": "aerial + Sentinel-2", "drone_ae": "aerial + AlphaEarth",
            "drone_both": "aerial + Sentinel-2 + AlphaEarth"}.get(a.arm, a.arm)
    sweep = (f"; training-diversity sweep: {a.n_domains} training domains (draw {a.draw}), {a.train_tiles} training tiles"
             if a.n_domains else "")
    notes = (f"WP10 FLAIR-HUB 0.2 m aerial land cover ({K} classes, {'RGBI' if a.rgbi else 'RGB'} image): {what}"
             f"{', ' + fusion + ' fusion' if inputs else ''}"
             f"{', satellite input shuffled between tiles in training (capacity control)' if a.shuffle_train else ''}"
             f"{', whole satellite input set to its training mean for ' + format(a.aux_dropout, 'g') + ' of training crops (input dropout)' if a.aux_dropout else ''}"
             f"{sweep}; "
             f"resnet18 U-Net, split {a.split} (held-out departements), seed {a.seed}. {a.note}").strip()
    run = None
    if not a.no_wandb:
        import wandb
        run = wandb.init(entity=cfg.get("wandb_entity"), project=cfg["wandb_project"], group=cfg["wandb_group"], name=name,
                         notes=notes, config=dict(task=f"lc{K}", arm=a.arm, inputs=inputs, fusion=fusion if inputs else "none",
                                                  split=a.split, seed=a.seed, shuffle_train=a.shuffle_train, rgbi=a.rgbi,
                                                  aux_dropout=a.aux_dropout,
                                                  n_domains=a.n_domains or None, draw=a.draw if a.n_domains else None,
                                                  train_domains=[d for d, _ in quotas] if quotas else None,
                                                  epochs=cfg["epochs"], crops_per_epoch=cfg["crops_per_epoch"],
                                                  batch=cfg["batch"], lr=cfg["lr"], n_train_tiles=len(train), n_test_tiles=len(test),
                                                  class_weights=dict(zip(CLASSES, weights.round(3).tolist())), commit=git_commit()))
    print(f"=== {name}: {len(train)} train tiles, {len(test)} test tiles, {len(variants)} variants", flush=True)
    epoch_s = []
    for ep in range(cfg["epochs"]):
        model.train()
        t0, tot = time.time(), 0.0
        for x, y, aux in loader:
            x, y, aux = prep(x.to(device, non_blocking=True), True), y.to(device).long(), aux.to(device)
            if lut_t is not None:
                y = lut_t[y]
            with torch.autocast("cuda", enabled=device.type == "cuda"):
                if a.aux_dropout and aux.shape[1]:   # WP9 train8: one draw per crop, the whole input at once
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
    (data / "ckpt_lc").mkdir(exist_ok=True)
    torch.save(model.state_dict(), data / "ckpt_lc" / f"{name}.pt")
    n_train = len(train)
    del loader, train, store                  # ends the persistent training workers before evaluation
    gc.collect()
    t_eval = time.time()
    ev = partial(evaluate, model, K=K, device=device, lut=lut, batch=cfg["batch"], prep=lambda x: prep(x, False))
    cm = ev(test, len(core), workers=workers)
    del test
    for tag, vs in groups:                    # one extra year / window at a time, one loader worker, released after use
        st = AuxStore(data, test_chunks, cfg["sites"], inputs, ["flight", tag])
        note_available(available, vs, st, test_names, by_name)
        ds = TilesC(data, test_names, inputs, st, norm, False, variants=[v for _, v in vs],
                    max_per_chunk=cfg.get("eval_tiles_per_chunk"), sub="tiles8")
        part = ev(ds, len(vs), workers=1)
        cm = {s: np.concatenate([cm[s], part[s]]) for s in cm}
        del st, ds, part
        gc.collect()
    res = dict(name=name, arm=a.arm, inputs=inputs, fusion=fusion if inputs else "none", split=a.split, seed=a.seed,
               shuffle_train=a.shuffle_train, rgbi=a.rgbi,
               aux_dropout=a.aux_dropout, n_domains=a.n_domains or None, draw=a.draw if a.n_domains else None,
               quotas=quotas, n_train_tiles=n_train, train_chunks=train_names, test_chunks=test_names, classes=CLASSES,
               variants=[n for n, _ in variants], available=available, class_weights=weights.tolist(), train_class_px=train_px.tolist(),
               confusion={s: c.tolist() for s, c in cm.items()}, epoch_s=epoch_s, eval_s=time.time() - t_eval,
               wall_s=time.time() - t_start, commit=git_commit(), date=time.strftime("%Y-%m-%d"),
               n_params=sum(p.numel() for p in model.parameters()))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res))
    pooled = sum(cm.values())
    flat = {}
    for v, vn in enumerate(n for n, _ in variants):
        iou = iou_from(pooled[v])
        flat[f"test/{vn}/miou"] = float(np.nanmean(iou))
        if vn == "base":
            flat.update({f"test/base/iou/{n}": float(x) for n, x in zip(CLASSES, iou) if not np.isnan(x)})
    print(f"{name}: pooled mIoU {flat['test/base/miou']:.4f}, {time.time() - t_start:.0f} s", flush=True)
    if run:
        run.summary.update(flat)
        run.finish()


if __name__ == "__main__":
    main()
