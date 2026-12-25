"""8-class land cover on a 0.3 m mosaic with the WP9 drone + AlphaEarth fusion models (and controls).

    python -I predict_ae.py <mosaic.tif> <ae.tif> <out_dir> --limit x0 y0 w h --up 3 --models drone late ...
    python -I predict_ae.py <mosaic.tif> <ae.tif> <labels.tif> --full --models <one model>

Window / margin / no-data logic as predict8.py. Per window, the AlphaEarth map is sampled at the
stride-32 cells of the (upsampled) image (ae_common.AERaster.cell_map), standardised with the
training statistics of the checkpoint's split and year tags. Seeds are averaged as softmax
probabilities; with up > 1 the probabilities are averaged over each up x up block back to 0.3 m.

Model keys:
  drone                   drone-only U-Net
  <fusion>[_dropX]        drone_ae with fusion late | bottleneck | film | early (aux dropout X in training)
  bottleneck_yaug         bottleneck trained with a random year 2017-2025 per crop
  <key>@img0              the same model with the image set to 0 after normalisation (embedding read-out)
  <key>@aux0              the same model with the AlphaEarth input at its training mean (0)
  lr                      logistic regression read-out at 10 m (fit_lr.py), sampled bilinearly
With --run the model is built from a train8 run file instead (any backbone, fusion, resolution input); --models is then
one label for it (with @aux0 for the embedding at its mean), e.g.
    python -I predict_ae.py <mosaic.tif> <ae.tif> <labels.tif> --full --up 1 --split within8_r8 --models segformer_ae \
        --run "seg_r14/runs/segformer_8class_drone_ae_early_drop0.3_lr6e-05_b8_extz1890.15-ag42m0.3-d030.15_within8_r8_s{}"
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import rasterio
import torch
import torch.nn.functional as F
from rasterio.enums import ColorInterp, Resampling
from rasterio.windows import Window

sys.path.insert(0, str(Path(__file__).parent))
from ae_common import CLASSES, COLORS, PKG, ROOT, AERaster, norm_stats  # noqa: E402
from fusion.data import MEAN, STD  # noqa: E402
from fusion.model import build, load_trainable, set_gsd  # noqa: E402

CORE, MARGIN = 1024, 128
ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("ae")
ap.add_argument("dst")
ap.add_argument("--models", nargs="+", required=True)
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--split", default="within8")
ap.add_argument("--limit", type=int, nargs=4)
ap.add_argument("--up", type=int, default=3)
ap.add_argument("--water_prior", type=float, help="a pixel can be water only where the embedding-only read-out (fit_lr.py, 10 m) "
                "gives water at least this probability; elsewhere the next most likely class is taken")
ap.add_argument("--extra_split", help="also average in the same model trained on this split (its own embedding normalisation)")
ap.add_argument("--extra_water_only", action="store_true", help="use the --extra_split model only as a water check: a pixel can be "
                "water only where that model also calls it water; elsewhere the next most likely class is taken")
ap.add_argument("--arch", default="resnet18", help="backbone of the checkpoints: resnet18 or dinov3_vitl16_sat (fusion.model.build)")
ap.add_argument("--extra_arch", help="backbone of the --extra_split model (default: --arch)")
ap.add_argument("--extra_model", help="model key of the --extra_split checkpoints (default: same as --models), no external-data tag")
ap.add_argument("--extra_seeds", type=int, nargs="+", help="seeds of the --extra_split model (default: --seeds)")
ap.add_argument("--ext", help="external-data tag of the checkpoints (train8 --ext), e.g. oem0.25-d030.25")
ap.add_argument("--run", nargs="+", help="train8 run file(s) under the WP9 results folder, without .json and with {} for the seed; "
                "the model (backbone, fusion, resolution input) is read from each and --split must be its split. Several: all are averaged")
ap.add_argument("--full", action="store_true", help="dst is one labels.tif (one model), full write-out with overviews")
a = ap.parse_args()
UP = a.up
dev = torch.device("cuda")
YAUG = tuple(f"y{y}" for y in range(2017, 2026))


def load_net(arch, aux_ch, fusion, name):
    m = build(arch, aux_ch, fusion, arch != "resnet18", n_out=len(CLASSES))      # a DINOv3 checkpoint holds the decoder only
    sd = torch.load(PKG / "data" / "ckpt8" / f"{name.replace('resnet18', arch, 1)}.pt", map_location="cpu")
    load_trainable(m, sd) if arch != "resnet18" else m.load_state_dict(sd)
    return m.to(dev).eval().to(memory_format=torch.channels_last)


def ckpt_name(base):
    if base == "drone":
        return f"resnet18_8class_drone_{a.split}"
    if base == "bottleneck_yaug":
        return f"resnet18_8class_drone_ae_bottleneck_yaug2017-2025_{a.split}"
    fus, _, drop = base.partition("_")
    return f"resnet18_8class_drone_ae_{fus}{'_' + drop if drop else ''}{'_ext' + a.ext if a.ext else ''}_{a.split}"


groups = {}
RUN_NOTE = ""
for key in a.models:
    if key == "lr":
        continue
    base, _, mode = key.partition("@")
    if a.run:
        nets, notes = [], []
        for stem, s in ((st, sd) for st in a.run for sd in a.seeds):
            rj = json.loads((PKG / "results" / f"{stem.format(s)}.json").read_text())
            assert rj["split"] == a.split, (rj["split"], a.split)
            m = build(rj["arch"], 64 if rj["inputs"] else 0, rj["fusion"] if rj["inputs"] else "bottleneck", False, n_out=len(CLASSES),
                      gsd=bool(rj.get("gsd")), lora=rj.get("lora", 0), lora_on=rj.get("lora_on", "all"))
            load_trainable(m, torch.load(PKG / "data" / "ckpt8" / f"{rj['name']}.pt", map_location="cpu"))
            set_gsd(m, 0.3 / UP)                         # the partner mosaics are 0.3 m
            nets.append(m.to(dev).eval())
            nets[-1].uses_aux = bool(rj["inputs"])
            n_ = f"{rj['arch']} ({'AlphaEarth ' + rj['fusion'] if rj['inputs'] else 'image only'}{', resolution input' if rj.get('gsd') else ''}; run {Path(stem).name.format('*')})"
            notes += [n_] if n_ not in notes else []
        groups[key] = dict(nets2=[], nets=nets, aux=any(n.uses_aux for n in nets), mode=mode, norm="flight")
        RUN_NOTE = f"WP9 8 classes, mean of {len(nets)} models: " + " + ".join(notes) + f"; seeds {a.seeds}, input upsampled x{UP}"
        continue
    fusion = "bottleneck" if base in ("drone", "bottleneck_yaug") else base.split("_")[0]
    aux_ch = 0 if base == "drone" else 64
    nets = []
    for s in a.seeds:
        nets.append(load_net(a.arch, aux_ch, fusion, f"{ckpt_name(base)}_s{s}"))
    nets2 = []
    if a.extra_split:
        xb = a.extra_model or base
        for s in a.extra_seeds or a.seeds:
            nets2.append(load_net(a.extra_arch or a.arch, aux_ch, fusion,
                                  f"resnet18_8class_drone_ae_{xb}_{a.extra_split}_s{s}"))
    groups[key] = dict(nets2=nets2, nets=nets, aux=aux_ch > 0, mode=mode, norm="yaug" if base == "bottleneck_yaug" else "flight")

aes = {}
for nk in {g["norm"] for g in groups.values()} | ({"flight"} if "lr" in a.models or a.water_prior else set()):
    m_, s_ = norm_stats(a.split, YAUG if nk == "yaug" else ("flight",))
    aes[nk] = AERaster(a.ae, m_, s_)
    print(f"AE {nk}: valid share {aes[nk].valid_share:.3f}; |z| median {np.median(np.abs(aes[nk].x)):.2f}, "
          f"99th pct {np.percentile(np.abs(aes[nk].x), 99):.2f}", flush=True)
if a.extra_split:
    aes["extra"] = AERaster(a.ae, *norm_stats(a.extra_split, ("flight",)))
lr = np.load(ROOT / "ae" / f"lr_{a.split}.npz") if "lr" in a.models or a.water_prior else None
mean = torch.as_tensor(MEAN, device=dev).view(1, 3, 1, 1)
std = torch.as_tensor(STD, device=dev).view(1, 3, 1, 1)
keys = list(a.models)
WP_NOTE = (f", water only where the {a.extra_arch or a.arch} model of split {a.extra_split} also gives water" if a.extra_split and a.extra_water_only
           else f", averaged with the {a.extra_arch or a.arch} model of split {a.extra_split}" if a.extra_split else "") + (
           f", water only where the embedding read-out gives it >= {a.water_prior:g}" if a.water_prior else "")
SZ = CORE + 2 * MARGIN

with rasterio.open(a.src) as src:
    x0, y0, W, H = a.limit or (0, 0, src.width, src.height)
    prof = dict(driver="GTiff", width=W, height=H, count=1, dtype="uint8", crs=src.crs,
                transform=src.window_transform(Window(x0, y0, W, H)), nodata=255,
                tiled=True, blockxsize=512, blockysize=512, compress="deflate", BIGTIFF="IF_SAFER")
    if a.full:
        assert len(keys) == 1
        paths = {keys[0]: Path(a.dst)}
    else:
        Path(a.dst).mkdir(parents=True, exist_ok=True)
        paths = {k: Path(a.dst) / f"{k}_up{UP}.tif" for k in keys}
    outs = {k: rasterio.open(p, "w", **prof) for k, p in paths.items()}
    # --full also writes <dst stem>_confidence.tif: 100 x the winning class probability (seed mean), 255 = no image
    conf_out = rasterio.open(Path(a.dst).with_name(Path(a.dst).stem + "_confidence.tif"), "w", **prof) if a.full else None
    counts = {k: np.zeros(256, np.int64) for k in keys}
    t0, done = time.time(), 0
    total = -(-W // CORE) * -(-H // CORE)
    for r in range(0, H, CORE):
        for c in range(0, W, CORE):
            done += 1
            w, h = min(CORE, W - c), min(CORE, H - r)
            col0, row0 = x0 + c - MARGIN, y0 + r - MARGIN
            img = src.read([1, 2, 3], window=Window(col0, row0, SZ, SZ), boundless=True, fill_value=0)
            valid = img[:, MARGIN:MARGIN + h, MARGIN:MARGIN + w].any(0)
            res = {k: np.full((h, w), 255, np.uint8) for k in keys}
            conf = np.full((h, w), 255, np.uint8)
            if valid.any():
                auxm = {nk: torch.from_numpy(ae.cell_map(src, col0, row0, SZ, UP)).to(dev)[None] for nk, ae in aes.items()}
                wmask = None
                if a.water_prior:        # embedding-only water probability on an 8 px grid, nearest up
                    n8 = SZ // 8
                    off8 = (np.arange(n8) + 0.5) * 8
                    cols, rows = np.meshgrid(col0 + off8, row0 + off8)
                    t = src.transform
                    e = aes["flight"].sample(src.crs, t.c + cols * t.a, t.f + rows * t.e)
                    lg = torch.from_numpy(np.tensordot(lr["coef"], e, 1) + lr["intercept"][:, None, None]).float().softmax(0)[3]
                    wmask = (lg >= a.water_prior).repeat_interleave(8, 0).repeat_interleave(8, 1).to(dev)
                with torch.no_grad(), torch.autocast("cuda"):
                    x = torch.from_numpy(img).to(dev).float().unsqueeze(0) / 255
                    if UP > 1:
                        x = F.interpolate(x, scale_factor=UP, mode="bilinear", align_corners=False)
                    x = ((x - mean) / std).contiguous(memory_format=torch.channels_last)
                    for k, g in groups.items():
                        xi = torch.zeros_like(x) if g["mode"] == "img0" else x
                        aux = auxm[g["norm"]] if g["aux"] else None
                        if aux is not None and g["mode"] == "aux0":
                            aux = torch.zeros_like(aux)
                        p = 0
                        for m in g["nets"]:
                            q = m(xi, aux if getattr(m, "uses_aux", True) else None).float().softmax(1)
                            p = p + (F.avg_pool2d(q, UP) if UP > 1 else q)
                        if wmask is not None:
                            p[:, 3] = p[:, 3] * wmask
                        p2 = 0
                        for m in g["nets2"]:
                            aux2 = auxm["extra"] if g["aux"] else None
                            if aux2 is not None and g["mode"] == "aux0":
                                aux2 = torch.zeros_like(aux2)
                            q2 = m(xi, aux2).float().softmax(1)
                            p2 = p2 + (F.avg_pool2d(q2, UP) if UP > 1 else q2)
                        n_avg = len(g["nets"])
                        if g["nets2"] and a.extra_water_only:
                            p[:, 3] = p[:, 3] * (p2.argmax(1) == 3)
                        elif g["nets2"]:
                            p, n_avg = p + p2, n_avg + len(g["nets2"])
                        pm, pc = (p / n_avg)[0, :, MARGIN:MARGIN + h, MARGIN:MARGIN + w].max(0)
                        pred = pc.to(torch.uint8).cpu().numpy()
                        res[k][valid] = pred[valid]
                        if conf_out is not None:
                            conf[valid] = (pm * 100).round().clamp(0, 100).to(torch.uint8).cpu().numpy()[valid]
                if "lr" in keys:         # 10 m read-out sampled every 8 native px, nearest up
                    st = 8
                    n = SZ // st
                    off = (np.arange(n) + 0.5) * st
                    cols, rows = np.meshgrid(col0 + off, row0 + off)
                    t = src.transform
                    e = aes["flight"].sample(src.crs, t.c + cols * t.a, t.f + rows * t.e)      # [64, n, n]
                    logit = np.tensordot(lr["coef"], e, 1) + lr["intercept"][:, None, None]
                    cls = logit.argmax(0).astype(np.uint8).repeat(st, 0).repeat(st, 1)
                    res["lr"][valid] = cls[MARGIN:MARGIN + h, MARGIN:MARGIN + w][valid]
            if conf_out is not None:
                conf_out.write(conf, 1, window=Window(c, r, w, h))
            for k in keys:
                outs[k].write(res[k], 1, window=Window(c, r, w, h))
                counts[k] += np.bincount(res[k].ravel(), minlength=256)
            if done % 20 == 0 or done == total:
                print(f"{done}/{total} windows, {time.time() - t0:.0f} s", flush=True)
    for k, o in outs.items():
        o.write_colormap(1, COLORS)
        o.colorinterp = [ColorInterp.palette]
        o.update_tags(classes=",".join(f"{i}={n_}" for i, n_ in enumerate(CLASSES)), nodata_class="255",
                      model=(RUN_NOTE or f"WP9 {a.arch} 8 classes, {k}, split {a.split}{', external data ' + a.ext if a.ext else ''}, seeds {a.seeds}, input upsampled x{UP}{WP_NOTE}") +
                            f"; AlphaEarth annual embedding {Path(a.ae).stem.split('_ae')[-1]}",
                      ae_file=Path(a.ae).name)
        o.close()
    if a.full:
        conf_out.update_tags(source="100 x winning class probability, mean of seeds; 255 = no image")
        conf_out.close()
        with rasterio.open(paths[keys[0]], "r+") as d:
            d.build_overviews([2, 4, 8, 16, 32, 64], Resampling.mode)
print("done", f"{time.time() - t0:.0f} s")
for k in keys:
    tot = counts[k][:8].sum()
    print(f"{k:24s} " + " ".join(f"{100 * counts[k][i] / max(tot, 1):5.1f}" for i in range(8)))
