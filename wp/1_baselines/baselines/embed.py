"""
Learned and designed features that need a model: SatCLIP, MOSAIKS, Prithvi, Clay.

Open weights, downloaded free from Hugging Face into wp/1_baselines/weights (gitignored):
  microsoft/SatCLIP-ViT16-L40             satclip-vit16-l40.ckpt        MIT
  ibm-nasa-geospatial/Prithvi-EO-1.0-100M Prithvi_EO_V1_100M.pt         Apache-2.0
  made-with-clay/Clay                     v1.5/clay-v1.5.ckpt           Apache-2.0
Model code: github.com/microsoft/satclip and github.com/Clay-foundation/model cloned into
weights/ext, prithvi_mae.py from the Prithvi model repo. Run with the package venv
(timm, einops, vit-pytorch, torchvision on top of the shared environment).

    python -m baselines.embed prithvi|clay [--regions ...]

writes one token grid per chip to data/emb/<model>/<region>/<chip>.npy (float16):
  prithvi  [4, 4, 2304]   the 4 x 4 tokens (480 m each) around the chip, 3 frames concatenated
  clay     [18, 18, 1024] the 18 x 18 tokens (80 m each) covering the chip plus one token margin
"""
import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import DATA, ROOT, SHARED_DATA
from .ee_features import NODATA, S2_MARGIN

log = logging.getLogger(__name__)
WEIGHTS = ROOT / "weights"
_cache = {}


# ------------------------------------------------------------------ SatCLIP
def satclip_embed(lon, lat, device="cpu", batch=20_000):
    """256-d SatCLIP location embedding of (lon, lat) in degrees."""
    if "satclip" not in _cache:
        # register the package without running its __init__ (which imports lightning for training)
        import types
        pkg = types.ModuleType("satclip")
        pkg.__path__ = [str(WEIGHTS / "ext" / "satclip" / "satclip")]
        sys.modules.setdefault("satclip", pkg)
        from satclip.location_encoder import (LocationEncoder, get_neural_network,
                                              get_positional_encoding)
        ckpt = torch.load(WEIGHTS / "SatCLIP-ViT16-L40" / "satclip-vit16-l40.ckpt",
                          map_location="cpu", weights_only=False)
        hp = ckpt["hyper_parameters"]
        posenc = get_positional_encoding(hp["le_type"], hp["legendre_polys"],
                                         hp["harmonics_calculation"], hp["min_radius"],
                                         hp["max_radius"], hp["frequency_num"])
        nnet = get_neural_network(hp["pe_type"], posenc.embedding_dim, hp["embed_dim"],
                                  hp["capacity"], hp["num_hidden_layers"])
        sd = {k[k.index("nnet"):]: v for k, v in ckpt["state_dict"].items() if "nnet" in k}
        enc = LocationEncoder(posenc, nnet).double()
        enc.load_state_dict(sd)
        _cache["satclip"] = enc.eval()
    enc = _cache["satclip"].to(device)
    xy = torch.as_tensor(np.stack([lon, lat], 1), dtype=torch.float64)
    out = []
    with torch.no_grad():
        for lo in range(0, len(xy), batch):
            out.append(enc(xy[lo:lo + batch].to(device)).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 256), np.float32)


# ------------------------------------------------------------------ MOSAIKS
MOSAIKS_FILTERS, MOSAIKS_KERNEL, MOSAIKS_POOL, MOSAIKS_SEED = 512, 3, 9, 0


def s2_band_stats(own=DATA, every=10):
    """Per-band mean/std of the s2 rasters (label-free, all regions), cached to s2_stats.json."""
    path = Path(own) / "s2_stats.json"
    if path.exists():
        d = json.loads(path.read_text())
        return np.array(d["mean"], np.float32), np.array(d["std"], np.float32)
    files = sorted((Path(own) / "s2").glob("*/*.npz"))[::every]
    s = np.zeros(10); s2 = np.zeros(10); n = np.zeros(10)
    for f in files:
        x = np.load(f)["x"][:10].astype(np.float64).reshape(10, -1)
        ok = x > NODATA + 1
        s += np.where(ok, x, 0).sum(1); s2 += np.where(ok, x * x, 0).sum(1); n += ok.sum(1)
    mean = s / n
    std = np.sqrt(s2 / n - mean ** 2)
    path.write_text(json.dumps(dict(mean=mean.tolist(), std=std.tolist(), files=len(files))))
    return mean.astype(np.float32), std.astype(np.float32)


def mosaiks_weights(c_in=10, n=MOSAIKS_FILTERS, k=MOSAIKS_KERNEL, seed=MOSAIKS_SEED):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, c_in, k, k, generator=g)


@torch.no_grad()
def mosaiks_map(x, weights, pool=MOSAIKS_POOL, bias=-1.0):
    """Random convolutional features (Rolf et al. 2021, as in torchgeo's RCF): for standardised
    input x [C, H, W], relu(conv(x) + b) and relu(-conv(x) + b), each averaged over a
    pool x pool window around every pixel. Returns [2 * n_filters, H, W]."""
    conv = torch.nn.functional.conv2d(x[None], weights, padding=weights.shape[-1] // 2)
    f = torch.cat([torch.relu(conv + bias), torch.relu(-conv + bias)], 1)
    return torch.nn.functional.avg_pool2d(f, pool, stride=1, padding=pool // 2,
                                          count_include_pad=False)[0]


def mosaiks_dense(s2_raster, own=DATA, device="cpu"):
    """[1024, 128, 128] for one chip from its [13, 256, 256] s2 raster."""
    if "mosaiks" not in _cache:
        _cache["mosaiks"] = (mosaiks_weights().to(device), *s2_band_stats(own))
    w, mean, std = _cache["mosaiks"]
    x = s2_raster[:10].astype(np.float32)
    x = np.where(x > NODATA + 1, (x - mean[:, None, None]) / std[:, None, None], 0.0)
    f = mosaiks_map(torch.as_tensor(x, dtype=torch.float32, device=device), w)
    m = S2_MARGIN
    return f[:, m:-m, m:-m].cpu().numpy()


# ------------------------------------------------------------------ Prithvi
def load_prithvi(device):
    d = WEIGHTS / "Prithvi-EO-1.0-100M"
    sys.path.insert(0, str(d))
    from prithvi_mae import PrithviViT
    cfg = json.loads((d / "config.json").read_text())["pretrained_cfg"]
    enc = PrithviViT(img_size=cfg["img_size"], patch_size=tuple(cfg["patch_size"]),
                     num_frames=cfg["num_frames"], in_chans=cfg["in_chans"],
                     embed_dim=cfg["embed_dim"], depth=cfg["depth"], num_heads=cfg["num_heads"],
                     mlp_ratio=cfg["mlp_ratio"])
    sd = torch.load(d / "Prithvi_EO_V1_100M.pt", map_location="cpu", weights_only=True)
    sd = {k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}
    sd = {k: v for k, v in sd.items() if k != "pos_embed"}        # fixed sin-cos, rebuilt
    missing, unexpected = enc.load_state_dict(sd, strict=False)
    assert set(missing) <= {"pos_embed"} and not unexpected, (missing, unexpected)
    return enc.eval().to(device), np.array(cfg["mean"], np.float32), np.array(cfg["std"], np.float32)


def prithvi_input(hls, mean, std):
    """[18, 224, 224] reflectance (3 frames x 6 bands) -> [6, 3, 224, 224] normalised as in the
    model's inference.py (reflectance x 10000, no-data -> 0.0001)."""
    x = hls.astype(np.float32).reshape(3, 6, *hls.shape[-2:])
    ok = x > NODATA + 1
    x = np.where(ok, (x * 10000 - mean[None, :, None, None]) / std[None, :, None, None], 0.0001)
    return x.transpose(1, 0, 2, 3)


@torch.no_grad()
def prithvi_tokens(enc, batch, device):
    """[B, 6, 3, 224, 224] -> [B, 14, 14, 2304]: per-frame 768-d tokens concatenated over frames."""
    x = torch.as_tensor(batch, dtype=torch.float32, device=device)
    with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
        out = enc.forward_features(x)[-1][:, 1:]                  # drop cls -> [B, 3*196, 768]
    b = out.shape[0]
    out = out.float().reshape(b, 3, 14, 14, -1).permute(0, 2, 3, 1, 4).reshape(b, 14, 14, -1)
    return out.cpu().numpy()


# ------------------------------------------------------------------ Clay
CLAY_S2 = ["blue", "green", "red", "rededge1", "rededge2", "rededge3", "nir", "nir08", "swir16",
           "swir22"]                                              # == S2_BANDS order


def load_clay(device):
    import yaml
    ext = WEIGHTS / "ext" / "clay"
    sys.path.insert(0, str(ext))
    from claymodel.model import Encoder
    enc = Encoder(mask_ratio=0.0, patch_size=8, shuffle=False, dim=1024, depth=24, heads=16,
                  dim_head=64, mlp_ratio=4)
    ckpt = torch.load(WEIGHTS / "Clay" / "v1.5" / "clay-v1.5.ckpt", map_location="cpu",
                      weights_only=False)
    sd = {k[len("model.encoder."):]: v for k, v in ckpt["state_dict"].items()
          if k.startswith("model.encoder.")}
    enc.load_state_dict(sd, strict=True)
    meta = yaml.safe_load(open(ext / "configs" / "metadata.yaml"))["sentinel-2-l2a"]
    assert meta["band_order"] == CLAY_S2
    mean = np.array([meta["bands"]["mean"][b] for b in CLAY_S2], np.float32)
    std = np.array([meta["bands"]["std"][b] for b in CLAY_S2], np.float32)
    waves = torch.tensor([meta["bands"]["wavelength"][b] * 1000 for b in CLAY_S2])
    return enc.eval().to(device), mean, std, waves


def clay_time_latlon(lon, lat, week=27):
    """Clay's 4 + 4 metadata encodings: (sin, cos) of ISO week and UTC hour, then of latitude and
    longitude. The composite has no acquisition time, so mid-year (week 27) and the Sentinel-2
    overpass (10:30 local solar time) are used."""
    wk = week * 2 * np.pi / 52
    hr = np.floor((10.5 - np.asarray(lon) / 15.0) % 24) * 2 * np.pi / 24
    la, lo = np.radians(lat), np.radians(lon)
    n = len(np.atleast_1d(lon))
    time = np.stack([np.full(n, np.sin(wk)), np.full(n, np.cos(wk)), np.sin(hr), np.cos(hr)], 1)
    latlon = np.stack([np.sin(la), np.cos(la), np.sin(lo), np.cos(lo)], 1)
    return time.astype(np.float32), latlon.astype(np.float32)


@torch.no_grad()
def clay_tokens(enc, pixels, time, latlon, waves, device):
    """[B, 10, 256, 256] normalised -> [B, 32, 32, 1024] patch tokens."""
    cube = dict(pixels=torch.as_tensor(pixels, dtype=torch.float32, device=device),
                time=torch.as_tensor(time, device=device),
                latlon=torch.as_tensor(latlon, device=device),
                gsd=torch.tensor(10.0, device=device), waves=waves.to(device))
    with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
        out = enc(cube)[0][:, 1:]
    b = out.shape[0]
    return out.float().reshape(b, 32, 32, -1).cpu().numpy()


# ------------------------------------------------------------------ driver
def run(model, regions=None, own=DATA, shared=SHARED_DATA, batch=16, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    src = Path(own) / ("hls" if model == "prithvi" else "s2")
    todo = []
    for idx in sorted((Path(shared) / "chips").glob("*/index.csv")):
        region = idx.parent.name
        if regions and region not in regions:
            continue
        for r in pd.read_csv(idx).itertuples():
            out = Path(own) / "emb" / model / region / f"{r.chip}.npy"
            f = src / region / f"{r.chip}.npz"
            if f.exists() and not out.exists():
                todo.append((f, out, r.lon, r.lat))
    log.info("%s: %d chips to embed on %s", model, len(todo), device)
    if not todo:
        return 0
    if model == "prithvi":
        enc, mean, std = load_prithvi(device)
    else:
        enc, mean, std, waves = load_clay(device)
    for lo in range(0, len(todo), batch):
        part = todo[lo:lo + batch]
        raw = [np.load(f)["x"] for f, *_ in part]
        if model == "prithvi":
            tok = prithvi_tokens(enc, np.stack([prithvi_input(x, mean, std) for x in raw]), device)
            tok = tok[:, 5:9, 5:9]
        else:
            px = np.stack([x[:10].astype(np.float32) for x in raw])
            ok = px > NODATA + 1
            px = np.where(ok, (px * 10000 - mean[None, :, None, None]) / std[None, :, None, None], 0.0)
            time, latlon = clay_time_latlon(np.array([p[2] for p in part]),
                                            np.array([p[3] for p in part]))
            tok = clay_tokens(enc, px, time, latlon, waves, device)[:, 7:25, 7:25]
        for (_, out, *_), t in zip(part, tok):
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(".tmp.npy")
            np.save(tmp, t.astype(np.float16))
            tmp.replace(out)
        if (lo // batch) % 20 == 0:
            log.info("%s: %d/%d", model, lo + len(part), len(todo))
    return len(todo)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=["prithvi", "clay"])
    ap.add_argument("--regions", nargs="*")
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    from .limits import apply
    apply()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")
    run(a.model, a.regions, batch=a.batch)
