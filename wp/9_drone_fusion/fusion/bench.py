"""Cost of each arm and fusion design: parameters, multiply-adds, time and memory; and of the satellite data.

  parameters      trainable parameters
  gmacs_tile      multiply-accumulates of one forward pass on a 512 px tile, counted over Conv2d and
                  Linear layers with forward hooks (the layers that carry essentially all of the cost;
                  SegFormer's attention matmuls are not counted, so its figure is a lower bound)
  infer_ms_tile   forward time per 512 px tile at batch 16, mixed precision, on the GPU
  infer_peak_gb   peak GPU memory of that forward pass
  train_ms_crop   forward + backward + optimiser step per 448 px crop at batch 16
  train_peak_gb   peak GPU memory of that training step
Random inputs; no drone data is read. Writes results/cost_models.csv.

--fetch times fresh Earth Engine requests for a sample of chunks (nothing is saved) and measures
the stored size of the rasters already in data/ee. Writes results/cost_data.csv.

    python -m fusion.bench [--cpu-only] [--fetch]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .common import load_config
from .model import build, jaccard_bce

CONFIGS = [("resnet18", "drone", "none"),
           ("resnet18", "drone_s2", "bottleneck"), ("resnet18", "drone_ae", "bottleneck"), ("resnet18", "drone_both", "bottleneck"),
           ("resnet18", "drone_s2", "film"), ("resnet18", "drone_ae", "film"),
           ("resnet18", "drone_s2", "early"), ("resnet18", "drone_ae", "early"),
           ("segformer", "drone", "none"), ("segformer", "drone_s2", "bottleneck"), ("segformer", "drone_ae", "bottleneck"),
           ("segformer", "drone_both", "bottleneck")]
AUX_CH = dict(s2=13, ae=64)


def count_macs(model, *inputs):
    """Multiply-accumulates of Conv2d and Linear layers in one forward pass (bias adds not counted)."""
    total = [0]

    def hook(m, i, o):
        if isinstance(m, nn.Conv2d):
            total[0] += o.numel() * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]
        else:
            total[0] += o.numel() * m.in_features
    hs = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    with torch.no_grad():
        model.eval()(*inputs)
    for h in hs:
        h.remove()
    return total[0]


def bench_model(arch, aux_ch, fusion, device, batch=16, reps=30, pretrained=False):
    model = build(arch, aux_ch, fusion if aux_ch else "bottleneck", pretrained)
    row = dict(parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    row["gmacs_tile"] = count_macs(model, torch.zeros(1, 3, 512, 512), torch.zeros(1, aux_ch, 16, 16)) / 1e9
    if device.type != "cuda":
        return row
    model.to(device)
    sync = torch.cuda.synchronize
    x, a = torch.randn(batch, 3, 512, 512, device=device), torch.randn(batch, aux_ch, 16, 16, device=device)
    model.eval()
    with torch.no_grad(), torch.autocast("cuda"):
        for _ in range(5):
            model(x, a)
        torch.cuda.reset_peak_memory_stats()
        sync()
        t = time.perf_counter()
        for _ in range(reps):
            model(x, a)
        sync()
    row["infer_ms_tile"] = (time.perf_counter() - t) / reps / batch * 1e3
    row["infer_peak_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
    x, a = torch.randn(batch, 3, 448, 448, device=device), torch.randn(batch, aux_ch, 14, 14, device=device)
    y = torch.randint(0, 2, (batch, 448, 448), device=device)
    opt = torch.optim.AdamW(model.parameters(), 1e-5)
    scaler = torch.amp.GradScaler()
    model.train()

    def step():
        with torch.autocast("cuda"):
            loss = jaccard_bce(model(x, a), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    for _ in range(5):
        step()
    torch.cuda.reset_peak_memory_stats()
    sync()
    t = time.perf_counter()
    for _ in range(reps):
        step()
    sync()
    row["train_ms_crop"] = (time.perf_counter() - t) / reps / batch * 1e3
    row["train_peak_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
    del model, opt
    torch.cuda.empty_cache()
    return row


def data_cost(cfg, fetch, n_sample=8):
    """Stored bytes per hectare of the rasters in data/ee, and (fetch) seconds per fresh request."""
    from .fetch_ee import ae_image, chunk_grid, ee_grid, s2_image, s2_windows
    data = Path(cfg["data_dir"])
    chunks = json.loads((data / "chunks.json").read_text())
    rows = []
    for inp in ("s2", "ae"):
        size = ha_pad = ha = raw = 0
        for c in chunks:
            s = cfg["sites"][c["site"]]
            f = data / "ee" / (f"{c['name']}_ae{s['year']}.npz" if inp == "ae" else f"{c['name']}_s2_{s['year']}.npz")
            z = np.load(f)
            size += f.stat().st_size
            raw += z["x"].size * 2                                   # float16
            ha_pad += z["x"].shape[1] * z["x"].shape[2] * cfg["cell_m"] ** 2 / 1e4
            l, b, r, t = c["bounds"]
            ha += (r - l) * (t - b) / 1e4
        rows.append(dict(input=inp, layer="flight year", chunks=len(chunks), footprint_ha=ha, fetched_ha=ha_pad,
                         stored_mb=size / 2 ** 20, raw_float16_mb=raw / 2 ** 20,
                         stored_kb_per_fetched_ha=size / 1024 / ha_pad, stored_kb_per_footprint_ha=size / 1024 / ha))
    if fetch:
        import ee
        ee.Initialize(project=cfg["project"])
        rng = np.random.default_rng(0)
        sample = [chunks[i] for i in rng.choice(len(chunks), n_sample, replace=False)]
        for r in rows:
            secs, has = [], 0
            for c in sample:
                s = cfg["sites"][c["site"]]
                g = chunk_grid(c["bounds"], cfg["cell_m"], cfg["pad_px"])
                img = ae_image(ee, s["year"]) if r["input"] == "ae" else s2_image(ee, cfg, *s2_windows(s)[str(s["year"])])
                t = time.perf_counter()
                ee.data.computePixels({"expression": img, "fileFormat": "NUMPY_NDARRAY",
                                       "grid": ee_grid(s["crs"], *g, cfg["cell_m"])})
                secs.append(time.perf_counter() - t)
                has += g[2] * g[3] * cfg["cell_m"] ** 2 / 1e4
            r.update(fetch_requests=len(sample), fetch_s_per_request=float(np.mean(secs)), fetch_s_per_100ha=sum(secs) / has * 100)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config")
    ap.add_argument("--cpu-only", action="store_true")
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--skip-models", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    res = Path(cfg["results_dir"])
    res.mkdir(parents=True, exist_ok=True)
    if not a.skip_models:
        device = torch.device("cuda" if torch.cuda.is_available() and not a.cpu_only else "cpu")
        rows = []
        for arch, arm, fusion in CONFIGS:
            aux = sum(AUX_CH[i] for i in cfg["arms"][arm])
            rows.append(dict(arch=arch, arm=arm, fusion=fusion, aux_channels=aux, **bench_model(arch, aux, fusion, device)))
            print(rows[-1], flush=True)
        df = pd.DataFrame(rows)
        base = df.groupby("arch").parameters.transform("first"), df.groupby("arch").gmacs_tile.transform("first")
        df["added_parameters"], df["added_gmacs"] = df.parameters - base[0], df.gmacs_tile - base[1]
        df.round(4).to_csv(res / "cost_models.csv", index=False)
    if a.fetch or a.skip_models:
        d = data_cost(cfg, a.fetch)
        d.round(3).to_csv(res / "cost_data.csv", index=False)
        print(d.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
