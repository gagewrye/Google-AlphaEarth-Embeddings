"""Cost of the Hicks-style baselines beside our designs: parameters, multiply-adds, inference time.

Per 512 px tile of 0.1 m imagery. The tile classifier covers that area with 25 tiles of 100 px
(5 x 5; 500 of the 512 px), so its figure is 25 forward passes. Random inputs, mixed precision,
batch 16 tiles (400 classifier tiles). Writes results/cost_hicks.csv.

    python -m fusion.bench_hicks
"""
import time
from pathlib import Path

import pandas as pd
import torch

from .bench import count_macs
from .common import load_config
from .model import FusionUNet, HybridTile

ROWS = [("drone-only U-Net", lambda: FusionUNet(0, pretrained=False), 0, "unet"),
        ("U-Net + AlphaEarth, bottleneck", lambda: FusionUNet(64, "bottleneck", False), 64, "unet"),
        ("U-Net + AlphaEarth, film", lambda: FusionUNet(64, "film", False), 64, "unet"),
        ("U-Net + AlphaEarth, late (per-pixel hybrid)", lambda: FusionUNet(64, "late", False), 64, "unet"),
        ("U-Net + Sentinel-2, late (per-pixel hybrid)", lambda: FusionUNet(13, "late", False), 13, "unet"),
        ("EfficientNet-b0 tile classifier, drone only", lambda: HybridTile(0, False), 0, "tile"),
        ("hybrid tile classifier + Sentinel-2", lambda: HybridTile(13, False), 13, "tile"),
        ("hybrid tile classifier + AlphaEarth", lambda: HybridTile(64, False), 64, "tile")]


def main():
    cfg = load_config()
    device = torch.device("cuda")
    out = []
    for name, make, c, kind in ROWS:
        m = make()
        row = dict(model=name, parameters=sum(p.numel() for p in m.parameters()))
        if kind == "unet":
            row["gmacs_per_512_tile"] = count_macs(m, torch.zeros(1, 3, 512, 512), torch.zeros(1, c, 16, 16)) / 1e9
            x, a = torch.randn(16, 3, 512, 512, device=device), torch.randn(16, c, 16, 16, device=device)
        else:
            row["gmacs_per_512_tile"] = 25 * count_macs(m, torch.zeros(1, 3, 100, 100), torch.zeros(1, c)) / 1e9
            x, a = torch.randn(400, 3, 100, 100, device=device), torch.randn(400, c, device=device)
        m = m.to(device).eval()
        with torch.no_grad(), torch.autocast("cuda"):
            for _ in range(5):
                m(x, a)
            torch.cuda.synchronize()
            t = time.perf_counter()
            for _ in range(20):
                m(x, a)
            torch.cuda.synchronize()
        row["infer_ms_per_512_tile"] = (time.perf_counter() - t) / 20 / 16 * 1e3
        row["output"] = "0.1 m pixels" if kind == "unet" else "one class per 10 m tile"
        out.append(row)
        print(row, flush=True)
    pd.DataFrame(out).round(4).to_csv(Path(cfg["results_dir"]) / "cost_hicks.csv", index=False)


if __name__ == "__main__":
    main()
