"""Per-class L2 norm of the output head (3x3 conv, 16 -> 8) and its bias, for every within8 / within8_r8 checkpoint."""
from pathlib import Path
import torch, numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
for split in ["within8", "within8_r8"]:
    for m in ["drone", "drone_ae_bottleneck", "drone_ae_bottleneck_drop0.3"]:
        for s in range(8):
            for d in [Path("data/ckpt8")]:
                p = d / f"resnet18_8class_{m}_{split}_s{s}.pt"
                if not p.exists(): continue
                sd = torch.load(p, map_location="cpu")
                w = sd["head.weight"].float(); b = sd["head.bias"].float()
                print(f"{m:28s} {split:11s} s{s} |w_c| {w.flatten(1).norm(dim=1).numpy()}  bias {b.numpy()}")
