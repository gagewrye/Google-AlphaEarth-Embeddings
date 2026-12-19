"""Visual registration check: for a few ROIs, the aerial mosaic (1.6 m block means) beside the
Sentinel-2 composite and the first three principal components of the AlphaEarth embedding, all on the
same Lambert-93 extent, with the 10 m grid drawn over the aerial image. PNGs go to data_dir/figs
(imagery: never committed).

    python -m pubdrone.overlay [--chunks NAME ...]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .common import load_config


def stretch(x):
    lo, hi = np.nanpercentile(x, [2, 98])
    return np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config")
    ap.add_argument("--chunks", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data = Path(cfg["data_dir"])
    chunks = json.loads((data / "chunks8.json").read_text())
    names = a.chunks or [chunks[i]["name"] for i in np.linspace(0, len(chunks) - 1, 4).astype(int)]
    out = data / "figs"
    out.mkdir(exist_ok=True)
    for n in names:
        c = next(c for c in chunks if c["name"] == n)
        z = np.load(data / "agg" / f"{n}.npz")
        rgb = np.moveaxis(z["rgbn"][:3].astype(np.float32), 0, -1)
        l, t, cell = float(z["left"]), float(z["top"]), float(z["cell"])
        ext_a = [l, l + rgb.shape[1] * cell, t - rgb.shape[0] * cell, t]
        s2 = np.load(data / "ee" / f"{n}_s2_{c['year']}.npz")
        ae = np.load(data / "ee" / f"{n}_ae{c['year']}.npz")
        g = lambda f: [float(f["x0"]), float(f["x0"]) + f["x"].shape[2] * 10, float(f["y1"]) - f["x"].shape[1] * 10, float(f["y1"])]
        s2rgb = np.stack([stretch(s2["x"][i].astype(np.float32)) for i in (2, 1, 0)], -1)
        e = ae["x"].astype(np.float32).reshape(64, -1).T
        e = e - e.mean(0)
        pc = (e @ np.linalg.svd(e, full_matrices=False)[2][:3].T).reshape(ae["x"].shape[1], ae["x"].shape[2], 3)
        pc = np.stack([stretch(pc[..., i]) for i in range(3)], -1)
        fig, ax = plt.subplots(1, 3, figsize=(15, 5.4))
        ax[0].imshow(np.nan_to_num(rgb / 255), extent=ext_a)
        x0, x1, y0, y1 = g(s2)
        for x in np.arange(x0, x1 + 1, 10):
            ax[0].axvline(x, color="w", lw=0.2, alpha=0.5)
        for y in np.arange(y0, y1 + 1, 10):
            ax[0].axhline(y, color="w", lw=0.2, alpha=0.5)
        ax[1].imshow(s2rgb, extent=g(s2))
        ax[2].imshow(pc, extent=g(ae))
        for k, title in enumerate(["aerial 0.2 m (1.6 m means) + 10 m grid", "Sentinel-2 flight window", "AlphaEarth PCs"]):
            ax[k].set_xlim(ext_a[:2])
            ax[k].set_ylim(ext_a[2:])
            ax[k].set_title(title, fontsize=9)
            ax[k].tick_params(labelsize=6)
        fig.suptitle(n, fontsize=10)
        fig.tight_layout()
        fig.savefig(out / f"{n}.png", dpi=110)
        plt.close(fig)
        print(out / f"{n}.png")


if __name__ == "__main__":
    main()
