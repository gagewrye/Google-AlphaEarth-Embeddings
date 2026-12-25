"""Building exposure during training under the site-balanced sampler (each site 1/3 of crops, tiles equal
within a site): expected share of crops whose tile holds building, and expected building share of sampled
pixels, old 9 vs new 20 chunks. Uses per-tile label counts from data/tiles8/<chunk>/labels.npy (whole tiles)."""
import json
from pathlib import Path
import numpy as np


def main():
    tr = {lab: json.loads(Path(f"results/{sub}/resnet18_8class_drone_{s}_s0.json").read_text())["train_chunks"]
          for lab, s, sub in (("9 chunks", "within8", "runs8"), ("20 chunks", "within8_r8", "runs8_r8"))}
    cache = {}
    for name, chunks in tr.items():
        by_site = {}
        for c in chunks:
            if c not in cache:
                m = json.loads((Path("data/tiles8") / c / "meta.json").read_text())
                lab = np.load(Path("data/tiles8") / c / "labels.npy", mmap_mode="r")
                b = np.array([(lab[t] == 5).sum() for t in range(lab.shape[0])], float)
                n = np.array([(lab[t] != 255).sum() for t in range(lab.shape[0])], float)
                cache[c] = (m["site"], b, n)
            s, b, n = cache[c]
            by_site.setdefault(s, []).append((b, n))
        p_tile, p_px = 0, 0
        for s, lst in by_site.items():
            b = np.concatenate([x[0] for x in lst]); n = np.concatenate([x[1] for x in lst])
            ws = 1 / len(by_site)
            p_tile += ws * (b > 1000).mean(); p_px += ws * (b / n).mean()
            print(f"  {name} {s}: {len(b)} tiles, tiles with >1000 building px {(b > 1000).mean():.3f}, mean building share {(b / n).mean():.4f}")
        print(f"{name}: share of sampled crops from a tile with >1000 building px {p_tile:.3f}; expected building pixel share {p_px:.4f}; "
              f"P(batch of 16 has such a tile) {1 - (1 - p_tile) ** 16:.3f}")


if __name__ == "__main__":
    main()
