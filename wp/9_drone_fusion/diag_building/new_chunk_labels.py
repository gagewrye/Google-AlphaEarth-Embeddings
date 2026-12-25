"""Do the 11 new chunks hide buildings under other labels? Run the OLD drone-only within8 checkpoints
(which never saw these chunks) on every tile of the 11 new chunks and tabulate, per chunk, how many pixels
they call building and what the new hand labels say those pixels are. Also the reverse (label building,
predicted as what). Writes diag_building/new_chunk_labels.csv."""
import json, sys
from pathlib import Path
import numpy as np, torch, pandas as pd
sys.path.insert(0, ".")
from fusion.common import IGNORE, load_config
from fusion.data import Tiles, finish
from fusion.model import build
from torch.utils.data import DataLoader

CL = ["mangrove", "other_tree", "low_veg", "water", "bare", "building", "road", "car"]


def main():
    cfg = load_config(); data = Path(cfg["data_dir"]); dev = torch.device("cuda")
    old = set(json.loads(Path("results/runs8/resnet18_8class_drone_within8_s0.json").read_text())["train_chunks"])
    new = [c for c in json.loads(Path("results/runs8_r8/resnet18_8class_drone_within8_r8_s0.json").read_text())["train_chunks"] if c not in old]
    rows = []
    for seed in range(3):
        m = build("resnet18", 0, "bottleneck", False, n_out=8).to(dev)
        m.load_state_dict(torch.load(data / "ckpt8" / f"resnet18_8class_drone_within8_s{seed}.pt", map_location=dev)); m.eval()
        for c in new:
            ds = Tiles(data, [c], [], None, {}, False, sub="tiles8")
            cm = np.zeros((8, 8), np.int64)
            with torch.no_grad(), torch.autocast("cuda"):
                for x, y, _, _, _ in DataLoader(ds, batch_size=16, num_workers=4):
                    x, y = finish(x.to(dev), False), y.to(dev).long()
                    p = m(x).argmax(1); ok = y != IGNORE
                    cm += torch.bincount(y[ok] * 8 + p[ok], minlength=64).view(8, 8).cpu().numpy()
            pb = cm[:, 5]
            rows.append(dict(seed=seed, chunk=c, labelled_px=int(cm.sum()), label_building=int(cm[5].sum()), pred_building=int(pb.sum()),
                             pred_building_pct=round(100 * pb.sum() / cm.sum(), 3),
                             **{f"predbld_lab_{k}": int(v) for k, v in zip(CL, pb)},
                             pred_road=int(cm[:, 6].sum()), label_road=int(cm[6].sum())))
            print(rows[-1], flush=True)
    df = pd.DataFrame(rows); df.to_csv("diag_building/new_chunk_labels.csv", index=False)
    g = df.groupby("chunk").mean(numeric_only=True).round(0)
    pd.set_option("display.width", 250); print(g.to_string())


if __name__ == "__main__":
    main()
