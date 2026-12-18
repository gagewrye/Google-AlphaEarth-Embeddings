"""Shift control per direction, and the loss as a share of each input's own gain.

Sign convention of the variant `shift:<input>:dx,dy` (data.cell_index): for a drone tile at
ground position P the model is given the satellite raster's values at P + (10 dx, 10 dy) metres,
x east and y north. dx = +1 reads one pixel EAST of the truth; seen from the tile, the raster's
content has moved 10 m WEST. This is the correction for an orthomosaic that sits 10 m west of
where it should (its tiles show ground that is really 10 m further east).

From results/runs/*.json (site held out, ResNet18 bottleneck, one satellite input):
  shift_directions.csv   IoU lost per direction and shift size, mean and sd over seeds
  shift_share.csv        four-direction mean loss, the input's gain over drone only, and loss / gain

    python -m fusion.shifts
"""
import json
from pathlib import Path

import pandas as pd

from .common import load_config

NAMES = {(1, 0): "read east", (-1, 0): "read west", (0, 1): "read north", (0, -1): "read south"}


def main():
    cfg = load_config()
    res = Path(cfg["results_dir"])
    rows, base = [], []
    for f in sorted((res / "runs").glob("resnet18_drone*loso*.json")):
        r = json.loads(f.read_text())
        plain = not (r["shuffle_train"] or r.get("aux_dropout") or r.get("fusion_lr_mult", 1) != 1 or r["config"]["epochs"] != cfg["epochs"])
        if not plain or r["fusion"] not in ("none", "bottleneck") or len(r["inputs"]) > 1:
            continue
        site = r["split"][5:]
        v = r["sites"][site]["variants"]
        inp = r["inputs"][0] if r["inputs"] else "none"
        base.append(dict(site=site, input=inp, seed=r["seed"], iou=v["base"]["mangrove_iou"]))
        for name, d in v.items():
            if name.startswith("shift:"):
                dx, dy = (int(t) for t in name.split(":")[2].split(","))
                px = max(abs(dx), abs(dy))
                rows.append(dict(site=site, input=inp, seed=r["seed"], px=px, direction=NAMES[(dx // px, dy // px)],
                                 loss=v["base"]["mangrove_iou"] - d["mangrove_iou"]))
    df, base = pd.DataFrame(rows), pd.DataFrame(base)
    per = df.groupby(["site", "input", "px", "direction"]).loss.agg(["mean", "std"]).reset_index()
    per.round(4).to_csv(res / "shift_directions.csv", index=False)
    drone = base[base.input == "none"].set_index(["site", "seed"]).iou.rename("drone")
    g = base[base.input != "none"].join(drone, on=["site", "seed"])
    g["gain"] = g.iou - g.drone
    gain = g.groupby(["site", "input"]).gain.agg(["mean", "std"]).rename(columns={"mean": "gain", "std": "gain_sd"})
    mean4 = df.groupby(["site", "input", "px", "seed"]).loss.mean().groupby(["site", "input", "px"]).agg(["mean", "std"])
    mean4 = mean4.rename(columns={"mean": "loss", "std": "loss_sd"}).reset_index().join(gain, on=["site", "input"])
    mean4["loss_share_of_gain"] = mean4.loss / mean4.gain
    worst = df.groupby(["site", "input", "px", "direction"]).loss.mean().groupby(["site", "input", "px"]).agg(["max", "min"])
    mean4 = mean4.join(worst.rename(columns={"max": "worst_direction_loss", "min": "best_direction_loss"}), on=["site", "input", "px"])
    mean4.round(4).to_csv(res / "shift_share.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_rows", 100):
        print(per.pivot_table(index=["site", "input", "px"], columns="direction", values="mean").round(4).to_string())
        print(per.pivot_table(index=["site", "input", "px"], columns="direction", values="std").round(4).to_string())
        print(mean4.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
