"""What happens when the satellite input is not available: score the trained fused models with the
input replaced by its training mean (zero after standardising), per input and all at once.

Reads the checkpoints in data/ckpt (binary runs), no retraining. Same test tiles as train.py.
Writes results/missing.csv: one row per run, site and variant (base, mean, mean:<input>).

    python -m fusion.missing
    python -m fusion.missing --only film_drop late_drop --out dropout_designs.csv   # round five: a new file
"""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from .common import load_config
from .data import AuxStore, Tiles
from .model import build
from .train import AUX_CH, evaluate, make_splits


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config")
    ap.add_argument("--only", nargs="*", help="score only runs whose name contains one of these; rows are added to the output")
    ap.add_argument("--out", default="missing.csv", help="results file (rows of other runs already in it are kept)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    torch.set_num_threads(1)
    data, res = Path(cfg["data_dir"]), Path(cfg["results_dir"])
    chunks = json.loads((data / "chunks.json").read_text())
    by_name = {c["name"]: c for c in chunks}
    splits = make_splits(chunks, cfg)
    device = torch.device("cuda")
    rows, stores = [], {}
    if a.only and (res / a.out).exists():
        old = pd.read_csv(res / a.out)
        rows = old[~old.run.apply(lambda n: any(k in n for k in a.only))].to_dict("records")
    for f in sorted((res / "runs").glob("*.json")):
        if a.only and not any(k in f.stem for k in a.only):
            continue
        r = json.loads(f.read_text())
        ckpt = data / "ckpt" / f"{r['name']}.pt"
        if not r["inputs"] or r["shuffle_train"] or not ckpt.exists():
            continue
        inputs = r["inputs"]
        train_names, test_names = splits[r["split"]]
        key = (r["split"], tuple(inputs))
        if key not in stores:
            st = AuxStore(data, [by_name[n] for n in train_names], cfg["sites"], inputs)
            stores[key] = ({i: st.stats(train_names, i) for i in inputs},
                           AuxStore(data, [by_name[n] for n in test_names], cfg["sites"], inputs))
        norm, test_store = stores[key]
        variants = [("base", {}), ("mean", {i: ("mean", (0, 0), False) for i in inputs})]
        if len(inputs) > 1:
            variants += [(f"mean:{i}", {i: ("mean", (0, 0), False)}) for i in inputs]
        test = Tiles(data, test_names, inputs, test_store, norm, False, variants=[v for _, v in variants],
                     max_per_chunk=cfg["eval_tiles_per_chunk"])
        model = build(r["arch"], sum(AUX_CH[i] for i in inputs), r["fusion"], False).to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        out = evaluate(model, test, [n for n, _ in variants], device, cfg["batch"], cfg["workers"], cfg["edge_px"])
        for site, s in out["sites"].items():
            if site == "overall" and len(out["sites"]) == 2:
                continue
            for v, d in s["variants"].items():
                rows.append(dict(run=r["name"], arch=r["arch"], arm=r["arm"], fusion=r["fusion"], split=r["split"], seed=r["seed"], site=site,
                                 variant=v, mangrove_iou=d["mangrove_iou"], precision=d["precision"], recall=d["recall"]))
        b = out["sites"]["overall"]["variants"]
        print(r["name"], {v: round(b[v]["mangrove_iou"], 4) for v in b}, flush=True)
        assert abs(b["base"]["mangrove_iou"] - r["sites"]["overall"]["variants"]["base"]["mangrove_iou"]) < 2e-3, "checkpoint does not reproduce its run"
        pd.DataFrame(rows).round(5).to_csv(res / a.out, index=False)


if __name__ == "__main__":
    main()
