"""Boundary score for 8-class checkpoints: IoU counted only on pixels within --band px of a label class boundary.

    python -m fusion.eval_boundary results/<sub>/<run>.json [...] --out-sub loss_r10/boundary [--band 3]

For each run file (train8) the checkpoint is loaded and scored on the run's test chunks at 0.1 m with the embedding
present (variant `base`), exactly as evaluate8, twice: all pixels (must equal the run file) and the boundary band
(pixels at most --band px, Chebyshev, from a change of class between two labelled pixels). Writes
results/<out-sub>/<name>.json with the two 8 x 8 confusion matrices per site (rows = truth).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .common import IGNORE, load_config
from .data import AuxStore, Tiles, finish
from .loss_mlm import label_boundary
from .model import build, load_trainable
from .train import AUX_CH, DATE_TAGS
from .train8 import K, train_tags_for, variants8


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out-sub", required=True)
    ap.add_argument("--band", type=int, default=3)
    a = ap.parse_args()
    cfg = load_config()
    data, device = Path(cfg["data_dir"]), torch.device("cuda")
    by_name = {c["name"]: c for c in json.loads((data / "chunks8.json").read_text())}
    for rp in a.runs:
        r = json.loads(Path(rp).read_text())
        out = Path(cfg["results_dir"]) / a.out_sub / f"{r['name']}.json"
        if out.exists():
            continue
        inputs = r["inputs"]
        assert r["train_tags"] == ["flight"], "flight-year runs only"
        train_tags, eval_tag, _ = train_tags_for()
        store = AuxStore(data, [by_name[n] for n in r["train_chunks"]], cfg["sites"], inputs, train_tags)
        test_store = AuxStore(data, [by_name[n] for n in r["test_chunks"]], cfg["sites"], inputs, list(dict.fromkeys(["flight", eval_tag] + DATE_TAGS)))
        norm = {i: store.stats(r["train_chunks"], i, train_tags) for i in inputs}
        variants = variants8(inputs, cfg["shift_px"])[:1]
        ds = Tiles(data, r["test_chunks"], inputs, test_store, norm, False, variants=[v for _, v in variants], sub="tiles8", train_tags=[eval_tag])
        model = build(r.get("arch", "resnet18"), sum(AUX_CH[i] for i in inputs), r["fusion"] if inputs else cfg["fusion"], False, n_out=K).to(device)
        load_trainable(model, torch.load(data / "ckpt8" / f"{r['name']}.pt", map_location="cpu"))
        model.eval()
        sites = sorted({ds.site_of(i) for i in range(len(ds))})
        cm = {s: torch.zeros(2, K * K, dtype=torch.long, device=device) for s in sites}
        for x, y, aux, _, idx in DataLoader(ds, batch_size=cfg["batch"], num_workers=cfg["workers"], shuffle=False):
            x, y, aux = finish(x.to(device), False), y.to(device).long(), aux.to(device)
            with torch.autocast("cuda"):
                pred = model(x, aux[:, 0]).argmax(1)
            band = F.max_pool2d(label_boundary(y, IGNORE).float()[:, None], 2 * a.band + 1, 1, a.band)[:, 0] > 0
            for j, i in enumerate(idx):
                s = ds.site_of(int(i))
                ok = y[j] != IGNORE
                cm[s][0] += torch.bincount(y[j][ok] * K + pred[j][ok], minlength=K * K)
                ok = ok & band[j]
                cm[s][1] += torch.bincount(y[j][ok] * K + pred[j][ok], minlength=K * K)
        res = dict(name=r["name"], band_px=a.band, all={s: c[0].view(K, K).tolist() for s, c in cm.items()},
                   band={s: c[1].view(K, K).tolist() for s, c in cm.items()})
        same = all(np.array_equal(np.array(res["all"][s]), np.array(r["confusion"][s])[0]) for s in sites)
        res["all_equals_run_file"] = bool(same)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res))
        print(r["name"], "all pixels equal to run file:", same, flush=True)


if __name__ == "__main__":
    main()
