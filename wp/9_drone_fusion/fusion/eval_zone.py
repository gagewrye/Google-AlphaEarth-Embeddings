"""Score 8-class checkpoints on the held-out blocks of a hand-relabelled partner zone (data/zone189, 0.3 m).

    python -m fusion.eval_zone results/.../<run>.json [...] --out-sub zone_r11/eval

The blocks are predicted as predict_ae.py runs a mosaic with --up 1: native 0.3 m pixels, 1024 px windows with a
128 px margin, the AlphaEarth map at the 32 px cells of the zone grid. Raw model output: no water rule, no mangrove
gate, no canopy-height correction. Fused models: `base` (embedding present) and `mean` (embedding missing).
Writes results/<out-sub>/<name>.json: 8 x 8 confusion matrices (rows = hand label) per block only.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .common import IGNORE, load_config
from .data import AuxStore, finish
from .model import build, load_trainable, set_gsd
from .train import AUX_CH
from .train8 import K

CORE, MARGIN = 1024, 128


@torch.no_grad()
def predict_block(model, img, ae, box, device, variants):
    x0, y0, x1, y1 = box
    S = CORE + 2 * MARGIN
    n = S // 32
    H, W = img.shape[1:]
    out = {v: np.zeros((y1 - y0, x1 - x0), np.uint8) for v in variants}
    r_start, c_start = y0 // CORE * CORE, x0 // CORE * CORE          # the window grid of a whole-zone run
    for r in range(r_start, y1, CORE):
        for c in range(c_start, x1, CORE):
            ys, xs = r - MARGIN, c - MARGIN
            win = np.zeros((3, S, S), np.uint8)
            a1, b1, a2, b2 = max(ys, 0), max(xs, 0), min(ys + S, H), min(xs + S, W)
            win[:, a1 - ys:a2 - ys, b1 - xs:b2 - xs] = img[:, a1:a2, b1:b2]
            x = finish(torch.from_numpy(win)[None].to(device), False)
            aux = None
            if ae is not None:
                am = np.zeros((ae.shape[0], n, n), np.float32)
                cr, cc = ys // 32, xs // 32
                p1, q1, p2, q2 = max(cr, 0), max(cc, 0), min(cr + n, ae.shape[1]), min(cc + n, ae.shape[2])
                am[:, p1 - cr:p2 - cr, q1 - cc:q2 - cc] = ae[:, p1:p2, q1:q2]
                aux = torch.from_numpy(am)[None].to(device)
            with torch.autocast("cuda", enabled=device.type == "cuda"):
                feats = model.encode(x)
                for v in variants:
                    p = model.decode(feats, torch.zeros_like(aux) if v == "mean" else aux)[:, :K].argmax(1)[0].cpu().numpy().astype(np.uint8)
                    p = p[MARGIN:MARGIN + CORE, MARGIN:MARGIN + CORE]
                    ra, rb, ca, cb = max(r, y0), min(r + CORE, y1), max(c, x0), min(c + CORE, x1)
                    out[v][ra - y0:rb - y0, ca - x0:cb - x0] = p[ra - r:rb - r, ca - c:cb - c]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out-sub", required=True)
    ap.add_argument("--zone", default="zone189")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    data = Path(cfg["data_dir"])
    device = torch.device("cuda")
    z = data / a.zone
    meta = json.loads((z / "meta.json").read_text())
    img, lab, ae_raw = np.load(z / "image.npy", mmap_mode="r"), np.load(z / "label_test.npy", mmap_mode="r"), np.load(z / "ae.npy")
    by_name = {c["name"]: c for c in json.loads((data / "chunks8.json").read_text())}
    norms = {}
    for rp in a.runs:
        r = json.loads(Path(rp).read_text())
        out = Path(cfg["results_dir"]) / a.out_sub / f"{r['name']}.json"
        if out.exists() and not a.force:
            print(f"{r['name']}: done already"); continue
        t0 = time.time()
        inputs = r["inputs"]
        assert inputs in ([], ["ae"]) and r["train_tags"] == ["flight"]
        model = build(r.get("arch", "resnet18"), sum(AUX_CH[i] for i in inputs), r["fusion"] if inputs else cfg["fusion"], False,
                      n_out=K + (r.get("n_fine", 17) if r.get("fine") else 0), gsd=bool(r.get("gsd")), lora=r.get("lora", 0), lora_on=r.get("lora_on", "all"))     # 17: runs before n_fine was recorded (data/agentz codes)
        load_trainable(model, torch.load(data / "ckpt8" / f"{r['name']}.pt", map_location="cpu"))
        if r.get("gsd"):
            set_gsd(model, 0.3)                          # the partner zones are 0.3 m
        model.to(device).eval()
        ae = None
        if inputs:
            key = tuple(r["train_chunks"])
            if key not in norms:
                store = AuxStore(data, [by_name[n] for n in r["train_chunks"]], cfg["sites"], inputs, ["flight"])
                norms[key] = store.stats(r["train_chunks"], "ae", ["flight"])
            m, s = norms[key]
            ae = ((ae_raw - m[:, None, None]) / s[:, None, None]).astype(np.float32)
        variants = ["base", "mean"] if inputs else ["base"]
        res = dict(name=r["name"], run_file=str(rp), arm=r["arm"], seed=r["seed"], split=r["split"], ext=r.get("ext", {}),
                   zone=a.zone, date=time.strftime("%Y-%m-%d"), blocks={})
        for bn, box in meta["test_blocks"].items():
            pred = predict_block(model, img, ae, box, device, variants)
            x0, y0, x1, y1 = box
            y = np.asarray(lab[y0:y1, x0:x1])
            ok = y != IGNORE
            res["blocks"][bn] = {v: np.bincount(y[ok].astype(np.int64) * K + p[ok], minlength=K * K).reshape(K, K).tolist() for v, p in pred.items()}
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res))
        print(f"{r['name']}: scored in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
