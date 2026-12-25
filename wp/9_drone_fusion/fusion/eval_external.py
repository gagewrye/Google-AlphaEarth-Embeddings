"""Score 8-class checkpoints on the 0.3 m partner-resolution proxy and on the external hold-outs.

    python -m fusion.eval_external results/runs8_r8/resnet18_8class_drone_within8_r8_s0.json [...] --out-sub ext_r9/eval

For each run file (written by train8) the checkpoint data/ckpt8/<name>.pt is loaded and scored on:
  proxy03    the run's test chunks downsampled to 0.3 m (fusion.proxy03), windowed as on the partner mosaics.
             A PROXY for the partner mosaics, not a drone result. Fused models: `base` (embedding present) and
             `mean` (embedding missing).
  oem_val    OpenEarthMap val.txt images that have their image (384), native pixel size, labels mapped as
             external.OEM_MAP (v1), whole image. No embedding (the missing input).
  fn_val     FloodNet subset val tiles (217) at 0.1 m, 256 px, whole tile. No embedding.
Writes results/<out-sub>/<name>.json: 8 x 8 confusion matrices (rows = truth) only.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .common import IGNORE, load_config
from .data import AuxStore, finish
from .external import EvalExt
from .model import build, load_trainable
from .proxy03 import load as load03, predict_proxy
from .train import AUX_CH
from .train8 import K


def confusion(y, p):
    ok = y != IGNORE
    return np.bincount(y[ok].astype(np.int64) * K + p[ok], minlength=K * K).reshape(K, K)


@torch.no_grad()
def score_ext(model, ds, aux_ch, device, batch=1):      # batch 1: image sizes differ
    cm = torch.zeros(K * K, dtype=torch.long, device=device)
    for x, y in DataLoader(ds, batch_size=batch, num_workers=2):
        x, y = finish(x.to(device), False), y.to(device).long()
        n = x.shape[-1] // 32
        aux = torch.zeros(x.shape[0], aux_ch, x.shape[-2] // 32, n, device=device) if aux_ch else None
        with torch.autocast("cuda", enabled=device.type == "cuda"):
            p = model(x, aux).argmax(1)
        ok = y != IGNORE
        cm += torch.bincount(y[ok] * K + p[ok], minlength=K * K)
    return cm.view(K, K).cpu().numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out-sub", required=True)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--skip", default="", help="comma list of oem_val,fn_val,proxy03 to leave out")
    a = ap.parse_args()
    cfg = load_config()
    data = Path(cfg["data_dir"])
    device = torch.device("cuda")
    by_name = {c["name"]: c for c in json.loads((data / "chunks8.json").read_text())}
    skip = set(filter(None, a.skip.split(",")))
    sets = {k: EvalExt(*v) for k, v in {"oem_val": ("oem", "val"), "fn_val": ("floodnet", "val")}.items() if k not in skip}
    for rp in a.runs:
        r = json.loads(Path(rp).read_text())
        out = Path(cfg["results_dir"]) / a.out_sub / f"{r['name']}.json"
        if out.exists() and not a.force:
            print(f"{r['name']}: done already"); continue
        t0 = time.time()
        inputs = r["inputs"]
        aux_ch = sum(AUX_CH[i] for i in inputs)
        model = build(r.get("arch", "resnet18"), aux_ch, r["fusion"] if inputs else cfg["fusion"], False, n_out=K)
        load_trainable(model, torch.load(data / "ckpt8" / f"{r['name']}.pt", map_location="cpu"))
        model.to(device).eval()
        res = dict(name=r["name"], run_file=str(rp), arm=r["arm"], inputs=inputs, seed=r["seed"], split=r["split"],
                   ext=r.get("ext", {}), aux_dropout=r.get("aux_dropout", 0), date=time.strftime("%Y-%m-%d"))
        if "proxy03" not in skip:
            store = norm = None
            if inputs:
                assert r["train_tags"] == ["flight"], "proxy scoring implemented for flight-year models only"
                store = AuxStore(data, [by_name[n] for n in r["train_chunks"] + r["test_chunks"]], cfg["sites"], inputs, ["flight"])
                norm = {i: store.stats(r["train_chunks"], i, ["flight"]) for i in inputs}
            variants = ["base", "mean"] if inputs else ["base"]
            cms = {}
            for c in r["test_chunks"]:
                img, lab, meta = load03(data, c)
                pred = predict_proxy(model, img, meta, c, device, store, norm, inputs, variants)
                lab = np.asarray(lab)
                for v in variants:
                    cms.setdefault(meta["site"], {}).setdefault(v, np.zeros((K, K), np.int64))
                    cms[meta["site"]][v] += confusion(lab, pred[v])
            res["proxy03"] = {s: {v: c.tolist() for v, c in d.items()} for s, d in cms.items()}
        for k, ds in sets.items():
            res[k] = score_ext(model, ds, aux_ch, device).tolist()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res))
        print(f"{r['name']}: scored in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
