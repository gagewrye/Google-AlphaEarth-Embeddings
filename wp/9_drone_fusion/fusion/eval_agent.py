"""Score 8-class checkpoints on the agent-labelled test tiles (data/agentz, split "test": partner Zone 190, 0.3 m).

    python -m fusion.eval_agent results/.../<run>.json [...] --out-sub agent_r12/eval

Each 512 px tile is predicted whole at native 0.3 m with its own 32 px AlphaEarth cells; raw model output. The agent
labels carry no mangrove (it is unlabelled there), so a predicted mangrove pixel is counted as other tree.
Fused models: `base` (embedding present) and `mean` (embedding missing).
For a run with a fine-code head the fine prediction is the best fine code among the children of the predicted 8-class
class. Writes results/<out-sub>/<name>.json: an 8 x 8 confusion matrix (rows = agent label) and, with a fine head, an
n_fine x n_fine one, summed over the test tiles; nothing per tile.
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


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out-sub", required=True)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--v2", action="store_true", help="score against data/agentz_v2: consensus test patches, box mangrove, "
                    "guideline version 4 fine codes; the fine head is scored only for runs trained on those codes")
    ap.add_argument("--cons", action="store_true", help="score against data/agentz_cons: as --mbox, test patches kept only where a blind "
                    "second labeller gave the same class (build_agent_test_cons.py)")
    ap.add_argument("--mbox", action="store_true", help="score against data/agentz_mbox (mangrove = tree inside the partner boxes); "
                    "predicted mangrove is then kept as mangrove")
    ap.add_argument("--sub", default="", help="score against data/<sub> (e.g. agentz_v42: guideline 4.2 labels; agentz_both: pixels "
                    "where the 3.3 consensus label and the 4.2 label agree); box mangrove, predicted mangrove kept as mangrove")
    a = ap.parse_args()
    cfg = load_config()
    data = Path(cfg["data_dir"])
    device = torch.device("cuda")
    z = data / (a.sub if a.sub else "agentz_v2" if a.v2 else "agentz_cons" if a.cons else "agentz_mbox" if a.mbox else "agentz")
    meta = json.loads((z / "meta.json").read_text())
    idx = [i for i, t in enumerate(meta["tiles"]) if t["split"] == "test"]
    img, y8, fine, ae_raw = (np.load(z / f, mmap_mode="r") for f in ("image.npy", "y8.npy", "fine.npy", "ae.npy"))
    NF = len(meta["fine"])
    parent = torch.tensor(meta["parent"], device=device)
    by_name = {c["name"]: c for c in json.loads((data / "chunks8.json").read_text())}
    norms = {}
    for rp in a.runs:
        r = json.loads(Path(rp).read_text())
        out = Path(cfg["results_dir"]) / a.out_sub / f"{r['name']}.json"
        if out.exists() and not a.force:
            print(f"{r['name']}: done already"); continue
        t0 = time.time()
        inputs, nf_run = r["inputs"], (r.get("n_fine", 17) if r.get("fine") else 0)
        has_fine = nf_run == NF                      # fine codes of the run are those of this cache
        assert inputs in ([], ["ae"]) and r["train_tags"] == ["flight"]
        model = build(r.get("arch", "resnet18"), sum(AUX_CH[i] for i in inputs), r["fusion"] if inputs else cfg["fusion"], False,
                      n_out=K + nf_run, gsd=bool(r.get("gsd")), lora=r.get("lora", 0), lora_on=r.get("lora_on", "all"))
        load_trainable(model, torch.load(data / "ckpt8" / f"{r['name']}.pt", map_location="cpu"))
        if r.get("gsd"):
            set_gsd(model, 0.3)                          # the partner zones are 0.3 m
        model.to(device).eval()
        if inputs:
            key = tuple(r["train_chunks"])
            if key not in norms:
                store = AuxStore(data, [by_name[n] for n in r["train_chunks"]], cfg["sites"], inputs, ["flight"])
                norms[key] = store.stats(r["train_chunks"], "ae", ["flight"])
            m, s = norms[key]
        variants = ["base", "mean"] if inputs else ["base"]
        cm8 = {v: torch.zeros(K * K, dtype=torch.long, device=device) for v in variants}
        cmf = {v: torch.zeros(NF * NF, dtype=torch.long, device=device) for v in variants}
        with torch.no_grad():
            for i in idx:
                x = finish(torch.from_numpy(np.array(img[i]))[None].to(device), False)
                aux = torch.from_numpy(((np.array(ae_raw[i]) - m[:, None, None]) / s[:, None, None]).astype(np.float32))[None].to(device) if inputs else None
                y = torch.from_numpy(np.array(y8[i])).to(device).long()
                yf = torch.from_numpy(np.array(fine[i])).to(device).long()
                with torch.autocast("cuda", enabled=True):
                    feats = model.encode(x)
                    for v in variants:
                        lg = model.decode(feats, torch.zeros_like(aux) if v == "mean" else aux)[0].float()
                        p = lg[:K].argmax(0)
                        if not (a.mbox or a.cons or a.v2 or a.sub):
                            p = torch.where(p == 0, 1, p)                      # no mangrove in the agent labels
                        ok = y != IGNORE
                        cm8[v] += torch.bincount(y[ok] * K + p[ok], minlength=K * K)
                        if has_fine:
                            lf = lg[K:K + NF].masked_fill(parent[:, None, None] != p[None], float("-inf"))
                            pf = lf.argmax(0)
                            ok = yf != IGNORE
                            cmf[v] += torch.bincount(yf[ok] * NF + pf[ok], minlength=NF * NF)
        res = dict(name=r["name"], run_file=str(rp), arm=r["arm"], seed=r["seed"], split=r["split"], ext=r.get("ext", {}), fine=r.get("fine", 0),
                   n_tiles=len(idx), date=time.strftime("%Y-%m-%d"), fine_codes=meta["fine"],
                   cm8={v: c.view(K, K).cpu().tolist() for v, c in cm8.items()},
                   cm_fine={v: c.view(NF, NF).cpu().tolist() for v, c in cmf.items()} if has_fine else {})
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res))
        print(f"{r['name']}: scored in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
