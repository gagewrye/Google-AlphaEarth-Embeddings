"""Score an average of several 8-class checkpoints (seeds, or two kinds of model) on the partner test sets, as the delivered
zone maps are made: softmax probabilities averaged over the models, then the most likely class.

    python -m fusion.eval_ens --name <label> --out-sub seg_r14/ens results/.../<run>.json [...]

Test sets: the two held-out blocks of the Zone 189 hand relabel (as eval_zone: 1024 px windows, 128 px margin) and the
Zone 190 agent tiles under data/agentz_v42 (guideline 4.2 labels) and data/agentz_both (pixels where the 3.3 consensus and
4.2 labels agree), as eval_agent --sub. Variants: `base` (embedding present) and `mean` (embedding blank, models that take one).
Writes results/<out-sub>/<label>.json with one 8 x 8 confusion matrix (rows = label) per test set and variant; refuses to overwrite.
"""
import argparse
import json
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
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out-sub", required=True)
    a = ap.parse_args()
    cfg = load_config()
    data, device = Path(cfg["data_dir"]), torch.device("cuda")
    out = Path(cfg["results_dir"]) / a.out_sub / f"{a.name}.json"
    assert not out.exists(), "refusing to overwrite"
    by_name = {c["name"]: c for c in json.loads((data / "chunks8.json").read_text())}
    models, norm = [], None
    for rp in a.runs:
        r = json.loads(Path(rp).read_text())
        inputs = r["inputs"]
        assert inputs in ([], ["ae"]) and r["train_tags"] == ["flight"] and not r.get("fine")
        m = build(r.get("arch", "resnet18"), sum(AUX_CH[i] for i in inputs), r["fusion"] if inputs else cfg["fusion"], False, n_out=K,
                  gsd=bool(r.get("gsd")), lora=r.get("lora", 0), lora_on=r.get("lora_on", "all"))
        load_trainable(m, torch.load(data / "ckpt8" / f"{r['name']}.pt", map_location="cpu"))
        set_gsd(m, 0.3)
        models.append((m.to(device).eval(), bool(inputs)))
        if inputs:
            key = tuple(r["train_chunks"])
            assert norm is None or norm[0] == key, "the models must share a training split"
            if norm is None:
                store = AuxStore(data, [by_name[n] for n in key], cfg["sites"], inputs, ["flight"])
                norm = (key, *store.stats(list(key), "ae", ["flight"]))
    variants = ["base", "mean"] if any(u for _, u in models) else ["base"]

    def probs(x, aux, v):
        p = 0
        with torch.autocast("cuda"):
            for m, uses in models:
                ax = None if not uses else torch.zeros_like(aux) if v == "mean" else aux
                p = p + m(x, ax)[:, :K].float().softmax(1)
        return p

    std = lambda e: ((e - norm[1][:, None, None]) / norm[2][:, None, None]).astype(np.float32)
    res = dict(name=a.name, runs=[Path(r).stem for r in a.runs], sets={})
    # Zone 189 blocks
    z = data / "zone189"
    meta = json.loads((z / "meta.json").read_text())
    img, lab = np.load(z / "image.npy", mmap_mode="r"), np.load(z / "label_test.npy", mmap_mode="r")
    ae = std(np.load(z / "ae.npy")) if norm else None
    S, n = CORE + 2 * MARGIN, (CORE + 2 * MARGIN) // 32
    H, W = img.shape[1:]
    cm = {v: np.zeros((K, K), np.int64) for v in variants}
    for x0, y0, x1, y1 in meta["test_blocks"].values():
        pred = {v: np.zeros((y1 - y0, x1 - x0), np.uint8) for v in variants}
        for r_ in range(y0 // CORE * CORE, y1, CORE):
            for c in range(x0 // CORE * CORE, x1, CORE):
                ys, xs = r_ - MARGIN, c - MARGIN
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
                for v in variants:
                    p = probs(x, aux, v).argmax(1)[0].cpu().numpy().astype(np.uint8)[MARGIN:MARGIN + CORE, MARGIN:MARGIN + CORE]
                    ra, rb, ca, cb = max(r_, y0), min(r_ + CORE, y1), max(c, x0), min(c + CORE, x1)
                    pred[v][ra - y0:rb - y0, ca - x0:cb - x0] = p[ra - r_:rb - r_, ca - c:cb - c]
        y = np.asarray(lab[y0:y1, x0:x1])
        ok = y != IGNORE
        for v in variants:
            cm[v] += np.bincount(y[ok].astype(np.int64) * K + pred[v][ok], minlength=K * K).reshape(K, K)
    res["sets"]["zone189"] = {v: c.tolist() for v, c in cm.items()}
    # Zone 190 agent tiles
    for sub, lab_name in (("agentz_v42", "zone190 4.2"), ("agentz_both", "zone190 both agree")):
        z = data / sub
        meta = json.loads((z / "meta.json").read_text())
        img, y8, ae_raw = (np.load(z / f, mmap_mode="r") for f in ("image.npy", "y8.npy", "ae.npy"))
        cm = {v: torch.zeros(K * K, dtype=torch.long, device=device) for v in variants}
        for i in [i for i, t in enumerate(meta["tiles"]) if t["split"] == "test"]:
            x = finish(torch.from_numpy(np.array(img[i]))[None].to(device), False)
            aux = torch.from_numpy(std(np.array(ae_raw[i])))[None].to(device) if norm else None
            y = torch.from_numpy(np.array(y8[i])).to(device).long()
            ok = y != IGNORE
            for v in variants:
                p = probs(x, aux, v).argmax(1)[0]
                cm[v] += torch.bincount(y[ok] * K + p[ok], minlength=K * K)
        res["sets"][lab_name] = {v: c.view(K, K).cpu().tolist() for v, c in cm.items()}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res))
    from .train8 import CLASSES, iou_from
    for ts, d in res["sets"].items():
        for v, c in d.items():
            i = iou_from(np.array(c)); c = np.array(c)
            print(f"{a.name:28s} {ts:20s} {v:5s} mIoU {np.nanmean(i):.4f} no-car {np.nanmean(i[:7]):.4f} acc {np.diag(c).sum() / c.sum():.4f} | " + " ".join(f"{x:.3f}" for x in i), flush=True)


if __name__ == "__main__":
    main()
