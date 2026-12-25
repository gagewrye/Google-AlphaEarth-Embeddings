"""Re-evaluate existing within8 / within8_r8 checkpoints (no training).

For every model x split x seed: per chunk group (the 4 test chunks, and the building-bearing training
chunks Chunk 13 0-0 / Chunk 8 2-2) and per embedding variant (base = present, zero = training mean / missing),
an 8x8 confusion matrix, plus on true-building pixels the mean softmax prob of building, the mean logit
margin (building logit - best other logit) and the share of building pixels where building is in the top 2.
Also the head bias of each class. Writes diag_building/eval_ckpt.json and eval_ckpt_summary.csv.
"""
import json, sys
from pathlib import Path
import numpy as np, torch, pandas as pd
sys.path.insert(0, ".")
from fusion.common import IGNORE, load_config
from fusion.data import AuxStore, Tiles, finish
from fusion.model import build
from fusion.train import AUX_CH
from torch.utils.data import DataLoader



def main():
    K, B = 8, 5
    cfg = load_config()
    data = Path(cfg["data_dir"])
    chunks = {c["name"]: c for c in json.loads((data / "chunks8.json").read_text())}
    dev = torch.device("cuda")
    MODELS = ["drone", "drone_ae_bottleneck", "drone_ae_bottleneck_drop0.3"]
    EXTRA = ["Chunk 13 0-0", "Chunk 8 2-2"]          # the only training chunks with buildings
    out, rows = {}, []
    for split in ["within8", "within8_r8"]:
        test = list(cfg["splits8"][split]["test"])
        sub = "runs8_r8" if split == "within8_r8" else "runs8"
        train_names = json.loads(Path(f"results/{sub}/resnet18_8class_drone_{split}_s0.json").read_text())["train_chunks"]
        store = AuxStore(data, [chunks[n] for n in train_names], cfg["sites"], ["ae"], ["flight"])
        norm = {"ae": store.stats(train_names, "ae", ["flight"])}
        evstore = AuxStore(data, [chunks[n] for n in set(test + EXTRA)], cfg["sites"], ["ae"], ["flight"])
        groups = {"test_jamaica": [c for c in test if chunks[c]["site"] == "jamaica"],
                  "test_psc": [c for c in test if chunks[c]["site"] == "puerto_san_carlos"]}
        groups.update({f"train:{c}" if c in train_names else f"unseen:{c}": [c] for c in EXTRA})
        for model_key in MODELS:
            inputs = [] if model_key == "drone" else ["ae"]
            for seed in range(3):
                name = f"resnet18_8class_{model_key}_{split}_s{seed}"
                m = build("resnet18", sum(AUX_CH[i] for i in inputs), "bottleneck", False, n_out=K).to(dev)
                m.load_state_dict(torch.load(data / "ckpt8" / f"{name}.pt", map_location=dev)); m.eval()
                bias = m.head.bias.detach().cpu().numpy().round(3).tolist()
                variants = [{}] if not inputs else [{}, {"ae": ("mean", (0, 0), False)}]
                vnames = ["base"] if not inputs else ["base", "zero"]
                for g, cl in groups.items():
                    ds = Tiles(data, cl, inputs, evstore, norm if inputs else {}, False, variants=variants, sub="tiles8")
                    cm = np.zeros((len(variants), K, K), np.int64)
                    stat = np.zeros((len(variants), 4))     # n, sum prob, sum margin, n top2
                    with torch.no_grad(), torch.autocast("cuda"):
                        for x, y, aux, _, _ in DataLoader(ds, batch_size=16, num_workers=4):
                            x, y, aux = finish(x.to(dev), False), y.to(dev).long(), aux.to(dev)
                            f = m.encode(x)
                            for v in range(len(variants)):
                                lg = m.decode(f, aux[:, v] if inputs else None).float()
                                p = lg.argmax(1); ok = y != IGNORE
                                cm[v] += torch.bincount(y[ok] * K + p[ok], minlength=K * K).view(K, K).cpu().numpy()
                                b = y == B
                                if b.any():
                                    l = lg.permute(0, 2, 3, 1)[b]
                                    oth = l.clone(); oth[:, B] = -1e9
                                    stat[v] += [b.sum().item(), l.softmax(1)[:, B].sum().item(),
                                                (l[:, B] - oth.max(1).values).sum().item(),
                                                (l.topk(2, 1).indices == B).any(1).sum().item()]
                    for v, vn in enumerate(vnames):
                        c = cm[v].astype(float); tp = c[B, B]
                        rows.append(dict(model=model_key, split=split, seed=seed, group=g, variant=vn,
                                         bld_true=int(c[B].sum()), bld_pred=int(c[:, B].sum()),
                                         iou=round(tp / max(c[B].sum() + c[:, B].sum() - tp, 1), 3),
                                         recall=round(tp / max(c[B].sum(), 1), 3), precision=round(tp / max(c[:, B].sum(), 1), 3),
                                         p_bld=round(stat[v, 1] / max(stat[v, 0], 1), 3), margin=round(stat[v, 2] / max(stat[v, 0], 1), 2),
                                         top2=round(stat[v, 3] / max(stat[v, 0], 1), 3), head_bias_bld=bias[B]))
                        out[f"{name}|{g}|{vn}"] = cm[v].tolist()
                    print(rows[-1], flush=True)
                out[f"{name}|head_bias"] = bias
                del m; torch.cuda.empty_cache()
    Path("diag_building/eval_ckpt.json").write_text(json.dumps(out))
    df = pd.DataFrame(rows); df.to_csv("diag_building/eval_ckpt_summary.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    print(df.to_string())


if __name__ == '__main__':
    main()
