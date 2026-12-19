"""Round five: the satellite input of every year 2017-2025 fed to trained models, and how much it changes.

    python -m fusion.temporal --task eight     # 8-class checkpoints (rounds 1-4 and round five's)
    python -m fusion.temporal --task binary    # binary site-held-out checkpoints, mangrove IoU
    python -m fusion.temporal --task binary --set r6   # round six: FiLM + 30% dropout, one year or a 3-year stack
    python -m fusion.temporal --task change    # input change between years, per site and hand class (CPU)

Years are explicit calendar years. A year is scored for a site only if every test chunk of that
site has a raster for it; otherwise it is "no data" (never replaced by another year). Variants:
  y<YEAR>   every satellite input of the model read from that year (Sentinel-2: the flight-month
            window of that year; AlphaEarth: that annual layer; ae3: years Y-1, Y, Y+1)
  shuffle   the input of another tile, at the year the model was trained on (capacity control)
The drone-only model is scored once (`base`).

Input change, per tile and year Y, against the flight year (raw values at the model's 3.2 m cells):
  cos   cosine distance 1 - cos(a, b) (AlphaEarth: 64 values; Sentinel-2: the 10 reflectance bands,
        i.e. one minus the cosine of the spectral angle)
  z     root-mean-square over channels of (a - b) / sd, sd = the channel's sd over the flight-year
        rasters (AlphaEarth 64 channels, Sentinel-2 13: bands and indices); comparable across inputs
For each scored year the tiles of a site are split at the 75th percentile of `cos`: the run file
keeps the confusion of the quarter that changed most ("top") and of the rest, so the IoU change
can be scored on each. Only site-level aggregates are written.

Writes results/runs_temporal/<task>_<name>.json and, for --task change, results/temporal_change.csv.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .common import IGNORE, git_commit, load_config
from .data import COLLECTION_YEARS, AuxStore, Tiles, bilinear, cell_index, finish
from .model import build
from .train import AUX_CH, make_splits
from .train8 import CLASSES, K

ARMS8 = ["drone", "drone_ae", "drone_s2", "drone_aem", "drone_ae3"]
ARMS_BIN = ["drone", "drone_ae", "drone_s2"]
YTAGS = [f"y{y}" for y in COLLECTION_YEARS]


def raw_cells(store, ds, i, inp, tag, n=16):
    """[C, n, n] raw (unstandardised) values of input inp at tile i's 3.2 m cell centres."""
    c, t = ds.index[i]
    fy, fx = cell_index(ds.meta[c], store.grid[c], *ds.pos[c][t], n)
    return bilinear(store.rasters[(c, inp, tag)], fy, fx)


def change_maps(a, b, inp, sd):
    """Per-cell (cos, z) between rasters a and b [C, n, n]."""
    if inp == "s2":
        a10, b10 = a[:10], b[:10]
    else:
        a10, b10 = a, b
    cos = 1 - (a10 * b10).sum(0) / np.maximum(np.linalg.norm(a10, axis=0) * np.linalg.norm(b10, axis=0), 1e-9)
    z = np.sqrt((((a - b) / sd[:, None, None]) ** 2).mean(0))
    return cos, z


def tile_change(store, ds, inp, tags, sd):
    """{tag: float [N]} mean cosine distance per tile against the flight year (NaN where a raster is missing)."""
    out = {t: np.full(len(ds), np.nan) for t in tags}
    for i in range(len(ds)):
        c = ds.index[i][0]
        if not store.has(c, inp, "flight"):
            continue
        f = raw_cells(store, ds, i, inp, "flight")
        for t in tags:
            if store.has(c, inp, t):
                out[t][i] = change_maps(raw_cells(store, ds, i, inp, t), f, inp, sd)[0].mean()
    return out


def runs_for(task, res, rset="r5"):
    """Run files whose checkpoints are re-scored, as (run dict, checkpoint folder).
    rset "r5": round five's set; "r6": round six's deliverable candidate (FiLM, 30% input dropout; one year or a
    3-year stack) and its single-year comparison."""
    out = []
    if rset == "r6":
        if task == "eight":
            for f in sorted((res / "runs8_r6").glob("*.json")):
                r = json.loads(f.read_text())
                if r.get("aux_dropout"):
                    out.append((r, "ckpt8"))
        else:
            for f in sorted((res / "runs").glob("resnet18_*_loso_*.json")):
                r = json.loads(f.read_text())
                if (r["arm"] in ("drone_ae", "drone_ae3") and r["fusion"] == "film" and r.get("aux_dropout") == 0.3 and not r["shuffle_train"]
                        and r.get("fusion_lr_mult", 1) == 1 and r["config"]["epochs"] == 5 and r["arch"] == "resnet18"):
                    out.append((r, "ckpt"))
        return out
    if task == "eight":
        for sub in ("runs8", "runs8_temporal"):
            for f in sorted((res / sub).glob("*.json")):
                r = json.loads(f.read_text())
                if r["arm"] in ARMS8 and not r.get("shuffle_train") and r.get("fusion", "none") in ("bottleneck", "none"):
                    out.append((r, "ckpt8"))
    else:
        for f in sorted((res / "runs").glob("resnet18_*_loso_*.json")):
            r = json.loads(f.read_text())
            if (r["arm"] in ARMS_BIN and r["fusion"] in ("bottleneck", "none") and not r["shuffle_train"] and not r.get("aux_dropout")
                    and r.get("fusion_lr_mult", 1) == 1 and r["config"]["epochs"] == 5 and r["arch"] == "resnet18"):
                out.append((r, "ckpt"))
    return out


def tag_of(t):
    """Run-file string of a training tag back to the AuxStore tag."""
    if t in ("flight", "off") or t.startswith("y"):
        return t
    return int(t)


@torch.no_grad()
def score(model, ds, n_var, device, binary, batch=16, workers=4):
    """Per tile and variant: binary [N, V, 4] (tp, fp, fn, tn) or 8-class [N, V, K*K] confusion."""
    model.eval()
    width = 4 if binary else K * K
    out = np.zeros((len(ds), n_var, width), np.int64)
    for x, y, aux, _, idx in DataLoader(ds, batch_size=batch, num_workers=workers, shuffle=False):
        x, y, aux = finish(x.to(device), False), y.to(device).long(), aux.to(device)
        b = len(idx)
        ok = y != IGNORE
        tile = torch.arange(b, device=device)[:, None, None].expand_as(y)
        early = getattr(model, "fusion", "") == "early" and model.aux_ch
        with torch.autocast("cuda", enabled=device.type == "cuda"):
            feats = None if early else model.encode(x)
            for v in range(n_var):
                z = model(x, aux[:, v]) if early else model.decode(feats, aux[:, v])
                if binary:
                    p, g = z[:, 0] > 0, y == 1
                    c = torch.stack([(p & g & ok).sum((1, 2)), (p & ~g & ok).sum((1, 2)), (~p & g & ok).sum((1, 2)),
                                     (~p & ~g & ok).sum((1, 2))], 1)
                else:
                    p = z.argmax(1)
                    key = (tile * K * K + y.clamp(max=K - 1) * K + p)[ok]
                    c = torch.bincount(key, minlength=b * K * K).view(b, K * K)
                out[idx.numpy(), v] = c.cpu().numpy()
    return out


def evaluate_runs(task, cfg, only=None, force=False, rset="r5"):
    res, data = Path(cfg["results_dir"]), Path(cfg["data_dir"])
    binary = task == "binary"
    chunks = json.loads((data / ("chunks.json" if binary else "chunks8.json")).read_text())
    by_name = {c["name"]: c for c in chunks}
    device = torch.device("cuda")
    outdir = res / ("runs_temporal" if rset == "r5" else "runs_temporal_r6")
    outdir.mkdir(exist_ok=True)
    cache = {}
    for r, ck in runs_for(task, res, rset):
        name = r["name"]
        if only and only not in name:
            continue
        out = outdir / f"{task}_{name}.json"
        if out.exists() and not force:
            continue
        ckpt = data / ck / f"{name}.pt"
        if not ckpt.exists():
            print("no checkpoint:", name, flush=True)
            continue
        t0 = time.time()
        inputs = r["inputs"]
        train_tags = [tag_of(t) for t in r.get("train_tags", ["flight"])]
        eval_tag = tag_of(r.get("eval_tag", "flight"))
        train_names, test_names = r["train_chunks"], r["test_chunks"]
        if inputs:
            store = AuxStore(data, [by_name[n] for n in train_names], cfg["sites"], inputs, train_tags)
            if binary:
                norm = {i: store.stats([n for n in train_names if store.has(n, i, "flight")], i) for i in inputs}
            else:
                norm = {i: store.stats(train_names, i, train_tags) for i in inputs}
        else:
            norm = {}
        key = (task, tuple(test_names), tuple(inputs))
        if key not in cache:
            tags = ["flight"] if inputs == ["aem"] else list(dict.fromkeys(["flight", eval_tag] + YTAGS))
            ts = AuxStore(data, [by_name[n] for n in test_names], cfg["sites"], inputs, tags)
            cache.clear()
            cache[key] = ts
        ts = cache[key]
        sites = sorted({by_name[c]["site"] for c in test_names})
        # variants: every year all test chunks have, per site; a year missing anywhere in the test set is dropped
        var = [("base", {})] if not inputs else []
        available = {s: {} for s in sites}
        if inputs:
            years = YTAGS if inputs != ["aem"] else ["flight"]
            for t in years:
                for s in sites:
                    available[s][t] = all(ts.has(c, i, t) for i in inputs for c in test_names if by_name[c]["site"] == s)
                if all(available[s][t] for s in sites):
                    var.append((t, {i: (t, (0, 0), False) for i in inputs}))
            var.append(("shuffle", {i: (eval_tag, (0, 0), True) for i in inputs}))
            if rset == "r6":                # input missing: every channel set to its training mean (zero after standardising)
                var.append(("mean", {i: ("mean", (0, 0), False) for i in inputs}))
        ds = Tiles(data, test_names, inputs, ts, norm, False, variants=[v for _, v in var], sub="tiles" if binary else "tiles8",
                   max_per_chunk=cfg["eval_tiles_per_chunk"] if binary else None, train_tags=[eval_tag])
        model = build("resnet18", sum(AUX_CH[i] for i in inputs), r["fusion"] if inputs else "bottleneck", False,
                      **({} if binary else dict(n_out=K))).to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        per_tile = score(model, ds, len(var), device, binary, cfg["batch"], cfg["workers"])
        site_of = np.array([ds.site_of(i) for i in range(len(ds))])
        flight = {s: cfg["sites"][s]["year"] for s in sites}
        rec = dict(task=task, name=name, arm=r["arm"], inputs=inputs, split=r["split"], seed=r["seed"],
                   train_tags=[str(t) for t in train_tags], eval_tag=str(eval_tag), flight_year=flight, variants=[n for n, _ in var],
                   available=available, counts={}, groups={}, commit=git_commit(), date=time.strftime("%Y-%m-%d"))
        for s in sites:
            m = site_of == s
            rec["counts"][s] = per_tile[m].sum(0).tolist()
        # most-changed quarter of tiles, by the AlphaEarth or Sentinel-2 input's cosine distance from the flight year
        if inputs in (["ae"], ["s2"]):
            inp = inputs[0]
            sd = ts.stats([c for c in test_names if ts.has(c, inp, "flight")], inp)[1]
            ck2 = (key, "change")
            if ck2 not in cache:
                cache[ck2] = tile_change(ts, ds, inp, [n for n, _ in var if n.startswith("y")], sd)
            ch = cache[ck2]
            for v, (vn, _) in enumerate(var):
                if not vn.startswith("y"):
                    continue
                for s in sites:
                    m = site_of == s
                    c = ch[vn][m]
                    if np.isnan(c).all() or int(vn[1:]) == flight[s]:
                        continue
                    thr = float(np.nanpercentile(c, 75))
                    top = c >= thr
                    rec["groups"].setdefault(s, {})[vn] = dict(threshold=thr, n_top=int(top.sum()), n_rest=int((~top).sum()),
                                                               top=per_tile[m][top].sum(0).tolist(), rest=per_tile[m][~top].sum(0).tolist(),
                                                               mean_change_top=float(np.nanmean(c[top])), mean_change_rest=float(np.nanmean(c[~top])))
        out.write_text(json.dumps(rec))
        print(f"{task} {name}: {len(var)} variants, {len(ds)} tiles, {time.time() - t0:.0f} s", flush=True)
    return outdir


def change_table(cfg):
    """Input change against the flight year per site, input, year and hand class (results/temporal_change.csv)."""
    data, res = Path(cfg["data_dir"]), Path(cfg["results_dir"])
    rows = []
    for task, sub, names in (("eight", "tiles8", CLASSES), ("binary", "tiles", ["not mangrove", "mangrove"])):
        chunks = json.loads((data / ("chunks8.json" if task == "eight" else "chunks.json")).read_text())
        for inp in ("ae", "s2"):
            for site in cfg["sites"]:
                cs = [c for c in chunks if c["site"] == site]
                st = AuxStore(data, cs, cfg["sites"], [inp], ["flight"] + YTAGS)
                have = [c["name"] for c in cs if st.has(c["name"], inp, "flight")]
                if not have:
                    continue
                sd = st.stats(have, inp)[1]
                ds = Tiles(data, have, [inp], st, {inp: (np.zeros_like(sd), sd)}, False, sub=sub,
                           max_per_chunk=None if task == "eight" else cfg["eval_tiles_per_chunk"])
                acc = {}
                for i in range(len(ds)):
                    c, t = ds.index[i]
                    lab = np.asarray(ds._arrays(c)[1][t])
                    n = lab.shape[-1] // 32
                    blk = lab[:n * 32, :n * 32].reshape(n, 32, n, 32).transpose(0, 2, 1, 3).reshape(n, n, -1)
                    cls = np.full((n, n), -1)
                    for k in range(len(names)):
                        frac = (blk == k).mean(-1)
                        cls[(frac >= 0.5)] = k                 # a cell takes a class that covers at least half of it
                    f = raw_cells(st, ds, i, inp, "flight", n)
                    for tg in YTAGS:
                        if not st.has(c, inp, tg) or int(tg[1:]) == cfg["sites"][site]["year"]:
                            continue
                        cos, z = change_maps(raw_cells(st, ds, i, inp, tg, n), f, inp, sd)
                        for k in np.unique(cls[cls >= 0]):
                            m = cls == k
                            a = acc.setdefault((tg, int(k)), [0, 0.0, 0.0, []])
                            a[0] += int(m.sum()); a[1] += float(cos[m].sum()); a[2] += float(z[m].sum())
                            a[3].append(cos[m])
                        a = acc.setdefault((tg, -1), [0, 0.0, 0.0, []])
                        a[0] += cos.size; a[1] += float(cos.sum()); a[2] += float(z.sum()); a[3].append(cos.ravel())
                for (tg, k), (cnt, sc, sz, lst) in acc.items():
                    y = int(tg[1:])
                    rows.append(dict(labels=task, input=inp, site=site, year=y, offset=y - cfg["sites"][site]["year"],
                                     cls="all cells" if k < 0 else names[k], cells=cnt, cos_mean=sc / cnt, z_mean=sz / cnt,
                                     cos_p90=float(np.percentile(np.concatenate(lst), 90))))
                print(task, inp, site, len(ds), "tiles", flush=True)
    df = pd.DataFrame(rows).sort_values(["labels", "input", "site", "cls", "year"])
    df.round(5).to_csv(res / "temporal_change.csv", index=False)
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config")
    ap.add_argument("--task", required=True, choices=["eight", "binary", "change"])
    ap.add_argument("--only")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--set", dest="rset", default="r5", choices=["r5", "r6"], help="r6: round six's candidate runs, with an input-missing variant")
    a = ap.parse_args()
    cfg = load_config(a.config)
    torch.set_num_threads(1)
    if a.task == "change":
        change_table(cfg)
    else:
        evaluate_runs(a.task, cfg, a.only, a.force, a.rset)


if __name__ == "__main__":
    main()
