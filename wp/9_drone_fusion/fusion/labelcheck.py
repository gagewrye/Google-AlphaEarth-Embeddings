"""Open label question: `_info.txt` lists Jamaica Chunk 12 0-2 to 0-7 under "0 No data instead of 255".

Two checks, no training.

1. What the files hold. For those six chunks and for comparison chunks: how the label values
   (0, 1, 255) fall on image no-data (alpha = 0) and on image data, and what colour the image
   no-data pixels have. If label 0 meant "no data" there, it would sit on image no-data, or 255
   would be missing from those files.  -> results/label_question_files.csv

2. Whether the results depend on them. The Jamaica rows (site held out and chunks held out, every
   arm) recomputed from the per-chunk pixel counts stored in results/runs/*.json with the six
   chunks left out of scoring, and their share of the training tiles when another site is held
   out.  -> results/label_question_scores.csv

    python -m fusion.labelcheck
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import counts_to_metrics, load_config
from .report import features_name, paired

SIX = [f"Chunk 12 0-{k}" for k in range(2, 8)]
COMPARE = ["Chunk 1 0-1", "Chunk 3 0-1", "Chunk 4 0-1", "Chunk 14", "Chunk 18"]


def file_check(c):
    import rasterio
    from rasterio.windows import Window
    cnt = np.zeros((2, 3), np.int64)            # rows: image no-data / image data; cols: label 0, 1, 255
    other, rgb_nodata, n_nod = 0, np.zeros(3), 0
    with rasterio.open(c["image"]) as im, rasterio.open(c["mask"]) as lb:
        h, w = im.shape
        for y in range(0, h, 2048):
            win = Window(0, y, w, min(2048, h - y))
            band, lab = im.read(window=win), lb.read(1, window=win)
            nod = band[3] == 0
            for j, v in enumerate((0, 1, 255)):
                cnt[0, j] += int((nod & (lab == v)).sum())
                cnt[1, j] += int((~nod & (lab == v)).sum())
            other += int((~np.isin(lab, (0, 1, 255))).sum())
            rgb_nodata += band[:3][:, nod].sum(1)
            n_nod += int(nod.sum())
        nodata_tag = lb.nodata
    tot = cnt.sum()
    return dict(chunk=c["name"], group="listed in _info.txt" if c["name"] in SIX else "comparison",
                label_nodata_tag=nodata_tag, image_nodata_share=cnt[0].sum() / tot,
                label0_share=cnt[:, 0].sum() / tot, label1_share=cnt[:, 1].sum() / tot, label255_share=cnt[:, 2].sum() / tot,
                other_values=other,
                share_of_label0_on_image_nodata=cnt[0, 0] / max(cnt[:, 0].sum(), 1),
                share_of_image_nodata_labelled_0=cnt[0, 0] / max(cnt[0].sum(), 1),
                share_of_image_nodata_labelled_255=cnt[0, 2] / max(cnt[0].sum(), 1),
                share_of_image_data_labelled_255=cnt[1, 2] / max(cnt[1].sum(), 1),
                image_nodata_mean_rgb=float((rgb_nodata / max(n_nod, 1)).mean()))


def main():
    cfg = load_config()
    data, res = Path(cfg["data_dir"]), Path(cfg["results_dir"])
    chunks = {c["name"]: c for c in json.loads((data / "chunks.json").read_text())}
    files = pd.DataFrame([file_check(chunks[n]) for n in SIX + COMPARE])
    files.round(4).to_csv(res / "label_question_files.csv", index=False)
    with pd.option_context("display.width", 250):
        print(files.round(3).T.to_string())

    rows, share = [], []
    for f in sorted((res / "runs").glob("*.json")):
        r = json.loads(f.read_text())
        if r["arch"] != "resnet18" or r.get("aux_dropout") or r.get("fusion_lr_mult", 1) != 1:
            continue
        if r["split"] in ("loso_jamaica", "within"):
            jam = {n: np.array(c) for n, c in r["chunks"].items() if chunks[n]["site"] == "jamaica"}
            for scoring, keep in (("all Jamaica test chunks", list(jam)), ("without the six", [n for n in jam if n not in SIX])):
                tot = sum(jam[n] for n in keep)
                rows.append(dict(arch="resnet18", split=r["split"], site=scoring, features=features_name(r), seed=r["seed"],
                                 mangrove_iou=counts_to_metrics(*tot)["mangrove_iou"], test_chunks=len(keep), labelled_px=int(tot.sum())))
        elif r["seed"] == 0 and r["arm"] == "drone":
            n = {c: json.loads((data / "tiles" / c / "meta.json").read_text())["n_tiles"] for c in r["train_chunks"]}
            jam = sum(v for c, v in n.items() if chunks[c]["site"] == "jamaica")
            six = sum(n.get(c, 0) for c in SIX)
            other = len({chunks[c]["site"] for c in n}) - 1
            share.append(dict(split=r["split"], train_tiles=sum(n.values()), jamaica_tiles=jam, six_chunks_tiles=six,
                              share_of_jamaica_tiles=six / jam, share_of_training_crops=six / jam / (other + 1)))
    df = pd.DataFrame(rows)
    out = paired(df, "mangrove_iou", ["arch", "split", "site"])
    out = out.merge(df.groupby(["split", "site"])[["test_chunks", "labelled_px"]].first().reset_index(), on=["split", "site"])
    a = out[out.site == "all Jamaica test chunks"].set_index(["split", "features"])
    b = out[out.site == "without the six"].set_index(["split", "features"])
    cmp = pd.DataFrame(dict(iou_all=a["mean"], iou_without=b["mean"], gain_all=a.diff_mean, gain_without=b.diff_mean,
                            gain_change=b.diff_mean - a.diff_mean, seed_sd_of_gain=a.diff_sd, clear_all=a.clear, clear_without=b.clear,
                            sign_flip=np.sign(a.diff_mean) != np.sign(b.diff_mean),
                            moves_more_than_seed_sd=(b.diff_mean - a.diff_mean).abs() > a.diff_sd)).reset_index()
    cmp.round(4).to_csv(res / "label_question_scores.csv", index=False)
    pd.DataFrame(share).round(4).to_csv(res / "label_question_training_share.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 100):
        print(out.groupby(["split", "site"])[["test_chunks", "labelled_px"]].first())
        print(cmp.round(3).to_string(index=False))
        print(pd.DataFrame(share).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
