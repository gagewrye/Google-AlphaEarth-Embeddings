"""With / without AlphaEarth examples on the partner zones, for the partner.

Two maps of each zone are compared: the delivered model (pairs_seg14\\_model, six networks that read the embedding) and its
image-only twin (pairs_seg14_noae\\_model, the same six networks trained on the same labels with no embedding input).
References, all held out from training: the two test blocks of the Zone 189 hand relabel (cut into 1024 px windows) and the
64 Zone 190 test tiles with guideline 4.2 agent labels (512 px).

    python -I ae_examples.py table                    per-tile scores -> <out>\\tiles.csv, prints the ranked candidates
    python -I ae_examples.py render <zone> <x> <y> <size> <name> [...]   four-panel pictures of chosen windows
    python -I ae_examples.py zones                    whole-zone pictures and mangrove area with / without -> zone_*.png, zones.csv

Nothing is overwritten: an existing output file stops the run.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import Window

sys.path.insert(0, str(Path(__file__).parent))
from ae_common import CLASSES, LUT, PKG, ROOT  # noqa: E402

OUT = ROOT / "examples"                 # pictures of private imagery: never committed
WITH, WITHOUT = ROOT / "pairs_seg14" / "_model", ROOT / "pairs_seg14_noae" / "_model"
K = 8


def read(path, x, y, s, bands=1):
    with rasterio.open(path) as r:
        return r.read(bands, window=Window(x, y, s, s))


def windows():
    """(zone, x, y, size, reference [size, size] with 255 = no label, source)"""
    d = PKG / "data"
    meta = json.loads((d / "zone189" / "meta.json").read_text())
    lab = np.load(d / "zone189" / "label_test.npy", mmap_mode="r")
    for x0, y0, x1, y1 in meta["test_blocks"].values():
        for y in range(y0, y1 - 1023, 1024):
            for x in range(x0, x1 - 1023, 1024):
                yield 189, x, y, 1024, np.asarray(lab[y:y + 1024, x:x + 1024]), "hand relabel, test block"
    meta = json.loads((d / "agentz_v42" / "meta.json").read_text())
    y8 = np.load(d / "agentz_v42" / "y8.npy", mmap_mode="r")
    for i, t in enumerate(meta["tiles"]):
        if t["split"] == "test":
            yield 190, t["x"], t["y"], meta["size"], np.asarray(y8[i]), "agent labels 4.2, test tile"


def iou(ref, pred, c, ok):
    a, b = (ref == c) & ok, (pred == c) & ok
    u = (a | b).sum()
    return (a & b).sum() / u if u else float("nan")


def table():
    OUT.mkdir(parents=True, exist_ok=True)
    dst = OUT / "tiles.csv"
    assert not dst.exists(), "refusing to overwrite"
    rows = []
    for z, x, y, s, ref, src in windows():
        ok = ref != 255
        if ok.mean() < 0.3:
            continue
        pw, pn = read(WITH / f"Zone_{z}.tif", x, y, s), read(WITHOUT / f"Zone_{z}.tif", x, y, s)
        row = dict(zone=z, x=x, y=y, size=s, reference=src, labelled_share=round(float(ok.mean()), 3),
                   acc_without=round(float((pn == ref)[ok].mean()), 4), acc_with=round(float((pw == ref)[ok].mean()), 4))
        for c in range(K):
            row[f"share_{c}"] = round(float((ref == c)[ok].mean()), 4)
            row[f"iou_without_{c}"] = round(float(iou(ref, pn, c, ok)), 4)
            row[f"iou_with_{c}"] = round(float(iou(ref, pw, c, ok)), 4)
        rows.append(row)
    with open(dst, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "windows ->", dst)
    acc = np.array([[r["acc_without"], r["acc_with"]] for r in rows])
    print(f"accuracy better with the embedding in {(acc[:, 1] > acc[:, 0] + 0.01).sum()} windows, worse in {(acc[:, 0] > acc[:, 1] + 0.01).sum()}, "
          f"within 0.01 in {(np.abs(acc[:, 1] - acc[:, 0]) <= 0.01).sum()}")
    for c in range(K):
        cand = [r for r in rows if r[f"share_{c}"] >= 0.08]
        cand.sort(key=lambda r: r[f"iou_with_{c}"] - r[f"iou_without_{c}"])
        print(f"\n{CLASSES[c]}: {len(cand)} windows with >= 8% of the class")
        for r in cand[-5:][::-1] + cand[:2]:
            print(f"  Zone {r['zone']} {r['x']:6d} {r['y']:6d} {r['size']:5d}  share {r[f'share_{c}']:.2f}  IoU {r[f'iou_without_{c}']:.2f} -> {r[f'iou_with_{c}']:.2f}"
                  f"   accuracy {r['acc_without']:.2f} -> {r['acc_with']:.2f}")


def legend(fig, y=0.02):
    import matplotlib.patches as mp
    h = [mp.Patch(facecolor=LUT[c] / 255, label=CLASSES[c]) for c in range(K)] + [mp.Patch(facecolor="white", edgecolor="0.6", label="no label")]
    fig.legend(handles=h, loc="lower center", ncol=9, frameon=False, fontsize=9, bbox_to_anchor=(0.5, y), handlelength=1.2, columnspacing=1.2)


def render(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    refs = {(z, x, y, s): (ref, src) for z, x, y, s, ref, src in windows()}
    OUT.mkdir(parents=True, exist_ok=True)
    for i in range(0, len(args), 5):
        z, x, y, s = map(int, args[i:i + 4])
        dst = OUT / f"{args[i + 4]}.png"
        assert not dst.exists(), f"refusing to overwrite {dst}"
        ref, src = refs[(z, x, y, s)]
        ok = ref != 255
        img = np.moveaxis(read(ROOT / "mosaics" / f"Zone_{z}.tif", x, y, s, [1, 2, 3]), 0, -1)
        pn, pw = read(WITHOUT / f"Zone_{z}.tif", x, y, s), read(WITH / f"Zone_{z}.tif", x, y, s)
        lut = LUT.copy()
        lut[255] = 255
        fig, ax = plt.subplots(1, 4, figsize=(16, 4.75), dpi=110)
        for a_, im, t in zip(ax, (img, lut[pn], lut[pw], lut[ref]),
                             (f"Drone image, Zone {z} ({s * 0.3:.0f} m across)", "Image only", "Image + AlphaEarth", f"Reference ({src.split(',')[0]})")):
            a_.imshow(im, interpolation="nearest")
            a_.set_title(t, fontsize=11)
            a_.set_xticks([]), a_.set_yticks([])
        note = []
        for c in range(K):
            if (ref == c)[ok].mean() >= 0.05:
                note.append(f"{CLASSES[c]} IoU {iou(ref, pn, c, ok):.2f} \u2192 {iou(ref, pw, c, ok):.2f}")
        fig.text(0.5, 0.115, f"Pixel accuracy {(pn == ref)[ok].mean():.2f} \u2192 {(pw == ref)[ok].mean():.2f}.   " + ";   ".join(note), ha="center", fontsize=10)
        legend(fig)
        fig.subplots_adjust(left=0.005, right=0.995, top=0.93, bottom=0.17, wspace=0.02)
        fig.savefig(dst)
        plt.close(fig)
        print(dst)


def zones():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    OUT.mkdir(parents=True, exist_ok=True)
    dst = OUT / "zones.csv"
    assert not dst.exists(), "refusing to overwrite"
    rows = []
    for z in (189, 190, 191, 192, 193):
        f = 32
        with rasterio.open(ROOT / "mosaics" / f"Zone_{z}.tif") as r:
            shp = (r.height // f, r.width // f)
            img = np.moveaxis(r.read([1, 2, 3], out_shape=(3, *shp), resampling=Resampling.average), 0, -1)
        maps, cnt = [], []
        for d in (WITHOUT, WITH):
            with rasterio.open(d / f"Zone_{z}.tif") as r:
                maps.append(r.read(1, out_shape=shp, resampling=Resampling.mode))
                n = np.zeros(256, np.int64)
                for _, w in r.block_windows(1):
                    n += np.bincount(r.read(1, window=w).ravel(), minlength=256)
                cnt.append(n)
        full = [rasterio.open(d / f"Zone_{z}.tif") for d in (WITHOUT, WITH)]
        flip = np.zeros((K, K), np.int64)          # rows = image only, columns = with the embedding
        for _, w in full[0].block_windows(1):
            a_, b_ = full[0].read(1, window=w), full[1].read(1, window=w)
            ok = (a_ < K) & (b_ < K)
            flip += np.bincount(a_[ok].astype(np.int64) * K + b_[ok], minlength=K * K).reshape(K, K)
        [r.close() for r in full]
        ha = 0.09 / 1e4
        row = dict(zone=z, changed_share=round(1 - np.trace(flip) / flip.sum(), 4))
        for c in range(K):
            row[f"ha_without_{c}"] = round(cnt[0][c] * ha, 1)
            row[f"ha_with_{c}"] = round(cnt[1][c] * ha, 1)
        off = flip - np.diag(np.diag(flip))
        top = np.dstack(np.unravel_index(np.argsort(off, axis=None)[::-1][:3], off.shape))[0]
        row["largest_changes"] = "; ".join(f"{CLASSES[i]} -> {CLASSES[j]} {off[i, j] * ha:.1f} ha" for i, j in top)
        rows.append(row)
        print(z, row["changed_share"], row["largest_changes"], f"| mangrove {row['ha_without_0']} -> {row['ha_with_0']} ha", flush=True)
        lut = LUT.copy()
        lut[255] = 255
        fig, ax = plt.subplots(1, 3, figsize=(16, 5.2), dpi=110)
        for a_, im, t in zip(ax, (img, lut[maps[0]], lut[maps[1]]),
                             (f"Drone mosaic, Zone {z} ({shp[1] * f * 0.3 / 1000:.1f} km across)",
                              f"Image only: mangrove {row['ha_without_0']:.0f} ha", f"Image + AlphaEarth: mangrove {row['ha_with_0']:.0f} ha")):
            a_.imshow(im, interpolation="nearest")
            a_.set_title(t, fontsize=11)
            a_.set_xticks([]), a_.set_yticks([])
        legend(fig, 0.01)
        fig.subplots_adjust(left=0.005, right=0.995, top=0.93, bottom=0.1, wspace=0.02)
        p = OUT / f"zone_{z}.png"
        assert not p.exists(), f"refusing to overwrite {p}"
        fig.savefig(p)
        plt.close(fig)
    with open(dst, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("->", dst)


if __name__ == "__main__":
    {"table": table, "zones": zones}.get(sys.argv[1], lambda: render(sys.argv[2:]))()
