"""Step 6: print the README tables (markdown) from the CSVs in results/. Reads no drone data.

    python -m drone_val.report > results/tables.md
"""
import numpy as np
import pandas as pd

from .common import HERE, load_config

PRIMARY = {"mangrove": "stable", "water": "no_intertidal"}


def md(df, digits=3):
    def cell(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else (str(int(v)) if float(v).is_integer() and abs(v) >= 1 else f"{v:.{digits}f}")
        return str(v)
    df = df.copy()
    df.columns = [" ".join(str(x) for x in c if str(x)) if isinstance(c, tuple) else str(c) for c in df.columns]
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return chr(10).join(lines)


def pm(m, s):
    return m.map("{:.3f}".format) + np.where(s.isna(), "", " ± " + s.map("{:.3f}".format))


def main():
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config()
    res = HERE / cfg["results_dir"]
    t = pd.read_csv(res / "iou_by_threshold.csv")
    years = {s: v["year"] for s, v in cfg["sites"].items()}
    flight = t[(t.emb_year == t.site.map(years)) | (t.source == "labels")]
    prim = flight[flight["mask"] == flight.target.map(PRIMARY).fillna("all")]

    print("## IoU by fraction threshold (argmax map, primary masks, flight-year embedding; mean ± sd over seeds 0-2)\n")
    a = prim[prim.decision == "argmax"].copy()
    a["iou"] = pm(a.iou_mean, a.iou_sd)
    w = a.pivot_table(index=["site", "target", "split", "model"], columns="threshold", values="iou",
                      aggfunc="first").reset_index()
    npos = a.pivot_table(index=["site", "target", "split", "model"], columns="threshold",
                         values="n_pos", aggfunc="first").reset_index()
    w["n_pos (0.3 / 0.5 / 0.7)"] = [f"{int(r[0.3])} / {int(r[0.5])} / {int(r[0.7])}" for _, r in npos.iterrows()]
    w["n"] = a.groupby(["site", "target", "split", "model"]).n.first().values
    print(md(w), "\n")

    print("## Mangrove: masks, decisions and embedding year (logreg; IoU at 0.3 / 0.5 / 0.7)\n")
    m = t[(t.target == "mangrove") & (t.model.isin(["logreg"]) | (t.source == "labels"))].copy()
    w = m.pivot_table(index=["site", "split", "model", "emb_year", "mask", "decision"], columns="threshold",
                      values="iou_mean").reset_index()
    print(md(w), "\n")

    print("## Precision and recall at 0.5 (primary masks, flight year)\n")
    b = prim[(prim.decision == "argmax") & (prim.threshold == 0.5)]
    print(md(b[["site", "target", "split", "model", "iou_mean", "precision_mean", "recall_mean",
                "balanced_accuracy_mean", "n", "n_pos"]]), "\n")

    print("## Fraction-cover MAE (primary masks, flight year)\n")
    f = pd.read_csv(res / "fraction_mae.csv")
    f = f[((f.emb_year == f.site.map(years)) | (f.source == "labels"))
          & (f["mask"] == f.target.map(PRIMARY).fillna("all"))]
    cols = [c for c in ["site", "target", "split", "model", "mean_drone_frac_mean", "mae_prob_mean",
                        "mae_prob_sd", "mae_hard_mean", "bias_prob_mean", "bias_hard_mean", "n"] if c in f]
    print(md(f[cols]), "\n")

    print("## Narrow vs wide roads: share of pixels mapped built-up (mean over seeds)\n")
    n = pd.read_csv(res / "narrow_roads.csv")
    g = n.groupby(["site", "split", "model", "group", "min_road_frac"], dropna=False).agg(
        n=("n", "first"), mean_road_frac=("mean_road_frac", "first"),
        built_up_rate=("built_up_rate", "mean")).reset_index()
    print(md(g[g.model.isin(["logreg", "mlp", "labels_2020"])]), "\n")

    print("## Mangrove: model error vs label error (pixels where the 2020 label is defined; mean over seeds)\n")
    at = pd.read_csv(res / "attribution.csv")
    num = [c for c in at.columns if c not in ("site", "source", "split", "model", "seed", "emb_year",
                                              "features", "threshold")]
    g = at.groupby(["site", "split", "model", "threshold"])[num].mean().reset_index()
    g["label_wrong_model_right_share"] = g.model_right_label_wrong / g.label_wrong
    print(md(g[["site", "split", "model", "threshold", "n", "model_iou_vs_drone", "label_iou_vs_drone",
                "model_iou_vs_label", "label_false_mangrove", "label_missed_mangrove",
                "model_false_mangrove", "model_missed_mangrove", "label_wrong_model_right_share"]]), "\n")

    print("## Registration check: mangrove IoU vs whole-pixel shift of the map (logreg seed 0)\n")
    s = pd.read_csv(res / "shift_check.csv")
    for (site, split), g in s.groupby(["site", "split"]):
        best = g.loc[g.mangrove_iou.idxmax()]
        zero = g[(g.dx_px == 0) & (g.dy_px == 0)].mangrove_iou.iloc[0]
        print(f"- {site}, {split}: IoU at no shift {zero:.3f}; best {best.mangrove_iou:.3f} at "
              f"dx={int(best.dx_px)}, dy={int(best.dy_px)} px")
    print()

    print("## Mangrove IoU per chunk at 0.5 (logreg, mean over seeds; labels_2020)\n")
    c = pd.read_csv(res / "per_chunk.csv")
    c = c[c.model.isin(["logreg", "labels_2020"])]
    g = c.groupby(["site", "chunk", "split", "model"]).agg(iou=("iou", "mean"), n=("n", "first"),
                                                          n_pos=("n_pos", "first")).reset_index()
    print(md(g.pivot_table(index=["site", "chunk"], columns=["split", "model"], values="iou").reset_index()), "\n")

    print("## Scored pixels per mask\n")
    print(md(pd.read_csv(res / "scored_pixels.csv")), "\n")

    print("## 2020-label scores of the fitted models (mangrove IoU on the held-out region's chips)\n")
    tm = pd.read_csv(res / "train_metrics.csv")
    g = tm.groupby(["split", "model", "test_on"]).mangrove_iou.agg(["mean", "std"]).reset_index()
    print(md(g), "\n")


if __name__ == "__main__":
    main()
