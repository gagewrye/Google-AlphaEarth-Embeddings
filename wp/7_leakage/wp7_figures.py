"""WP7 figures from the CSVs under results/ (called by wp7_tables.py; also runnable alone)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e4e4e4"
MODEL_NAMES = {"logreg": "logistic regression", "fcn_rf1": "per-pixel FCN", "mlp_bn": "MLP 128-64 + BN + dropout"}
VAR_NAMES = {"embedding": "embedding (1 - cosine)", "label": "label (11 classes)",
             "mangrove": "mangrove vs rest", "residual": "held-out logreg residual"}


def _style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)


def _block_label(deg):
    return "single chips\n(no blocks)" if deg == 0 else f"{deg:g}°\n~{deg * 111.32:.0f} km"


def block_figure(out):
    import matplotlib.pyplot as plt
    runs = pd.read_csv(out / "runs.csv")
    tab = pd.read_csv(out / "block_table.csv")
    models = [m for m in MODEL_NAMES if m in set(tab.model)]
    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 3.8), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], models):
        t = tab[tab.model == m].sort_values("block_deg").reset_index(drop=True)
        base = runs[(runs.model == m) & (runs.buffer_km == 0)]
        for i, deg in enumerate(t.block_deg):
            v = base[base.block_deg == deg].groupby("split_seed").mangrove_iou_region_mean.mean().values
            ax.scatter(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)), v, s=14, color=MUTED,
                       alpha=0.45, lw=0, zorder=2)
        ax.errorbar(t.index, t["mean"], yerr=2 * t.se, color=BLUE, lw=2, marker="o", ms=7,
                    capsize=3, zorder=3)
        for i, r in t.iterrows():
            ax.annotate(f"{r['mean']:.3f}", (i, r["mean"]), textcoords="offset points", xytext=(10, 8),
                        fontsize=9, color=INK)
        ax.set_xticks(t.index, [_block_label(d) for d in t.block_deg])
        ax.set_xlim(-0.5, len(t) - 0.5)
        ax.set_title(MODEL_NAMES[m], fontsize=10, color=INK, loc="left")
        _style(ax)
    axes[0][0].set_ylabel("pooled mangrove IoU (mean over regions)", color=MUTED, fontsize=9)
    fig.suptitle("Pooled IoU against spatial block size: mean ± 2 SE over block assignments (blue); "
                 "each grey dot is one block assignment", fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "block_size.png", dpi=160)
    plt.close(fig)


def buffer_figure(out):
    import matplotlib.pyplot as plt
    tab = pd.read_csv(out / "buffer_table.csv")
    if not len(tab):
        return
    panels = [(m, d) for m in MODEL_NAMES for d in sorted(tab.block_deg.unique())
              if len(tab[(tab.model == m) & (tab.block_deg == d)])]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.0 * len(panels), 3.8), sharey=True, squeeze=False)
    for ax, (m, d) in zip(axes[0], panels):
        t = tab[(tab.model == m) & (tab.block_deg == d)].sort_values("buffer_km")
        x = np.r_[0, t.buffer_km.values]
        ax.plot(x, np.r_[t.unbuffered.iloc[0], t.control.values], color=ORANGE, lw=2, marker="s", ms=6,
                label="same number of training chips dropped at random")
        ax.plot(x, np.r_[t.unbuffered.iloc[0], t.buffered.values], color=BLUE, lw=2, marker="o", ms=7,
                label="training chips within the buffer of a test chip dropped")
        ax.set_title(f"{MODEL_NAMES[m]}, {d:g}° test blocks", fontsize=10, color=INK, loc="left")
        ax.set_xlabel("buffer around test chips (km, centre to centre)", color=MUTED, fontsize=9)
        ax.set_xticks(x, [f"{v:g}" for v in x])
        _style(ax)
    axes[0][0].set_ylabel("pooled mangrove IoU (mean over regions)", color=MUTED, fontsize=9)
    axes[0][0].legend(frameon=False, fontsize=8, loc="lower left", labelcolor=MUTED)
    fig.suptitle("Same test chips, training chips near them removed", fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "buffer.png", dpi=160)
    plt.close(fig)


def variogram_figure(out):
    import matplotlib.pyplot as plt
    if not (out / "variogram.csv").exists():
        return
    v = pd.read_csv(out / "variogram.csv")
    v = v[v.supported & v.gamma_over_sill.notna()]
    names = [k for k in VAR_NAMES if k in set(v.variable)]
    fig, axes = plt.subplots(1, len(names), figsize=(3.9 * len(names), 3.8), sharey=True, squeeze=False)
    for ax, name in zip(axes[0], names):
        g = v[v.variable == name]
        for _, r in g.groupby("region"):
            ax.plot(r.lag_m / 1000, r.gamma_over_sill, color=MUTED, lw=0.9, alpha=0.5)
        med = g.groupby("lag_lo_m").agg(lag=("lag_m", "median"), y=("gamma_over_sill", "median"),
                                        n=("region", "nunique"))
        med = med[med.n >= 6]
        ax.plot(med.lag / 1000, med.y, color=BLUE, lw=2)
        ax.axhline(0.95, color=INK, lw=0.8, ls=(0, (4, 3)))
        for km in (5, 10, 20):
            ax.axvline(km, color=GRID, lw=1)
        ax.set_xscale("log")
        ax.set_xlabel("separation (km)", color=MUTED, fontsize=9)
        ax.set_title(VAR_NAMES[name], fontsize=10, color=INK, loc="left")
        _style(ax)
    axes[0][0].set_ylabel("semivariance / sill", color=MUTED, fontsize=9)
    axes[0][0].annotate("95% of sill", (0.012, 0.96), fontsize=8, color=MUTED, va="bottom")
    fig.suptitle("Semivariograms per region (grey) and their median (blue); vertical lines at 5, 10, 20 km",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "variogram.png", dpi=160)
    plt.close(fig)


def make(out):
    import matplotlib
    matplotlib.use("Agg")
    out = Path(out)
    block_figure(out)
    buffer_figure(out)
    variogram_figure(out)


if __name__ == "__main__":
    make(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results")
