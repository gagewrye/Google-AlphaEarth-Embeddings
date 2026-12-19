"""The storm table and the storm figure (no Earth Engine). `storm_table` and `fig_storms` are
copied unchanged from wp/8_risk_factors/risk/figures.py at edfce2a."""
import re

import numpy as np
import pandas as pd

BLUE, ORANGE, GREY, INK, INK2, GRID = "#257de0", "#f47230", "#9a9a9a", "#191919", "#666666", "#e7e7e7"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c2c2c2")
    ax.tick_params(colors=INK2, length=0, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def storm_table(ind, events):
    """One row per area and event: Sentinel-2 dropped share, placebo, embedding-map loss."""
    rows = []
    for e in events.itertuples():
        t = ind[(ind.area == e.area) & ind.indicator.str.startswith(e.name + ":")].set_index("indicator")

        def get(key, col="value"):
            m = [i for i in t.index if key in i]
            return float(t.loc[m[0], col]) if m else np.nan
        ae = [i for i in t.index if "mapped mangrove before, not after" in i]
        rows.append(dict(
            area=e.area, event=e.name, date=e.date, note=e.note,
            s2_dndvi=get("NDVI change 1-4 months after"),
            s2_drop_pct=get("pixels with NDVI drop > 0.1 1-4 months after"),
            s2_drop_lo=get("pixels with NDVI drop > 0.1 1-4 months after", "lo"),
            s2_drop_hi=get("pixels with NDVI drop > 0.1 1-4 months after", "hi"),
            placebo_drop_pct=get("placebo years, pixels with NDVI drop"),
            placebo_drop_max=get("placebo years, pixels with NDVI drop", "hi"),
            placebo_years=get("placebo years, pixels with NDVI drop", "n"),
            s2_drop_later_pct=get("pixels with NDVI drop > 0.1 10-13 months after"),
            not_recovered_pct=get("not back to their pre-storm NDVI"),
            ae_lost_pct=get("mapped mangrove before, not after"),
            ae_lost_lo=get("mapped mangrove before, not after", "lo"),
            ae_lost_hi=get("mapped mangrove before, not after", "hi"),
            ae_span=re.search(r"\((.*)\)", ae[0]).group(1) if ae else "",
            ae_dist=get("embedding cosine distance 2"),
            ae_dist_placebo=get("embedding cosine distance, event-free"),
            ae_r2=get("explained by embedding change")))
    return pd.DataFrame(rows)


def fig_storms(st, cfg, out):
    import matplotlib.pyplot as plt
    keep = st.area.isin(["la_paz", "magdalena_psc"]) | (st.area.str.startswith("jamaica")
                                                        & st.event.isin(["Beryl 2024", "Melissa 2025"]))
    st = st[keep].iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9, 0.62 * len(st) + 1.9))
    h = 0.24
    series = [("s2_drop_pct", "Sentinel-2: NDVI drop > 0.1, 1-4 months after", BLUE),
              ("placebo_drop_pct", "Sentinel-2, same months in storm-free years (median)", GREY),
              ("ae_lost_pct", "Embedding map: mangrove before, not after", ORANGE)]
    for j, (col, lab, c) in enumerate(series):
        y = np.arange(len(st)) + (1 - j) * (h + 0.03)
        v = st[col].fillna(0).values
        ax.barh(y, v, h, color=c, label=lab)
        for yy, vv, raw in zip(y, v, st[col].values):
            ax.text(vv + 1, yy, "n/a" if np.isnan(raw) else f"{vv:.0f}%", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(np.arange(len(st)), [f"{r.event}\n{cfg['areas'][r.area]['label'].split(' (')[0]}" for r in st.itertuples()],
                  fontsize=8)
    ax.set_xlim(0, 105)
    ax.set_ylim(-0.6, len(st) - 0.4)
    ax.set_xlabel("% of sampled mangrove pixels", color=INK2, fontsize=8.5)
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.01, 0.955),
               frameon=False, fontsize=8, ncol=1)
    fig.suptitle("Which data source sees a storm", x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 1 - 1.15 / fig.get_figheight()))
    fig.savefig(out, dpi=150)
    plt.close(fig)
