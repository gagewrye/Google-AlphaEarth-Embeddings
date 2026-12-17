"""Step 4: figures from the result tables (no Earth Engine, no drone data).

    python -m risk.figures
"""
import re

import numpy as np
import pandas as pd

from .pull import HERE, load_config

BLUE, ORANGE, GREY, INK, INK2, GRID = "#257de0", "#f47230", "#9a9a9a", "#191919", "#666666", "#e7e7e7"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c2c2c2")
    ax.tick_params(colors=INK2, length=0, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_series(cfg, res, events, areas, out, title):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(areas), 1, figsize=(9, 1.9 * len(areas) + 0.8), sharex=True)
    for ax, a in zip(np.atleast_1d(axes), areas):
        s = pd.read_csv(res / "series" / f"{a}.csv")
        t = pd.to_datetime(s.month)
        ax.axhline(0, color="#c2c2c2", linewidth=0.8)
        ax.plot(t, s.ndvi_anom, color=BLUE, linewidth=1.6)
        ev = events[events.area == a] if len(events) else events
        for k, e in enumerate(ev.itertuples()):
            d = pd.Timestamp(e.date)
            ax.axvline(d, color=INK2, linewidth=0.8, linestyle=(0, (3, 2)))
            ax.annotate(e.name, (d, 1.0), xycoords=("data", "axes fraction"), xytext=(2, -2 - 9 * (k % 2)),
                        textcoords="offset points", fontsize=7, color=INK2, va="top")
        lim = max(0.06, float(np.nanmax(np.abs(s.ndvi_anom))) * 1.15)
        ax.set_ylim(-lim, lim)
        ax.set_title(cfg["areas"][a]["label"], loc="left", fontsize=9, color=INK)
        _style(ax)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK)
    fig.text(0.01, 0.005, "Median over sampled mangrove pixels of Sentinel-2 NDVI minus each pixel's own "
             "month-of-year median. Dashed lines: storms within 100 km at 50 kt or more.", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(out, dpi=150)
    plt.close(fig)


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


def fig_canopy(res, cfg, out):
    import matplotlib.pyplot as plt
    a = pd.read_csv(res / "drone_canopy_agreement.csv")
    maps = [("GMW 2020 extent", "GMW 2020 extent", GREY),
            ("embedding map (pooled logreg)", "Embedding map", ORANGE),
            ("embedding map and NDVI >= threshold from the other sites", "Embedding map and Sentinel-2 NDVI threshold", BLUE)]
    sites = list(cfg["drone"]["sites"])
    fig, ax = plt.subplots(figsize=(8, 3.8))
    w = 0.25
    for j, (key, lab, c) in enumerate(maps):
        v = [float(a[(a["site"] == s) & (a["map"] == key)].iou.iloc[0]) for s in sites]
        x = np.arange(len(sites)) + (j - 1) * (w + 0.02)
        ax.bar(x, v, w, color=c, label=lab)
        for xx, vv in zip(x, v):
            ax.text(xx, vv + 0.015, f"{vv:.2f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(np.arange(len(sites)), [cfg["drone"]["sites"][s]["label"] for s in sites], fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_ylabel("IoU against drone canopy (>= 50% of the cell)", color=INK2, fontsize=8.5)
    _style(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("Extent maps over-map canopy; a Sentinel-2 greenness test removes most of the excess",
                 loc="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_groups(res, cfg, out):
    """NDVI through time for drone-confirmed canopy and for mapped extent with no canopy."""
    import matplotlib.pyplot as plt
    s = pd.read_csv(res / "drone_series.csv")
    ev = pd.read_csv(res / "events.csv")
    from .drone_check import AREA_OF
    sites = [x for x in cfg["drone"]["sites"] if x in set(s.site)]
    fig, axes = plt.subplots(len(sites), 1, figsize=(9, 2.1 * len(sites) + 0.6), sharex=True)
    for ax, site in zip(np.atleast_1d(axes), sites):
        ns = []
        for g, c in (("canopy >= 50%", BLUE), ("extent, canopy < 5%", ORANGE)):
            q = s[(s.site == site) & (s.group == g)]
            if len(q):
                ax.plot(pd.to_datetime(q.month), q.ndvi, color=c, linewidth=1.5, label=g)
                ns.append(f"{g}: {q.n.iloc[0]} cells")
        for k, e in enumerate(ev[ev.area == AREA_OF[site]].itertuples()):
            ax.axvline(pd.Timestamp(e.date), color=INK2, linewidth=0.8, linestyle=(0, (3, 2)))
            ax.annotate(e.name, (pd.Timestamp(e.date), 1.0), xycoords=("data", "axes fraction"),
                        xytext=(2, -2 - 9 * (k % 2)), textcoords="offset points", fontsize=7, color=INK2, va="top")
        f = cfg["drone"]["sites"][site]
        ax.axvline(pd.Timestamp(f"{f['year']}-{f['month']:02d}-15"), color=INK, linewidth=1)
        ax.set_ylim(-0.1, 0.95)
        ax.set_title(f"{f['label']} ({'; '.join(ns)})", loc="left", fontsize=9, color=INK)
        _style(ax)
    h, l = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(h, ["drone canopy >= 50% of the cell", "mapped extent, drone canopy < 5%"], loc="upper right",
               bbox_to_anchor=(0.99, 0.965), frameon=False, fontsize=8, ncol=2)
    fig.text(0.01, 0.005, "Solid vertical line: drone flight. Dashed: storms within 100 km at 50 kt or more.",
             fontsize=7.5, color=INK2)
    fig.suptitle("Monthly Sentinel-2 NDVI of drone-labelled cells inside the mapped mangrove extent",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.02, 1, 0.93))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def write_summary(res, st):
    """Team-format summary.csv: headline measured numbers only."""
    import subprocess
    from datetime import date
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                            cwd=HERE).stdout.strip()
    rows = []

    def add(model, features, region, metric, value, notes):
        rows.append(dict(package="wp8", model=model, features=features, split="pooled", region=region, seed=0,
                         n_labels="", metric=metric, value=value, commit=commit, date=date.today().isoformat(),
                         notes=notes))
    a = pd.read_csv(res / "drone_canopy_agreement.csv")
    names = {"GMW 2020 extent": ("gmw_v3", "none"), "embedding map (pooled logreg)": ("logreg", "alphaearth"),
             "embedding map and NDVI >= threshold from the other sites": ("logreg+ndvi_threshold", "alphaearth+s2")}
    for r in a.itertuples():
        if r.map in names:
            add(*names[r.map], r.site, "canopy_iou", round(r.iou, 4),
                "against drone canopy >= 0.5 at flight year; NDVI threshold fitted on the other sites")
    for r in st.itertuples():
        add("ndvi_event_study", "s2", r.area, "ndvi_drop_pct", r.s2_drop_pct, f"{r.event}; pixels with NDVI drop > 0.1, 1-4 months after")
        if np.isfinite(r.ae_lost_pct):
            add("logreg", "alphaearth", r.area, "mapped_loss_pct", r.ae_lost_pct, f"{r.event}; mangrove before, not after, {r.ae_span}")
    pd.DataFrame(rows).to_csv(res / "summary.csv", index=False)


def main():
    import matplotlib
    matplotlib.use("Agg")
    cfg = load_config()
    res = HERE / cfg["results_dir"]
    (res / "figures").mkdir(exist_ok=True)
    ind = pd.read_csv(res / "indicators.csv")
    ev = pd.read_csv(res / "events.csv")
    baja = [a for a in cfg["areas"] if not a.startswith("jamaica")]
    jam = [a for a in cfg["areas"] if a.startswith("jamaica")]
    fig_series(cfg, res, ev, baja, res / "figures" / "series_baja.png",
               "Baja California Sur: mangrove greenness against its own seasonal norm")
    fig_series(cfg, res, ev, jam, res / "figures" / "series_jamaica.png",
               "Jamaica: mangrove greenness against its own seasonal norm")
    st = storm_table(ind, ev)
    st.round(4).to_csv(res / "storm_table.csv", index=False)
    fig_storms(st, cfg, res / "figures" / "storms.png")
    if (res / "drone_canopy_agreement.csv").exists():
        write_summary(res, st)
    if (res / "drone_canopy_agreement.csv").exists():
        fig_canopy(res, cfg, res / "figures" / "canopy_agreement.png")
        fig_groups(res, cfg, res / "figures" / "canopy_groups.png")


if __name__ == "__main__":
    main()
