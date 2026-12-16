"""Step 1 of the blind check: draw the stratified pixel sample and write the key and the sheet.

Population: every valid 10 m pixel of the change model's held-out test chips (0.1 degree blocks,
split_blocks(df, 0.2, seed + 1), as in change.run), all regions, for one year pair (default
2024 -> 2025, the model's test year). For each pixel the bundle gives
  detected change   classifier class in the before year != class in the after year (water merged
                    into tidal flat): the target the forecaster is trained and scored on
  forecast          next_class forecast for the after year from the two years before it
Pixels are stratified by region and by wp6lib.STRATA (transition type for detected change;
tide flip / forecast-flagged / embedding moved / stable mangrove / stable other otherwise) and
drawn without replacement with a fixed seed. weight = population pixels per sampled pixel in
that region x stratum cell.

Writes (to --out, default results/sample):
  key.csv     id, region, chip, row, col, stratum, weight and every prediction. Never shown to
              the labellers.
  sheet.csv   id, lon, lat, crs, x, y, year_before, year_after. The only file (with the image
              chips rendered from it by render_chips.py) the labellers see. Row order is random.
  strata.csv  population and sample size per region x stratum.

usage: python draw_sample.py --bundle results/models/change_logreg_k2.pt [--temporal data/temporal]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pyproj import Transformer

from mangrove_embed.change import class_names
from mangrove_embed.deploy import Bundle
from mangrove_embed.seg.train import add_blocks, load_index, split_blocks

from wp6lib import ALLOC, STRATA, allocate, assign_strata

HERE = Path(__file__).resolve().parent
BLOCK_DEG = 0.1


def chip_predictions(bundle, path, y0, y1):
    """One chip -> dict of flat per-pixel arrays for the year pair (valid pixels only) + index."""
    d = np.load(path)
    x, years = d["x"], [int(v) for v in d["years"]]
    j = {y: i for i, y in enumerate(years)}
    ok = (np.abs(x.astype(np.float32)).sum(1) > 0).all(0).ravel()
    flat = np.flatnonzero(ok)
    e = {y: torch.from_numpy(x[j[y]].reshape(64, -1).T[flat].astype(np.float32)) for y in (y0 - 1, y0, y1)}
    p0, p1 = bundle.classify(e[y0]), bundle.classify(e[y1])
    lin = bundle.classifier.readout if bundle.merge_tide else bundle.classifier
    with torch.no_grad():
        raw0 = lin(e[y0].to(bundle.device)).argmax(1).cpu().numpy()
        raw1 = lin(e[y1].to(bundle.device)).argmax(1).cpu().numpy()
    f = bundle.forecast(torch.stack([e[y0 - 1], e[y0]], 1))
    cos = (e[y0] * e[y1]).sum(1).numpy() / np.maximum(
        e[y0].norm(dim=1).numpy() * e[y1].norm(dim=1).numpy(), 1e-12)
    c0 = p0.argmax(1)
    return dict(flat=flat, c0=c0, c1=p1.argmax(1), raw0=raw0, raw1=raw1,
                p_stay0=p0[np.arange(len(c0)), c0],            # 1 - this = persistence's change score
                detect_p_change=1 - (p0 * p1).sum(1), p_mangrove0=p0[:, 0], p_mangrove1=p1[:, 0],
                f_next=f["next"], f_p_change=f["p_change"], f_p_mangrove=f["p_mangrove"], cos=cos)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=str(HERE / "results/models/change_logreg_k2.pt"))
    ap.add_argument("--temporal", default=str(HERE / "data/temporal"))
    ap.add_argument("--out", default=str(HERE / "results/sample"))
    ap.add_argument("--year-before", type=int, default=2024)
    ap.add_argument("--year-after", type=int, default=2025)
    ap.add_argument("--seed", type=int, default=6)
    ap.add_argument("--per-region-scale", type=float, default=1.0, help="multiply wp6lib.ALLOC")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    bundle = Bundle.load(a.bundle)
    names = class_names(bundle.merge_tide)
    raw_names = class_names(False)
    df = add_blocks(load_index(a.temporal), BLOCK_DEG)
    df = df[split_blocks(df, 0.2, bundle.meta["config"]["seed"] + 1)].reset_index(drop=True)
    alloc = {k: int(round(v * a.per_region_scale)) for k, v in ALLOC.items()}
    keys, strata_rows = [], []
    for region, g in df.groupby("region"):
        g = g.reset_index(drop=True)
        parts = []
        for ci, r in g.iterrows():
            p = chip_predictions(bundle, r.path, a.year_before, a.year_after)
            p["chip_i"] = np.full(len(p["flat"]), ci, np.int32)
            parts.append(p)
        P = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        P["stratum"] = assign_strata(P["c0"], P["c1"], P["raw0"], P["raw1"], P["f_next"], P["cos"])
        avail = {s: int((P["stratum"] == i).sum()) for i, s in enumerate(STRATA)}
        n = allocate(avail, alloc)
        for i, s in enumerate(STRATA):
            strata_rows.append(dict(region=region, stratum=s, population_px=avail[s], sample_px=n[s],
                                    weight=avail[s] / n[s] if n[s] else np.nan,
                                    mean_f_p_change=float(P["f_p_change"][P["stratum"] == i].mean())
                                    if avail[s] else np.nan))
            if not n[s]:
                continue
            pick = rng.choice(np.flatnonzero(P["stratum"] == i), n[s], replace=False)
            chips = g.iloc[P["chip_i"][pick]]
            row, col = np.divmod(P["flat"][pick], 128)
            x = chips.x0.values + (col + 0.5) * 10
            y = chips.y1.values - (row + 0.5) * 10
            lon, lat = Transformer.from_crs(chips.crs.iloc[0], "EPSG:4326", always_xy=True).transform(x, y)
            keys.append(pd.DataFrame(dict(
                region=region, chip=chips.chip.values, chip_kind=chips.kind.values, row=row, col=col,
                crs=chips.crs.values, x=x, y=y, lon=lon, lat=lat, stratum=s, weight=avail[s] / n[s],
                class_before=[names[c] for c in P["c0"][pick]], class_after=[names[c] for c in P["c1"][pick]],
                raw_before=[raw_names[c] for c in P["raw0"][pick]],
                raw_after=[raw_names[c] for c in P["raw1"][pick]],
                detected_change=P["c0"][pick] != P["c1"][pick], detect_p_change=P["detect_p_change"][pick],
                persist_p_change=1 - P["p_stay0"][pick], p_mangrove_before=P["p_mangrove0"][pick],
                p_mangrove_after=P["p_mangrove1"][pick],
                forecast_class=[names[c] for c in P["f_next"][pick]],
                forecast_change=P["f_next"][pick] != P["c0"][pick], forecast_p_change=P["f_p_change"][pick],
                forecast_p_mangrove=P["f_p_mangrove"][pick], cosine=P["cos"][pick])))
        print(f"{region}: {len(g)} test chips, {len(P['c0'])} px, sample {n}")
    key = pd.concat(keys, ignore_index=True)
    key = key.iloc[rng.permutation(len(key))].reset_index(drop=True)          # random order: ids carry no information
    key.insert(0, "id", [f"px{i:04d}" for i in range(1, len(key) + 1)])
    key["year_before"], key["year_after"] = a.year_before, a.year_after
    key.round(6).to_csv(out / "key.csv", index=False)
    key[["id", "lon", "lat", "crs", "x", "y", "year_before", "year_after"]].round(6).to_csv(out / "sheet.csv", index=False)
    pd.DataFrame(strata_rows).round(4).to_csv(out / "strata.csv", index=False)
    print(key.stratum.value_counts().to_string())
    print(f"{len(key)} pixels -> {out / 'key.csv'} (predictions), {out / 'sheet.csv'} (for labelling)")


if __name__ == "__main__":
    main()
