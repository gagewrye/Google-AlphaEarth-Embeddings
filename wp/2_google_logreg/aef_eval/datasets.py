"""Registry and loaders for the 15 evaluations released with the AlphaEarth Foundations paper.

Source: DeepMind, "Supplemental Evaluation Datasets", Zenodo, https://doi.org/10.5281/zenodo.16585402
(evaluation.zip, md5 dabf937b8b404ce399afc19fb041dcc4). Each evaluation is one CSV of points with a
fixed train/test split plus a `*_trial_groups.json` that lists the trials Google ran.

The released annual embeddings summarise calendar years, so every row is mapped to one calendar
year (two for change detection): the year that contains the midpoint of the row's valid period.
For Jan-1-to-Jan-1 valid periods that is exactly the labelled year. For single-date, monthly and
date-centred labels it is the closest thing the annual product offers and is NOT what the paper
evaluated (the paper summarised embeddings over each row's own valid period).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ZENODO_URL = "https://zenodo.org/records/16585402/files/evaluation.zip?download=1"
ZENODO_MD5 = "dabf937b8b404ce399afc19fb041dcc4"
BANDS = [f"A{i:02d}" for i in range(64)]
FIRST_YEAR, LAST_YEAR = 2017, 2025  # years present in GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL


@dataclass(frozen=True)
class Spec:
    name: str
    path: str      # CSV path inside evaluation/
    task: str      # classification | regression | change
    cadence: str   # how the paper's valid period relates to a calendar year


SPECS = {s.name: s for s in [
    Spec("africa_crop_mask", "africa_crop_mask/africa_crop_mask.csv", "classification", "annual"),
    Spec("aster_ged", "aster_ged/aster_ged.csv", "regression", "annual"),
    Spec("canada_crops_coarse", "canada_crops/canada_crops_coarse/canada_crops_coarse.csv",
         "classification", "single-date"),
    Spec("canada_crops_fine", "canada_crops/canada_crops_fine/canada_crops_fine.csv",
         "classification", "single-date"),
    Spec("descals", "descals/descals.csv", "classification", "annual"),
    Spec("ethiopia_crops", "ethiopia_crops/ethiopia_crops.csv", "classification", "single-date"),
    Spec("glance", "glance/glance.csv", "classification", "annual"),
    Spec("lcmap_lc", "lcmap/lcmap_lc/lcmap_lc.csv", "classification", "annual"),
    Spec("lcmap_lu", "lcmap/lcmap_lu/lcmap_lu.csv", "classification", "annual"),
    Spec("lcmap_lcc", "lcmap/lcmap_lcc/lcmap_lcc.csv", "change", "annual"),
    Spec("lcmap_luc", "lcmap/lcmap_luc/lcmap_luc.csv", "change", "annual"),
    Spec("lucas_lc", "lucas/lucas_lc/lucas_lc.csv", "classification", "single-date"),
    Spec("lucas_lu", "lucas/lucas_lu/lucas_lu.csv", "classification", "12 months, not a calendar year"),
    Spec("openet_ensemble", "openet/openet_ensemble.csv", "regression", "monthly"),
    Spec("us_trees", "us_trees/us_trees.csv", "classification", "12 months, not a calendar year"),
]}


def midpoint_year(start_ms, end_ms):
    """Calendar year (UTC) containing the midpoint of [start, end]."""
    mid = (np.asarray(start_ms, dtype="int64") + np.asarray(end_ms, dtype="int64")) // 2
    return pd.to_datetime(mid, unit="ms").year.to_numpy()


def load_points(root, name):
    """Rows of one evaluation with `year` (and `year_before`/`year_after` for change) added."""
    spec = SPECS[name]
    df = pd.read_csv(Path(root) / spec.path)
    df["row"] = np.arange(len(df))
    if spec.task == "change":
        df["year_before"] = midpoint_year(df.valid_time_start_before_ms, df.valid_time_end_before_ms)
        df["year_after"] = midpoint_year(df.valid_time_start_after_ms, df.valid_time_end_after_ms)
    else:
        df["year"] = midpoint_year(df.valid_time_start_ms, df.valid_time_end_ms)
    return df


def trial_groups(root, name):
    spec = SPECS[name]
    p = Path(root) / spec.path
    return json.loads((p.parent / (p.stem + "_trial_groups.json")).read_text())


def max_trial(root, name):
    """(samples per class or bin, repeats) of Google's max trial for this evaluation."""
    g = [t for t in trial_groups(root, name) if t["model_type"].endswith("linear")]
    top = max(g, key=lambda t: t["samples_n"])
    return top["samples_n"], top["repeats_n"]


def point_requests(root, names=None):
    """Unique (x, y, year) triples needed across evaluations."""
    out = []
    for name in names or SPECS:
        df = load_points(root, name)
        cols = ["year_before", "year_after"] if SPECS[name].task == "change" else ["year"]
        for c in cols:
            out.append(pd.DataFrame({"x": df.x, "y": df.y, "year": df[c]}))
    req = pd.concat(out, ignore_index=True).drop_duplicates().reset_index(drop=True)
    return req[req.year.between(FIRST_YEAR, LAST_YEAR)].reset_index(drop=True)


def attach_embeddings(df, emb, task):
    """Join sampled embeddings onto evaluation rows. Returns (X, kept rows). Rows whose pixel is
    masked in the embedding product (or whose year is outside the product) are dropped."""
    key = emb.set_index(["x", "y", "year"])[BANDS]

    def take(year_col):
        idx = pd.MultiIndex.from_arrays([df.x, df.y, df[year_col]])
        return key.reindex(idx).to_numpy(dtype="float32")

    X = np.hstack([take("year_before"), take("year_after")]) if task == "change" else take("year")
    ok = np.isfinite(X).all(axis=1)
    return X[ok], df[ok].reset_index(drop=True)
