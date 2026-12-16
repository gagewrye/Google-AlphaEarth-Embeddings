"""The embedding-based mangrove map used for comparison: the repo's per-pixel logistic regression
(mangrove_embed.pixel.make("logreg")) fitted on the shared 2020 labelled points of all 11
regions (centre-pixel embedding, 11 classes), then applied to any year's embeddings.

    python -m risk.classifier        # fits, caches data/logreg_pooled.joblib, logs to W&B
"""
from pathlib import Path

import numpy as np
import pandas as pd

from . import polite
from .pull import HERE, load_config

COLS = [f"s0_A{i:02d}" for i in range(64)]


def training_table(shared):
    files = sorted(Path(shared, "processed").glob("*_labeled.parquet"))
    return pd.concat([pd.read_parquet(f, columns=COLS + ["class", "region"]) for f in files],
                     ignore_index=True)


def fit(df, seed=0):
    from mangrove_embed.pixel import make
    return make("logreg", seed).fit(df[COLS].values, df["class"].values)


def mangrove_prob(model, emb):
    """P(mangrove) for embeddings [..., 64]; NaN where the embedding is missing."""
    from mangrove_embed import MANGROVE
    flat = emb.reshape(-1, emb.shape[-1])
    ok = np.isfinite(flat).all(1)
    out = np.full(len(flat), np.nan, np.float32)
    if ok.any():
        out[ok] = model.predict_proba(flat[ok])[:, list(model.classes_).index(MANGROVE)]
    return out.reshape(emb.shape[:-1])


def load_model(cfg=None, data=None):
    import joblib
    cfg = cfg or load_config()
    path = HERE / cfg["data_dir"] / "logreg_pooled.joblib"       # one model for every area
    if not path.exists():
        main()
    return joblib.load(path)


def main():
    import joblib
    from sklearn.model_selection import GroupKFold, cross_val_predict
    polite()
    cfg = load_config()
    df = training_table(cfg["shared_data_dir"])
    model = fit(df)
    out = HERE / cfg["data_dir"]
    out.mkdir(exist_ok=True)
    joblib.dump(model, out / "logreg_pooled.joblib")
    # leave-one-region-out check on the labelled points (balanced sample, not the chip metric)
    from mangrove_embed import MANGROVE
    from mangrove_embed.pixel import make
    pred = cross_val_predict(make("logreg"), df[COLS].values, df["class"].values,
                             groups=df.region.values, cv=GroupKFold(df.region.nunique()))
    t, p = df["class"].values == MANGROVE, pred == MANGROVE
    iou = float((t & p).sum() / (t | p).sum())
    print(f"logreg pooled: {len(df)} labelled points, {df.region.nunique()} regions; "
          f"leave-one-region-out mangrove IoU on labelled points {iou:.3f}")
    try:
        from mangrove_embed.wb import log_run
        log_run("alphaearth-mangrove-paper", None, "wp8", "wp8-logreg-pooled-points", "train",
                dict(model="logreg", features="alphaearth_2020_centre_pixel", n=len(df),
                     description="WP8: pooled per-pixel logreg on the shared 2020 labelled points, "
                                 "used only to read annual mangrove/not-mangrove at risk-indicator pixels"),
                {"loro_points/mangrove_iou": iou}, tags=["wp8"])
    except Exception as e:                               # W&B outage must not block the analysis
        print("W&B logging failed:", str(e)[:200])
    (HERE / cfg["results_dir"]).mkdir(exist_ok=True)
    pd.DataFrame([dict(model="logreg", split="loro_points", n=len(df), mangrove_iou=round(iou, 4))]) \
        .to_csv(HERE / cfg["results_dir"] / "classifier_check.csv", index=False)


if __name__ == "__main__":
    main()
