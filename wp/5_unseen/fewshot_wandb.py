"""Log the local-label learning curve (results/fewshot_curve.csv) to W&B as one run per model.
    python wp/5_unseen/fewshot_wandb.py
"""
from pathlib import Path

import pandas as pd
import wandb

HERE = Path(__file__).resolve().parent

if __name__ == "__main__":
    c = pd.read_csv(HERE / "results" / "fewshot_curve.csv")
    for model, g in c.groupby("model"):
        run = wandb.init(project="alphaearth-mangrove-paper", group="wp5", job_type="lead",
                         name=f"fewshot/{model}", tags=["wp5", "lead", "fewshot", model],
                         notes="WP5 lead: mangrove IoU on unseen regions vs k local labelled "
                               "pixels added to the 11-region pool (weight 1 or region-equal) or "
                               "used alone; 3 seeds x 3 block draws; test on other blocks",
                         config=dict(model=model, ks=sorted(g.k.unique().tolist()), repeats=9),
                         reinit="finish_previous")
        run.log({"curve": wandb.Table(dataframe=g.round(4))})
        run.summary.update({f"{r.region}/{r.mode}/k{r.k}/mangrove_iou": r.mean
                            for r in g.itertuples()})
        run.finish()
