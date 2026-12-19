"""Remove W&B summary values that are fallbacks, not measurements.

train.py logs a `date:<input>:-2` variant for every site, but the embedding collection starts in
2017, so for the 2018 Baja flights "two years earlier" fell back to the flight-year raster. The
result JSONs mark these (`available`) and report.py drops them; this removes the same keys from
the W&B run summaries of group wp9.

    python -m fusion.wandb_clean
"""
import wandb

from .common import load_config


def main():
    cfg = load_config()
    fixed = 0
    for r in wandb.Api().runs(cfg["wandb_project"], filters={"group": cfg["wandb_group"]}):
        if r.state != "finished":
            continue
        keys = [k for k in r.summary.keys() if k.startswith("test/") and "/date:" in k and k.split("/")[2].endswith(":-2")
                and (k.split("/")[1] in ("la_paz", "puerto_san_carlos")
                     or (k.split("/")[1] == "overall" and r.config.get("split") != "loso_jamaica"))]
        for k in keys:
            del r.summary[k]
        if keys:
            r.summary.update()
            fixed += 1
    print(f"fallback year -2 values removed from {fixed} runs")


if __name__ == "__main__":
    main()
