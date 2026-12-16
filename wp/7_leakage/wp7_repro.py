"""
WP7: rerun the repo's own pooled protocol for the three models with a pooled number in the README
(per-pixel FCN 0.91, logistic regression 0.90, MLP 128-64 + BatchNorm + dropout 0.90).

  python wp/7_leakage/wp7_repro.py [--models logreg fcn_rf1 mlp_bn] [--seeds 0 1 2]

It calls the functions behind `mangrove compare-pixel --protocol pooled` and
`mangrove train-seg --protocol pooled` unchanged (block size 0.1 degrees from TrainConfig, test =
20% of each region's blocks). Equivalent CLI commands:

  mangrove compare-pixel --protocol pooled --models logreg --seed N
  mangrove train-seg --protocol pooled --model fcn --fcn-dilations 0,0,0,0,0 --fcn-width 184 [--seed N]
  mangrove train-seg --protocol pooled --model mlp --mlp-hidden 128,64 --mlp-norm --mlp-dropout 0.1 --seed N

The committed FCN run (results/model_comparison/pooled_fcn_rf1) has no --seed, i.e. seed 42 from
configs/default.yaml; `--seeds 42` here reproduces that folder name. Results go to
results/repro/model_comparison/ in this package, never to the repo's results/.
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

import wp7_leakage as L  # noqa: E402
from wp7_sweep import WANDB, load_config  # noqa: E402

NOTE = ("WP7 reproduction of the README pooled number for {m} (seed {s}) with the repo's own "
        "pooled protocol: 0.1 degree blocks, 20% of blocks per region held out.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(HERE / "config.yaml"))
    ap.add_argument("--models", nargs="*", default=["logreg", "fcn_rf1", "mlp_bn"])
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--loader-workers", type=int, default=4)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    L.limit_resources()
    out = HERE / "results" / "repro" / "model_comparison"
    for m in a.models:
        for s in a.seeds:
            if m == "logreg":
                from mangrove_embed.pixel import run_pooled
                from mangrove_embed.wb import log_run, metric_summary
                if (out / f"pooled_pixel_logreg_s{s}" / "summary.csv").exists():
                    continue
                res = run_pooled(cfg["chips_dir"], str(out), ("logreg",), seed=s)["logreg"]
                if not a.no_wandb:
                    log_run(WANDB["project"], None, WANDB["group"], f"repro_pooled_pixel_logreg_s{s}",
                            "pooled", dict(model="logreg", seed=s, block_deg=0.1,
                                           description=NOTE.format(m=m, s=s)),
                            metric_summary({r.region: {k: v for k, v in r._asdict().items()
                                                       if k not in ("region", "protocol", "Index")}
                                            for r in res.itertuples()}), tags=["wp7", "repro", "logreg"])
            else:
                from mangrove_embed.seg.train import TrainConfig, run, run_name
                tc = TrainConfig(chips_dir=cfg["chips_dir"], out_dir=str(out), seed=s,
                                 name_seed=s != 42, workers=a.loader_workers, **L.TORCH_MODELS[m],
                                 wandb=not a.no_wandb, wandb_project=WANDB["project"],
                                 wandb_group=WANDB["group"], wandb_tags=("wp7", "repro"),
                                 wandb_notes=NOTE.format(m=m, s=s))
                tc.wandb_name = "repro_" + run_name(tc, "pooled")
                if (out / run_name(tc, "pooled") / "summary.csv").exists():
                    continue
                run(tc, "pooled")


if __name__ == "__main__":
    main()
