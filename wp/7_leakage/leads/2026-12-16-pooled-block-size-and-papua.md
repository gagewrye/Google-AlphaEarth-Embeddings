# Lead: the pooled protocol uses 0.1 degree blocks, and the FCN mean skips Papua

**Status:** proposed, for Gage. Dec 16, 2026. No code outside this package was changed.

**Finding 1.** `block_deg: 0.05` in `configs/default.yaml` is passed only to `mangrove diagnose`.
The pooled splits in `train-seg`, `compare-pixel --protocol pooled` and `change` use
`TrainConfig.block_deg = 0.1` / `ChangeConfig.block_deg = 0.1`. The committed pooled run files
record `block_deg: 0.1`. The README says "held-out ~5 km blocks".

**Finding 2.** `results/model_comparison/pooled_fcn_rf1/summary.csv` has Papua at IoU 0 with 0
mangrove pixels in 4 test chips. The README's 0.91 is the mean over the other 10 regions (0.908);
`compare-seg` would print 0.826.

**Evidence.** `src/mangrove_embed/cli.py` (`_train_config` never reads `cfg.block_deg`),
`src/mangrove_embed/seg/train.py` line 53, `results/repro_table.csv` in this package.

**Next step, if wanted.** A small shared-code PR that (a) passes the config's `block_deg` to
`TrainConfig`, or renames the README wording to about 11 km, and (b) makes `split_blocks` or
`compare-seg` skip regions whose test chips hold no mangrove pixel. Neither changes a result in
this package.

**Paper section affected.** Evaluation methods; the model-choice table caption.
