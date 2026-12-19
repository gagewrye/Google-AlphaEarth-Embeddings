# WP10: public aerial and drone datasets for the AlphaEarth fusion test

**Question:** on which public, non-coastal sub-0.3 m segmentation datasets can WP9's test be repeated:
does adding the AlphaEarth annual embedding (and Sentinel-2) to high-resolution imagery improve
land-cover segmentation on held-out sites? This package began as a survey, a feasibility check and data
preparation with no training. The **addendum** below (18 Dec) reports the first FLAIR-HUB training runs,
which the coordinator approved after the survey.

Branch `wp/10_public_drone`, work of 2026-12-18 (round 3: 2026-12-19). Every number below comes from a script in
`pubdrone/` and a table in `results/` (commands at the end). The search is logged query by query in
`SEARCH_LOG.md`.

## Answer

1. **One dataset passes every requirement: FLAIR-HUB (IGN France).** It has 0.2 m aerial
   orthophotos with 15 land-cover classes in 70 departements, flown 2017-2022 (mostly 2019-2021), as Lambert-93
   GeoTIFFs under the Etalab open licence. It is prepared here in WP9's tile format: 214 ROIs in 69
   departements (72 domains), 18,605 tiles of 512 px, with AlphaEarth (every year 2017-2025) and
   Sentinel-2 rasters per ROI. 26 GB on disk.
2. **Nothing at 0.1 m or finer passes.**
   - DroneDeploy's download is dead and it has no licence.
   - The Serbia UAV set (0.04 m, 27 sites) has sparse segment labels and no licence on its
     processed record.
   - Most drone benchmarks ship no coordinates.
   - The only 0.1 m route found is to build labels from national vector data (SWISSIMAGE 10 cm +
     swissTLM3D, or the Dutch 7.5 cm orthophoto + BGT).
3. **Earth Engine works within the restricted quota.** 3,193 requests (422 at the flight year,
   2,771 for the date controls) all succeeded. The full pull for 214 ROIs took 28 minutes of wall
   time with 3 workers: 0.95 s per embedding request, 2.1 s per Sentinel-2 composite (median).
4. **Georeferencing is good.** All 18,675 patches read match their metadata grid. The aerial
   imagery sits a median of 4 m (Sentinel-2) or 3 m (embedding) from where the 10 m data says it
   should; 97-99% of ROIs are within 10 m.
5. **FLAIR is not new ground.** PinMix (8 Dec 2026) fused AlphaEarth with FLAIR aerial imagery on
   held-out domains (+0.06 to +1.84 mIoU). FLAIR #2 / FLAIR-HUB fused Sentinel-2 (+0.2 to +1.7, +0.6). A
   FLAIR run would test whether WP9's large held-out-site gain survives when training already spans
   about 50 departements. The published numbers suggest it will be much smaller.
6. **Estimated cost of the WP9 arm set:** 105 ResNet18 runs (7 splits x 15) in about 9 GPU-hours.
   Allow 13 with a 1.5x margin. The official split alone is 15 runs, about 1.3 hours.
7. **Training (addendum).** On held-out departements AlphaEarth adds +0.045 mIoU (RGB) and +0.043
   (RGBI), and +0.072 on a held-out region. Near-infrared does not reduce the gain overall, only on
   the forest classes. With the training volume fixed, the gain is about +0.06 to +0.07 whether
   training covers 2 or 56 domains. The embedding year barely matters. 132 runs, 5.7 GPU-hours.
8. **Fusion points and input dropout (round 3).** WP9's ordering of fusion points only partly holds on
   FLAIR. Bottleneck fusion with whole-input dropout 0.3 is the best trade-off on both: here +0.044 with
   the embedding present and -0.006 (not clear) without it, over 5 seeds. Early fusion gains about as much
   and loses most when the embedding is missing; dropout 0.3 repairs it as well. Late fusion is not the
   most robust design here, and dropout repairs it only partly. Its collapse on water is one seed (seed 2),
   repeated in every late model trained with that seed. 45 new runs, 2.96 GPU-hours.

## Round 3 (19 Dec 2026): where to fuse, and input dropout

**Question.** On WP9's private drone surveys the fusion point changed both the gain with the embedding
present and the loss when it is missing, and whole-input dropout in training traded a little of the first
for most of the second. Does that hold on FLAIR, which is public?

**What ran.** RGB aerial + AlphaEarth (flight year), the 11 coarse classes, split `official`, the
addendum's schedule. Each model is scored with the embedding present and missing (set to its training
mean). Seeds 0-2 of the image-only and bottleneck-without-dropout runs are the addendum's, reused
unchanged. The other 45 are new (`queue_lc --only F1 F2 F1d F3`, then `--only F4 F5`):

- F1: early, FiLM and late fusion, no dropout, seeds 0-2.
- F2: bottleneck, FiLM and late fusion with dropout 0.3, seeds 0-2. As in WP9 `train8 --aux-dropout`, the
  whole embedding of a training crop is set to its mean with probability p, one draw per crop
  (`train_lc --aux-dropout`).
- F1d: F1 again on a second data draw. This is sweep draw 0 (56 training domains, 400 training tiles),
  where the image-only and bottleneck runs exist. It has less training data than `official`, so it is a
  second sample, not a replicate.
- F3: late fusion with dropout 0.5, seeds 0-2.
- F4 (follow-up): seeds 3 and 4 for image only, late and bottleneck, each with dropout 0 and 0.3.
- F5 (follow-up): early fusion with dropout 0.3, seeds 0-4.

The fusion code is WP9's `model.py`, already copied here as `wp9_model.py` with all four fusion points;
only the dropout was missing.

Tables come from `python -m pubdrone.report_fusion --tag r3b`, with the flags `--gpu`, `--seeds` and
`--water` for the last three:
- `results/lc_fusion_r3b.csv`: every class;
- `lc_fusion_summary_r3b.csv`;
- `lc_fusion_vs_nodrop_r3b.csv`;
- `lc_fusion_r3b.md`;
- `lc_fusion_gpu_r3b.csv`;
- `lc_fusion_seeds_r3b.csv`: per seed;
- `lc_fusion_water_r3b.csv`: per run, where the water pixels go.

The `_r3` files are the first, 3-seed snapshot, and their rows are unchanged where no seeds were added.

Differences are paired by seed against image only, over the seeds both arms have. **Clear** here is
WP9's rule (`report_r6.clear`): at least 3 paired differences, all of one sign, and a mean larger than
both arms' seed sd. That is stricter than the 2-standard-error rule of the addendum tables.

### mIoU against image only (`official`, image only 0.539 ± 0.010 over seeds 0-4; * = clear)

| design | dropout | seeds | present | gain | missing | change | WP9 drone, present / missing |
|---|---|---|---|---|---|---|---|
| early | 0 | 3 | 0.591 | **+0.049*** | 0.357 | -0.185* | +0.035 / -0.078 |
| bottleneck | 0 | 5 | 0.591 | **+0.051*** | 0.403 | -0.137* | +0.050 / -0.087 |
| FiLM | 0 | 3 | 0.560 | +0.018 | 0.428 | -0.114* | +0.036 / -0.064 |
| late | 0 | 5 | 0.573 | +0.034* | 0.429 | -0.110* | +0.054 / -0.041 |
| early | 0.3 | 5 | 0.582 | +0.043* | 0.523 | -0.017 | (not run) |
| bottleneck | 0.3 | 5 | 0.584 | **+0.044*** | 0.533 | **-0.006** | +0.034 / -0.015 |
| FiLM | 0.3 | 3 | 0.551 | +0.010 | 0.520 | -0.022 | +0.022 / -0.019 |
| late | 0.3 | 5 | 0.561 | +0.022 | 0.466 | -0.073* | +0.033 / -0.019 |
| late | 0.5 | 3 | 0.539 | -0.002 | 0.452 | -0.090* | +0.027 / -0.015 |

The WP9 column holds the 8-class means from `wp/9_drone_fusion/README.md` (rounds 6 and 7). They come
from private data and are not recomputed here.

Second draw (`official_d56r0`, 400 training tiles, image only 0.497 ± 0.006, 3 seeds), no dropout:
early +0.056* / -0.180*, bottleneck +0.064* / -0.141*, FiLM +0.043* / -0.101*, late +0.043* / -0.101*.

Dropout model minus the same design without dropout, paired by seed (present / missing):
- bottleneck 0.3: -0.007* / +0.130* (5 seeds);
- early 0.3: -0.013* / +0.162* (3 pairs);
- FiLM 0.3: -0.008 / +0.092* (3);
- late 0.3: -0.012* / +0.037 (5);
- late 0.5: -0.035 / +0.034 (3).

**Reading.**

- **Gain with the embedding present: the ordering does not hold.** WP9 had late ≈ bottleneck >
  FiLM ≈ early. On FLAIR, early and bottleneck lead in both draws (+0.049 to +0.064), and late and FiLM
  trail (+0.018 to +0.043). Early fusion goes from last in WP9 to level with bottleneck at the top. FiLM is among the
  weakest in both datasets; on `official` its gain is not clear.
- **Loss with the embedding missing: partly.** Every design without dropout depends on the embedding,
  as in WP9, and the losses are larger here: -0.110 to -0.185, against -0.041 to -0.087. Early is the
  most fragile, and WP9 also had it among the two most fragile. WP9's most robust design was late fusion.
  Here late and FiLM are about equal (-0.110 and -0.114; -0.101 each in the second draw), and bottleneck
  sits between them and early.
- **Dropout trade-off: holds for bottleneck, early and FiLM, only partly for late.**
  - Bottleneck at 0.3 keeps most of its gain (+0.044 against +0.051), and the loss with the embedding
    missing falls from -0.137 to -0.006. That is the WP9 result (+0.034 / -0.015 there).
  - Early at 0.3 behaves the same way: +0.043, and -0.017 missing.
  - FiLM's loss falls to -0.022, but its small gain falls to +0.010.
  - Late at 0.3 is still clearly below image only with the embedding missing (-0.073*), and its
    improvement over late without dropout (+0.037) is not clear.
  - At 0.5, late loses its gain.

### Late fusion per seed (`lc_fusion_water_r3b.csv`, embedding missing)

| dropout | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 |
|---|---|---|---|---|---|
| 0: mIoU / water IoU | 0.491 / 0.710 | 0.401 / 0.694 | **0.362 / 0.000** | 0.444 / 0.697 | 0.449 / 0.693 |
| 0.3: mIoU / water IoU | 0.494 / 0.720 | 0.454 / 0.706 | **0.388 / 0.000** | 0.479 / 0.723 | 0.515 / 0.727 |
| 0.5: mIoU / water IoU | 0.423 / 0.712 | 0.433 / 0.694 | 0.500 / 0.695 | | |

- **The water collapse is one seed, not a recurring event across seeds.** Seeds 3 and 4 do not collapse.
- **Within seed 2 it recurs.** Late fusion collapses with seed 2 without dropout, with dropout 0.3,
  and in the second draw (water IoU 0.000 there too). It does not collapse with dropout 0.5.
- **Seed 2 is the lowest mIoU in both 5-seed rows,** so it pulls the late means down. The other
  seeds score 0.401-0.515 with the embedding missing, still below image only (0.539 on average).
- **Why water goes to 0 (from the saved confusion matrices, nothing re-run).**
  - In those seed-2 models, no pixel is predicted as water once the embedding is missing: 0 pixels
    without dropout, 155 with 0.3.
  - Of the true water pixels, 84-86% go to deciduous (78% in the second draw).
  - With the embedding present, the same models find 88% of water pixels.
  - So in those models the water decision runs wholly through the embedding branch. In WP9's late
    design that branch is a 1x1 layer joined to the decoder just before the output, at full
    resolution.
  - Why only seed 2 settles there was not investigated.
- **The vineyard collapse is a separate one-off.** In seed 0 at 0.5, vineyard IoU is 0 even with the
  embedding present (`lc_fusion_seeds_r3b.csv`).

**Per class (`official`, present; `lc_fusion_r3b.md`).**
- Water, agricultural land and coniferous gain under every design. FiLM is the exception on coniferous
  (-0.055 without dropout, -0.071 with, neither clear), and that is most of FiLM's shortfall.
- Early fusion has the largest gains on brushwood (+0.079), herbaceous (+0.040) and pervious
  surfaces (+0.051).
- When the embedding is missing, water (-0.49 to -0.55 for early and bottleneck), coniferous and
  agricultural land drop most. Dropout 0.3 brings bottleneck within 0.03 of image only on every class.

**What was cut.** Nothing that was asked for. Not done: dropout on the second draw, and seeds 3-4 for
FiLM and late 0.5 (both 3 seeds) and for early without dropout (3 seeds). RGBI was not run.

**GPU time.** 45 runs, 2.96 GPU-hours from run wall times (`lc_fusion_gpu_r3b.csv`):
- 30 runs in the first queue (2.05 h; `lc_fusion_gpu_r3.csv`);
- 15 in the follow-up.

A run took 2.4-3.0 minutes, or 6.2 for late fusion. The queue's budget guard was set to 6 h for the first
queue and 2.5 h for the follow-up. The queue's own counts, which include start-up, were 2.09 h and 0.93 h.

Peak working set was 7.1 GB per run (`results/lc_run_memory_20261219_*.csv`), so the memory guard never
triggered. Every run is in W&B (group `wp10`), with a description beginning "WP10 round 3".

**Limits.**
- One split (`official`) plus one data draw.
- 5 seeds for image only, bottleneck, late (0 and 0.3) and early 0.3; 3 seeds elsewhere.
- WP9 used 8 drone classes at 0.1 m and FLAIR 11 aerial classes at 0.2 m, so a stride-32 cell is 6.4 m
  here against 3.2 m there.
- "Missing" is the training mean, as in WP9, not a model trained without the input.

## Addendum (18 Dec 2026): training on FLAIR-HUB

**What ran.** `pubdrone/queue_lc.py` runs `pubdrone/train_lc.py` (WP9's `train8`). Every run has:

- the 11 coarse classes;
- a ResNet18 U-Net with AlphaEarth or Sentinel-2 injected at the bottleneck;
- WP9's schedule, 5 x 6,000 crops of 448 px in batches of 16, so 1,875 optimisation steps in every run;
- seeds 0-2;
- the aerial image as **RGB** unless marked RGBI.

`official` holds out FLAIR-HUB's 16 benchmark test departements: 48 ROIs and 4,323 tiles. Training uses the
other 56 domains: 166 ROIs and 14,282 tiles.

mIoU comes from the confusion matrix pooled over all test tiles. A difference is called **clear** when all
paired differences (same seed, and the same domain draw in the sweep) share a sign and the mean exceeds twice
their standard error.

All 132 runs are finished. The final tables are `results/lc_*_addendum2.csv`, from
`python -m pubdrone.analyse_lc --tag addendum2`. The `addendum1` tables are the earlier snapshot of 42 runs;
their numbers are unchanged in `addendum2`. The per-run JSONs are in `results/runs_lc/`. Every run is in W&B
under `gagepersonal/alphaearth-mangrove-paper`, group `wp10`, with a description.

### Memory

The first queue was killed by Claude Code's low-memory guard after 42 runs. Before resuming:

- **Evaluation.** Every loader worker no longer holds all nine AlphaEarth years:
  - training and the standard evaluation load only the flight-year rasters;
  - each other year or Sentinel-2 window is loaded on its own for one evaluation pass, with one loader
    worker, then released;
  - the training workers are shut down before evaluation.
- **Tile reads.** Tiles are read with plain file reads (`FileRows`), not memory maps, so the 24 GB of
  tile files do not count against the processes.
- **Measurement.** `pubdrone/winmem.py` samples the run's whole process tree every 3 s. RGBI + AlphaEarth
  seed 0, with all 21 evaluation variants, ran first: **peak working set 7.2 GB**, private commit 13.5 GB.
  Free system memory fell by 7.8 GB, from 42.6 to 34.8 GB.
- **Guard.** The queue then ran with a guard: no new run if free memory is under 16 GB or the previous run
  peaked over 12 GB, and a run is killed if it passes 12 GB or free memory falls under 8 GB. It never
  triggered.

Per-run peaks are in `results/lc_run_memory_20261218_184548.csv` (the measurement run) and
`results/lc_run_memory_20261218_185046.csv` (the other 89 runs):

| runs | mean peak working set | max peak working set | max private commit |
|---|---|---|---|
| owner's 2x2 (RGBI + AlphaEarth / Sentinel-2) | 5.0-7.2 GB | 7.2 GB | 13.5 GB |
| sweep (400 tiles) | 4.6-5.2 GB | 7.2 GB | 13.5 GB |
| region0 fold | 6.1 GB | **8.0 GB** | 14.3 GB |

- Working set is what the processes keep in RAM; the 12 GB limit was applied to it.
- Private commit is reserved address space, most of it the CUDA and driver reservations of the GPU
  process. It is not resident.
- The lowest free system memory seen during the queue was 22.7 GB, with other agents running.

### Arms on `official` (`lc_arms_addendum2.csv`, `lc_controls_addendum2.csv`)

| arm | mIoU (mean ± sd) | gain over aerial-only RGB (paired) | input missing at test | input shuffled at test |
|---|---|---|---|---|
| aerial only (RGB) | 0.542 ± 0.008 | | | |
| + Sentinel-2 | 0.561 ± 0.011 | **+0.019 ± 0.003, clear** | 0.455 | 0.410 |
| + AlphaEarth | 0.587 ± 0.002 | **+0.045 ± 0.010, clear** | 0.405 | 0.265 |
| + both | 0.600 ± 0.007 | **+0.058 ± 0.006, clear** | 0.402 | 0.254 |
| + AlphaEarth, shuffled between tiles in training | 0.534 ± 0.007 | -0.008 ± 0.013, not clear | 0.534 | 0.534 |
| aerial only, RGBI | 0.559 ± 0.010 | +0.018 ± 0.009, clear | | |
| RGBI + Sentinel-2 | 0.568 ± 0.003 | | 0.478 | 0.431 |
| RGBI + AlphaEarth | 0.603 ± 0.004 | | 0.412 | 0.275 |

- The gain comes from the embedding's content, not from extra capacity. The shuffled-in-training
  control learns to ignore the input and matches aerial only.
- The models rely on the satellite input. Missing it (training mean) or getting another tile's input
  costs 0.09-0.35 mIoU, far below aerial only. That matches WP9.
- In "+ both", AlphaEarth carries almost everything:
  - AlphaEarth missing: -0.132;
  - Sentinel-2 missing: -0.005.

### The owner's 2x2: does near-infrared in the image take away AlphaEarth's gain? (`lc_rgbi_2x2_addendum2.csv`)

| | no satellite input | + AlphaEarth | AlphaEarth gain (paired by seed) |
|---|---|---|---|
| RGB | 0.542 ± 0.008 | 0.587 ± 0.002 | **+0.045 ± 0.010, clear** |
| RGBI | 0.559 ± 0.010 | 0.603 ± 0.004 | **+0.043 ± 0.011, clear** |
| gain with RGBI minus gain with RGB | | | **-0.002 ± 0.006, not clear** |

| | no satellite input | + Sentinel-2 | Sentinel-2 gain |
|---|---|---|---|
| RGB | 0.542 | 0.561 | +0.019 ± 0.003, clear |
| RGBI | 0.559 | 0.568 ± 0.003 | +0.009 ± 0.008, not clear |
| difference | | | -0.011 ± 0.009, not clear |

**Overall, near-infrared does not reduce AlphaEarth's gain on FLAIR.** The image gains about +0.018 from
NIR, and AlphaEarth adds +0.04 on top of either image. Sentinel-2's gain about halves with RGBI, as the
coordinator expected, but neither the RGBI gain nor the drop is clear of seed noise.

AlphaEarth gain per class with RGB and with RGBI (* = clear):

| class | NIR alone (no satellite) | AE gain, RGB | AE gain, RGBI | difference | reading |
|---|---|---|---|---|---|
| coniferous | +0.101* | +0.180* | +0.075* | **-0.105*** | NIR closes more than half the gap |
| deciduous | +0.032* | +0.042* | +0.021* | **-0.021*** | NIR closes half |
| herbaceous | +0.048* | +0.034* | +0.009 | -0.025 | NIR closes most (not clear) |
| water | +0.065* | +0.091* | +0.078* | -0.013 | AE still adds; little overlap |
| agricultural | +0.005* | +0.046* | +0.045* | -0.001 | AE adds, NIR does not |
| pervious | -0.033* | +0.040* | +0.084* | **+0.044*** | AE adds more with RGBI |
| bare soil | -0.014 | +0.049 | +0.102* | +0.053 | AE adds more with RGBI (not clear) |
| building | -0.016* | +0.011 | +0.020* | +0.009* | small |
| impervious | -0.006 | +0.006 | +0.011* | +0.005 | small |
| vineyard | +0.018* | -0.024 | +0.011 | +0.034 | not clear |
| brushwood | -0.008 | +0.024 | +0.022 | -0.003 | not clear |

- The owner's hypothesis holds for the forest classes: coniferous and deciduous, and herbaceous without
  being clear. There near-infrared already supplies a good part of what the embedding adds.
- It does not hold for the overall score. The embedding's gain on agricultural land, water, pervious
  surfaces and bare soil stays, or grows, with RGBI and makes up for the forest losses.

### Training-diversity sweep (`lc_sweep_addendum2.csv`, `lc_sweep_runs_addendum2.csv`)

Same `official` test set. Training uses nested subsets of 2, 5, 15 or all 56 training domains.

Every sweep run uses exactly **400 training tiles** and the same 1,875 steps, so the number of domains
varies and the data volume does not:
- Domains are shuffled with seed 1000 + draw, and the first d are taken, so for one draw the subsets are nested.
- The first two places go to domains holding at least 200 training tiles.
- Each domain gives floor(400 / d) tiles (the remainder one each to the leading domains), drawn at random with seed 2000 + draw.
- Class weights and input standardisation come from the subset.

Aerial-only and + AlphaEarth have 3 domain draws x 3 seeds = 9 paired runs per row. The "per draw" column
is the gain averaged over seeds within each draw.

| training domains | tiles | aerial only | + AlphaEarth | AE gain, mean ± sd (9 pairs) | AE gain per draw | + Sentinel-2 gain |
|---|---|---|---|---|---|---|
| 2 | 400 | 0.334 ± 0.010 | 0.406 ± 0.013 | **+0.072 ± 0.016, clear** | 0.077 / 0.058 / 0.082 | +0.036 ± 0.014 (3 draws) |
| 5 | 400 | 0.409 ± 0.026 | 0.470 ± 0.040 | **+0.061 ± 0.024, clear** | 0.086 / 0.038 / 0.060 | +0.019 ± 0.009 (3 draws) |
| 15 | 400 | 0.456 ± 0.011 | 0.518 ± 0.012 | **+0.063 ± 0.016, clear** | 0.049 / 0.059 / 0.080 | +0.030 (1 draw) |
| 56 | 400 | 0.492 ± 0.010 | 0.553 ± 0.008 | **+0.062 ± 0.009, clear** | 0.064 / 0.068 / 0.053 | +0.020 (1 draw) |
| 56 | 14,282 (all) | 0.542 ± 0.008 | 0.587 ± 0.002 | +0.045 ± 0.010, clear (3 seeds) | | +0.019 |

**Verdict on "the satellite input helps most when training sites are few": not supported on FLAIR.**
- With the training data fixed at 400 tiles, the AlphaEarth gain is about the same at every number of
  domains: +0.072, +0.061, +0.063 and +0.062.
- The per-draw gains at 2 domains (0.058-0.082) overlap those at 56 (0.053-0.068). The draw-to-draw spread
  at 5 domains (0.038-0.086) is as large as any difference between rows.
- What lowers the gain is more data: +0.062 with 400 tiles against +0.045 with all 14,282, both with 56 domains.
- Sentinel-2's gain is largest with 2 domains (+0.036, draws 0.020-0.048) and about +0.02 elsewhere. That
  hints at the hypothesis but rests on 3 draws.
- The mangrove result (+0.06 to +0.20 IoU with two training regions) is not contradicted. It is
  reproduced at about +0.06 to +0.07 mIoU at every diversity level here, rather than only with few sites.

### Region fold (`lc_region_addendum2.csv`)

`region0` holds out one of five geographic regions: 12 domains, with no neighbouring departement in
training. RGB, core evaluation.

| arm | mIoU | gain over aerial only |
|---|---|---|
| aerial only | 0.493 ± 0.007 | |
| + Sentinel-2 | 0.511 ± 0.010 | +0.018 ± 0.007, clear |
| + AlphaEarth | 0.565 ± 0.006 | **+0.072 ± 0.010, clear** |
| + both | 0.568 ± 0.006 | +0.074 ± 0.013, clear |

Holding out a whole region lowers aerial-only from 0.542 to 0.493, and the AlphaEarth gain rises from
+0.045 to +0.072. This is one fold.

### Year offset, evaluation only (`lc_years_addendum2.csv`, `lc_years_offset_addendum2.csv`, `lc_s2dates_addendum2.csv`; per class `lc_years_classes_addendum2.csv`)

| model, input changed at test | change in mIoU against the flight-year input |
|---|---|
| + AlphaEarth, AlphaEarth of calendar year 2017 … 2025 | -0.006 to +0.005 (mIoU 0.581-0.592) |
| + AlphaEarth, flight year -2 / -1 / +1 / +2 | -0.001 / +0.003 / -0.006 / -0.000 |
| + both, AlphaEarth 2017 … 2025 | -0.005 to +0.002 |
| + Sentinel-2, flight window -2 / -1 / +1 / +2 years | +0.005 / -0.000 / +0.002 / +0.000 |
| + Sentinel-2, off-season window | **-0.066 ± 0.012, clear** |
| + both, Sentinel-2 off-season | -0.018 ± 0.003, clear |

- Some of the year changes pass the "clear" rule, because one model compared with itself has little
  seed noise. None reaches 0.01.
- **On FLAIR the AlphaEarth year barely matters.** The embedding is used as a near-constant
  description of the place. Sentinel-2 depends on the season, not the year.

### Compared with published FLAIR fusion (re-read; see Prior work)

| source | added input | gain (mIoU points) |
|---|---|---|
| FLAIR-HUB | Sentinel-2 | +0.6 |
| U-T&T | Sentinel-2 | +0.2 to +1.7 |
| PinMix | AlphaEarth | +0.06 to +1.84 |
| this package, RGB | AlphaEarth | +4.5 |
| this package, RGBI | AlphaEarth | +4.3 |
| this package, RGB | Sentinel-2 | +1.9 |
| this package, RGBI | Sentinel-2 | +0.9 |

The published models all use RGBI. **Near-infrared does not explain the size of our AlphaEarth gain**,
because the gain stays at +4.3 with RGBI. Likely reasons, none tested separately:
- **A weaker image model.** We use a ResNet18 U-Net with a short schedule (1,875 steps), against Swin-B
  UPerNet or frozen DINOv3. Our RGBI aerial-only 0.559 on 11 classes is below FLAIR-HUB's 0.641 on 15,
  though the two numbers are not directly comparable.
- **Less training data.** We train on 14,282 tiles from 166 ROIs. The sweep shows the gain growing as
  training data shrinks.
- **Injection design.** WP9's bottleneck injection of a 10 m map at the stride-32 cells is not PinMix's
  coordinate read-out of frozen features, nor U-T&T's time-series branch.
- **Sentinel-2 input.** Ours is a single L1C composite; the published work uses a time series. A larger
  Sentinel-2 gain would be expected from theirs, not a smaller one.
- **Test set.** Ours is a 4,323-tile sample of the 16 test departements, not FLAIR-HUB's full 50,700 patches.

### Limits

- **Region folds:** only `region0` was run, out of five.
- **Sentinel-2 sweep arm:** has three draws only for 2 and 5 domains.
- **`within` split:** not run.
- **Classes:** only the coarse 11-class list was used.
- **Image model:** ResNet18 only.
- **Evaluation path:** RGBI + AlphaEarth seeds 1-2 and RGBI + Sentinel-2 used the core evaluation (base,
  missing, shuffled); only seed 0 has the year variants.
- **Unchanged evaluation numbers:** the memory fixes do not change a single input value. Tiles and rasters
  are the same arrays, read differently. No earlier run was repeated to show this.

### GPU time

**5.70 GPU-hours for the 132 finished runs** (`lc_gpu_addendum2.csv`, from each run's wall time):

| runs | count | GPU-hours |
|---|---|---|
| official | 15 | 0.75 |
| RGBI | 9 | 0.40 |
| sweep | 96 | 4.02 |
| region0 | 12 | 0.53 |

Add about 0.1 h not in any run file: the run killed by the memory guard and three smoke tests. The total
is about 5.8 of the 8-hour budget. A run took 2.4-4.5 minutes.

## Ranked datasets

Requirements: pixel labels with several classes, georeferencing good enough for a 10 m grid,
capture year in or near 2017-2025, GSD 0.3 m or finer, several separate sites, free download with
a licence that allows research and publication. "V" = verified by this package (file read or
official page opened, see `SEARCH_LOG.md`); everything else comes from the official pages as
logged and was not checked against the data.

| rank | dataset | classes | GSD | sites | years | georeferencing | size | licence | verdict |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **FLAIR-HUB** (IGN), [HF IGNF/FLAIR-HUB](https://huggingface.co/datasets/IGNF/FLAIR-HUB) | 19 COSIA codes, 15 in the official benchmark (V, labels read) | 0.2 m (V) | 74 domains = 70 departements, 4 flown twice; 2,822 ROIs (dataset card); 241,100 patches (V, metadata) | aerial 2017 (100 patches), 2018-2022 (V, metadata dates) | GeoTIFF, EPSG:2154, every patch checked against the metadata bounds (V) | 726 GB total; RGBI 241 GB; labels 1.8 GB (V) | Licence Ouverte / Etalab 2.0, [text](https://github.com/etalab/licence-ouverte/blob/master/open-licence.md) | **usable, prepared** |
| 2 | FLAIR #1/#2, [HF IGNF/FLAIR-1-2](https://huggingface.co/datasets/IGNF/FLAIR-1-2) | same labels | 0.2 m | 55 domains, subset of FLAIR-HUB | 2018-2021 (V, metadata JSON) | EPSG:2154 centroids in metadata (V) | 121 GB (V) | Etalab 2.0 | usable, but contained in FLAIR-HUB; not prepared separately |
| 3 | Serbia UAV land cover, [Zenodo 14062530](https://zenodo.org/records/14062530) | 9 | 0.043 m (V, one site) | 27 sites, ~7 ha each (V: Zlot 326 x 217 m) | 2017-2018 | GeoTIFF, UTM 34N (V, .prj and one orthomosaic) | 9.2 GB (V) | **none stated** on the processed record (V, Zenodo API); the raw-image record 14169485 is CC BY 4.0 | marginal: labels are sparse OBIA segments, median 0.30 ha per site for training (V, `results/serbia_labels.csv`); a site is ~700 Sentinel-2 pixels; licence unresolved |
| 4 | LandCover.ai | 4 + background | 0.25 / 0.5 m | 41 orthophotos, Poland | 2015-2018 | GeoTIFF EPSG:2180 | not checked | CC BY-NC-SA 4.0 | marginal: 4 classes, mostly before the embedding's 2017 start |
| 5 | OpenEarthMap | 8 | 0.25-0.5 m | 97 regions, 44 countries | mixed, not stated | not stated | 9.1 GB | CC BY 4.0 + per-source NC terms | marginal: most of it coarser than 0.3 m, georeferencing unverified |
| 6 | OAM-TCD (Restor) | tree / canopy | 0.1 m | global, 5,072 tiles | per tile via OAM metadata | GeoTIFF EPSG:3395 | 3.6 GB | CC BY 4.0 (+ NC subsets) | marginal: two classes only; good for a 0.1 m tree-cover follow-up |
| 7 | NYC land cover 2017 / 2021 | 8 | 0.15 m | one city | 2016-2022 | COG | 4.9 GB | 2021: CC BY-NC-SA | out: one site, labels are a LiDAR/OBIA product |
| - | DroneDeploy Segmentation Benchmark | 6 | 0.1 m | ~55 scenes, US (not stated officially) | not stated | **unknown** | 9 GB | **none** | **out: download dead** (Dropbox "File Deleted" / error, V), no licence, no mirror on Hugging Face (V) |
| - | build your own: SWISSIMAGE 10 cm + swissTLM3D land cover | from vectors | 0.1 m | all Switzerland | 2017-2025 | COG EPSG:2056 | 2.4 TB national | swisstopo OGD (free, attribution) | possible 0.1 m route; labels would be rasterised topographic polygons, not photo-interpretation |
| - | build your own: Netherlands 7.5 cm orthophoto + BGT | from vectors | 0.075 m | whole country | 2021- | yes | large | CC BY 4.0 + CC0 | as above |

**Out, no georeferencing shipped** (do not re-check): FloodNet, RescueNet, UAVid, VDD, UDD, Semantic
Drone Dataset (TU Graz), Agriculture-Vision (field-relative positions only), LoveDA, Hi-UCD, DLR
SkyScapes (GPS on request), MESSI (per-image poses, not orthomosaics).
**Out for other reasons:** ISPRS Potsdam and Vaihingen (one city each, capture year not stated;
Vaihingen is usually given as 2008), Open Cities AI and Inria (buildings only), DFC2018 Houston
(one site), GeoNRW (1 m), WeedMap (crop/weed, two fields), NEON tree crowns, ReforesTree,
MillionTrees (boxes or one class), TreeSatAI (patch classification), Quebec trees (one forest),
CRASAR-U-DROIDs (buildings), Urban Garden (one city, garden-scale classes).
**Not checked:** Danish and Estonian national orthophotos, OpenEarth-OVS44, SemanticSeg4EO,
MDAS, DLRSD, andrematte/dam-segmentation, Zenodo 20332029.

**Nothing found at 0.1 m or finer passes all six requirements.** The finest usable dataset is
FLAIR-HUB at 0.2 m.

## Prior work on these datasets (read before writing the paper)

A sub-agent searched arXiv, OpenAlex (711 works citing the AlphaEarth paper, keyword-filtered),
Semantic Scholar (partly rate-limited), GitHub and the web (log in `SEARCH_LOG.md`). It read the
papers marked "full" through a fetch tool, often only the first 100,000 characters; "abstract" means
abstract only. For the addendum I re-read PinMix, FLAIR #2, FLAIR-HUB, Zhou et al. and Ma et al.
myself (marked "re-read", SEARCH_LOG #26-32) and corrected the entries below; the others were not
re-read. **FLAIR is not virgin ground for this question:**

- **PinMix** (Jia, Marsocci, Vergauwen, Nascetti, arXiv 2612.13028, 8 Dec 2026; **re-read**). Fuses
  AlphaEarth with frozen DINOv3 features of the image, including **m-FLAIR-2** (the FLAIR-2 subset of
  GEO-Bench-2, 0.2 m aerial, "official domain-based splits", 4,049 / 1,022 / 3,022 tiles, 13 classes;
  AlphaEarth year not stated). Table 1, mIoU over 3 seeds: AlphaEarth only 32.71, DINOv3 only 53.38,
  concatenation 53.44, late fusion 53.98, gated 54.25, CMX 54.92, **PinMix 55.22**: +0.06
  (concatenation) to +1.84 (PinMix) from AlphaEarth. (Checked again on 19 Dec against Table 1 of
  arXiv 2612.13028v1, the only version: the +0.06 for concatenation stands, 53.44 against 53.38. A
  figure of +1.5 points for plain concatenation was suggested as the correction; it does not follow from
  Table 1. It would match concatenation *without* the RGB input (appendix Table S3, 54.90 as read by a
  fetch tool's summary, not verbatim) against DINOv3 only (53.38), a different setting. Table S3 could not
  be read verbatim, so that reading is unverified and the sentence is left at +0.06.) (The survey said there was no PinMix number on
  m-FLAIR-2; there is.) This is the closest predecessor: same embedding, same dataset, held-out domains. It differs from WP9 in
  using a frozen foundation backbone and a coordinate read-out instead of a trained U-Net with
  bottleneck injection, and in having no drone data.
- **FLAIR #2 / U-T&T** (Garioud et al., arXiv 2305.14467 and NeurIPS 2023 D&B 2310.13336; **re-read**
  2310.13336). Sentinel-2 time series in a second branch fused with an aerial U-Net, 10 held-out
  departements, 5 runs (Table 3): U-Net 54.7 against U-T&T 54.9 (+0.2) without extras; 55.2 against
  56.9 (+1.7) with their filtering, monthly averaging, metadata and augmentation. Largest class gains
  (Table 4, best runs, 54.7 against 58.6): bare soil +12.9, coniferous +6.6, pervious +4.7, vineyard
  +4.5; herbaceous and agricultural +0.7. The 2023
  challenge winner (Straka & Gruber, WACVW 2024) built on U-T&T and reached 0.641; no clean
  aerial-only ablation.
- **FLAIR-HUB paper** (arXiv 2506.07080 v2; **re-read**). Table X, UPerFuse (Swin-B + UPerNet),
  RGBI aerial, test domains held out domain-wise: aerial only 64.1 mIoU, aerial + Sentinel-2 time
  series 64.7, aerial + S1 + S2 64.9, Sentinel-2 alone 34.2, best (nearly all modalities) 65.8.
- **LF-DLM** (Dimitrovski et al., arXiv 2410.00469; full): late fusion with Sentinel-2 on FLAIR #2,
  62.81 to 63.10 (+0.3).
- **Robinson et al., CVPR 2019** (full): Landsat concatenated to 1 m NAIP in a U-Net, tested on
  held-out regions, +9.5 to +25.0 Jaccard. The conceptual predecessor of "coarse satellite context
  helps a sub-metre model in a new region".
- **Zhou et al., arXiv 2611.08095** (Nov 2026; **re-read**): 0.1 m Swiss aerial + AlphaEarth
  (RGB-anchored gated fusion, not late fusion as the survey said) for tree-species basal-area shares
  at 30 m, 10 km spatial blocks in 5 folds: R2 0.485 ± 0.038 with AlphaEarth, 0.464 ± 0.070 without
  (+0.02, inside the fold-to-fold sd, as the authors say).
- **Ma et al., "Earth Embeddings in Environmental Remote Sensing", arXiv 2611.13612** (Nov 2026;
  **re-read** from the PDF, section 4.2): AlphaEarth resampled to the 0.6 m NAIP grid and
  concatenated to its four bands in a U-Net for tree crowns **did not help** (F1 0.74 to 0.72); train
  and test crowns split "with similar distributions", not geographically. A negative result to cite.
- AlphaEarth with 2-4 m satellite imagery: SSDM (arXiv 2604.19591; +10.9 to +12.7 mIoU, not
  geographic splits) and SAGE-Net (Remote Sensing 18:3540; random and blocked splits). Sentinel-2
  with 0.9 m Jilin-1 for burn severity (Fire 9:570; abstract): gains mainly across fires. Sentinel-2
  with UAV at one mining site, UAV degraded to 2 m (Appl. Sci. 16:12018). OmniSat, AnySat
  (FLAIR as a benchmark) and LandCover.ai + Sentinel-2 in DeepLabV3+ (arXiv 2503.22909) are background.
- The AlphaEarth paper (arXiv 2507.22291) evaluates only sparse point labels; no dense segmentation
  and no aerial or drone imagery.

**Not found:** AlphaEarth (or any 10 m embedding) fused with drone imagery; injection at a U-Net's
stride-32 map compared with other injection points; a within-site against held-out-site comparison
at drone resolution. On FLAIR, the published gains from Sentinel-2 or AlphaEarth on held-out
departements are small (+0.06 to +1.84 mIoU). A FLAIR experiment would therefore test whether WP9's
held-out-site gain (+0.06 to +0.20 IoU at 0.1 m) survives in a setting where the training set already
spans about 50 departements. It is not a first.

## FLAIR-HUB: what was prepared

**How (no full download).** FLAIR-HUB stores each departement's aerial imagery as one 2-14 GB zip.
`pubdrone/hf.py` reads single members out of those zips with HTTP range requests, so only the
patches needed are transferred: 18.5 GB for 18,675 patches, in 30 minutes with 6 threads.
Metadata (patch geometry, ROI, flight date, label counts, official split) came the same way, as
27 MB out of a 2.1 GB archive. Label zips (20-60 MB per departement) were downloaded whole. No
archive was extracted to its own paths, and no code from the dataset was run.

**What was drawn** (`flair_index.py`, seed 0): 3 ROIs per domain among ROIs of at least 50
patches, and at most 100 patches per ROI. One ROI is a contiguous block of about 1 km² and is one
WP9 "chunk"; the domain (departement + flight year) is the WP9 "site". Two domains have no ROI of
50 patches and are missing: D033-2018 (D033 is still covered by its 2021 flight) and D054057-2018
(Meurthe-et-Moselle / Moselle, 123 small ROIs). Lowering `min_roi_patches` would bring it in.

**Result** (`results/flair_prepared.csv`, `results/disk.csv`):

| | |
|---|---|
| domains / departements / ROIs (chunks) | 72 / 69 / 214 |
| tiles (512 px at 0.2 m, 102 m) | 18,605; 70 patches dropped as under 10% labelled |
| official split of the ROIs (FLAIR-HUB) | 122 train, 44 validation, 48 test (`selection.json`) |
| flight years of the prepared domains | 2017: 1 (D080-2017, one ROI), 2018: 3, 2019: 16, 2020: 25, 2021: 25, 2022: 2 |
| class shares of labelled pixels | deciduous 18.3%, herbaceous 16.6%, agricultural 14.6%, impervious 9.8%, building 6.6%, water 6.0%, brushwood 5.8%, pervious 5.6%, coniferous 5.5%, bare soil 4.2%, vineyard 3.2%, plowed 2.7%, snow 0.9%, greenhouse 0.17%, pool 0.03% |
| disk | tiles 24.4 GB, 10 m rasters 1.5 GB, 1.6 m aggregates 0.5 GB, raw metadata and label zips 2.1 GB, Serbia label shapefiles 0.4 GB; 28.9 GB in all |

**Files, per chunk, under `data_dir`** (format of WP9 `fusion/tiles.py --hand`, read by WP9's
`data.py` unchanged; a copy is in `pubdrone/wp9_data.py`):
`tiles8/<chunk>/images.npy` (uint8 [N,3,512,512] RGB), `labels.npy` (class 0-14, 255 ignored),
`cls.npy` (raw COSIA code), `pos.npy`, `meta.json` (site, crs, res 0.2, ROI corner, `tile_class_px`);
`ee/<chunk>_ae<year>.npz` for 2017-2025 and `ee/<chunk>_s2_<tag>.npz` for the flight year ±1, ±2
(within 2017-2025) and `off`; `chunks8.json`, `sites.json`, `splits.json`. The NIR band and the
elevation model are not used, so the aerial input is RGB, as in WP9. NIR is kept only in the
1.6 m aggregates.

**At 0.2 m, a WP9 stride-32 cell is 6.4 m**, so a 448 px training crop covers 90 m and its satellite
map 14 x 14 cells over about 9 x 9 Sentinel-2 pixels. In WP9 at 0.1 m that was 3.2 m and about
5 x 5 pixels. The code needs no change (`cell_index` uses the chunk's resolution). The test
`test_wp9_dataset_reads_prepared_tiles` checks the geometry on synthetic data.

## Proposed splits and class lists

`python -m pubdrone.splits` writes `splits.json` (WP9's `splits8` form: chunk names) and
`results/flair_splits.csv`. A departement flown in two years is always held out whole.

| split | what is held out | test chunks / tiles | train chunks / tiles | test departements |
|---|---|---|---|---|
| `official` | FLAIR-HUB's 16 benchmark test departements; comparable to the dataset paper's LC-A / LC-D rows | 48 / 4,323 | 166 / 14,282 | 16 |
| `region0`..`region4` | one of five geographic regions (k-means on departement centroids, seed 0; `results/flair_regions.csv`), so no neighbouring departement of the region trains | 24-57 / 2,148-4,925 | 157-190 / 13,680-16,457 | 7-18 |
| `within` | one ROI per domain, the domain's other ROIs train (WP9's "chunks held out within site") | 71 / 6,257 | 143 / 12,348 | 69 (shared with training) |

In `within`, every test ROI is at least 512 m from the nearest training ROI of its domain (median
28.7 km). WP9 required 100 m.

**Recommendation:** run `official` first. It is the one with published baselines. Then run the five
region folds as the main held-out-site result, and `within` as the within-site contrast. That
mirrors WP9's site-held-out against chunks-held-out comparison.

**Classes.** `labels.npy` holds the official FLAIR-HUB benchmark list, 15 classes (`config.yaml`
`classes`): building, greenhouse, swimming pool, impervious surface, pervious surface, bare soil,
water, snow, herbaceous vegetation, agricultural land, plowed land, vineyard, deciduous, coniferous,
brushwood. COSIA 15-18 (clear cut, ligneous, mixed, undefined) are ignored (255), as in the
benchmark. `cls.npy` keeps the raw code. `train_lc.py --classes coarse` maps these on the fly to 11
classes: greenhouse and pool into building, plowed into agricultural, snow ignored. Use coarse for
the paper's main table: snow, greenhouse and pool are under 0.2% of pixels (see "What was
prepared"), and the official list for comparison with published numbers.

## Earth Engine

Project `intricate-web-334523`. The client warns on every call that the project "has exceeded its
noncommercial compute quota and is now in restricted mode". Every request still succeeded: no
retry was needed and no quota error was raised (`results/ee_fetch.csv`, from the per-request log).

| input | requests | median s | p90 s | MB written | wall time |
|---|---|---|---|---|---|
| AlphaEarth, 2017-2025, 214 ROIs | 1,926 | 0.95 | 1.72 | 1,303 | in the runs below |
| Sentinel-2 L1C composite (flight window in 5 years, plus off-season) | 1,273 | 2.14 | 4.73 | 181 | in the runs below |

- Flight year only (one AlphaEarth and one Sentinel-2 raster per ROI, what a run without date
  controls needs): 422 requests in 302 s with 3 workers. Plus 6 from the first feasibility test.
- Everything (date controls included): 2,771 more requests in 1,664 s. The full pull is 28 minutes.
- One ROI (~1.2 km² with the 60 m margin) is ~13,000 10 m pixels: about 0.7 MB of embedding
  (float16, compressed) per year.
- Sentinel-2 settings are WP9's: `COPERNICUS/S2_HARMONIZED` top-of-atmosphere, Cloud Score+
  `cs_cdf >= 0.6`, median over the flight month ±1. The flight month is the departement's most
  common aerial date from the FLAIR-HUB metadata (`sites.json`). Surface reflectance
  (`S2_SR_HARMONIZED`) covers France from 2018 at least; L1C was kept only so that the inputs
  match WP9.
- FLAIR-HUB ships its own Sentinel-2 time series (38.6 GB), not used here. Our composite matches
  WP9; theirs would allow a time-series branch like U-T&T.

## Registration

**Per patch (`flair_tiles.py`):** every one of the 18,675 patches read had CRS EPSG:2154, 0.2 m
pixels, no rotation, an origin equal to the dataset's metadata bounds, and a label grid equal to
the image grid. No patch was dropped for a georeferencing reason; 70 were dropped as under 10%
labelled.

**Against the satellite grids (`align.py`, `results/flair_registration.csv`)**, one ROI per
domain, 72 ROIs. The aerial NDVI was moved on a 2 m grid within ±20 m and averaged into native UTM
10 m pixels. It was compared with Sentinel-2 NDVI (R² of a line) and with the embedding (R² of a
64-band least-squares fit). + = the aerial image fits best moved east / north.

| input | median best offset | quartiles | share within 10 m | mean (dx, dy) | median R² at best | median R² lost 10 m away |
|---|---|---|---|---|---|---|
| Sentinel-2 NDVI | 4.0 m | 2.0-4.5 m | 97% (70 of 72) | (+3.2, -1.2) m | 0.79 | 0.099 |
| AlphaEarth | 2.8 m | 2.0-2.8 m | 99% (71 of 72) | (+1.6, -0.8) m | 0.81 | 0.021 |

- The two estimates agree to within a pixel. The aerial patches sit on the satellite grids to
  within about half a pixel, better than WP9's drone chunks (Jamaica about 2 m; La Paz half a pixel;
  Puerto San Carlos one pixel).
- The exceptions are poorly determined, not misplaced. D018-2020_AA-S1-5 has a Sentinel-2 fit of
  R² 0.06 (flat NDVI), so its (20, 16) m is meaningless; the embedding puts it at (4, -20) m.
  D085 and D005 have Sentinel-2 R² of 0.45-0.52.
- As in WP9, the embedding's fit is flat near its peak (0.02 R² lost 10 m away). Its offsets
  resolve a few metres at best.
- **Grid placement on our side** (`fetch_ee.py`). The 10 m rasters are on Lambert-93 grids with a
  node on the native UTM node at each ROI centre. EE resamples by nearest neighbour. In UTM 31 (45 of
  70 departements, around 3°E) the two grids are nearly parallel, and the requested cell centres lie
  under 1 m from the native pixel centres. In UTM 30 and 32 they rotate apart: 3.9 m mean, 7.1 m
  maximum (`results/ee_fetch.csv`). That is under the one-pixel shift that cost WP9's models less
  than 0.01 IoU.
- **Visual check:** `python -m pubdrone.overlay` draws the aerial mosaic with the 10 m grid beside
  the Sentinel-2 composite and the embedding's first three principal components. I looked at four
  ROIs (D004, D029, D061, D091). Roads, a running track and the coastline line up. These figures
  are imagery and are not committed.

## GPU estimate for the WP9 arm set

`results/gpu_estimate.csv` (`pubdrone/gpu_estimate.py`). Per split: 4 arms (aerial only,
+ Sentinel-2, + AlphaEarth, + both) x 3 seeds, plus "both, shuffled in training" x 3 seeds = 15
runs. The missing-input (`mean`), shuffled-input, shift and date controls are evaluation variants
of those runs (32 variants for the "both" arm), as in WP9's `train8.py`.

| split | test tiles | minutes per run | GPU-hours (15 runs) |
|---|---|---|---|
| official | 4,323 | 5.1 | 1.3 |
| region0-4 | 2,148-4,925 | 3.9-5.4 | 1.0-1.4 each, 6.0 together |
| within | 6,257 | 6.1 | 1.5 |
| **all 7 splits** | | | **8.8 (105 runs)** |

- Basis: training = the median of WP9's 36 8-class runs (143 s for 5 x 6,000 crops; same model,
  crop, batch, loader). Evaluation = 14 ms per test item to build the tile and all 32 satellite
  maps, measured here on CPU over 60 prepared tiles, divided by 4 loader workers, plus WP9's
  measured forward times. Start-up = 24 s to load all rasters (measured).
- This assumes the WP9 machine (RTX 5090) and that loading 0.2 m tiles costs what 0.1 m tiles did
  (same pixel count). Allow 1.5x for queueing and W&B: about **13 GPU-hours for everything** or
  **2 hours for the official split alone**.
- Not included: SegFormer runs, the FiLM / early designs, and longer schedules. With 14,000-16,000
  training tiles in 50+ departements, 5 x 6,000 crops is under two passes over the data. WP9's
  schedule check found 5 epochs enough at 0.1 m, but that was not tested here.

## Needs the coordinator's decision

1. **Whether FLAIR is worth GPU time given PinMix and FLAIR #2.** It is the only dataset that
   qualifies, and it fits the paper's "broader than mangroves" aim. But the gain from Sentinel-2 or
   AlphaEarth on FLAIR's held-out departements is already published as small. Our contribution would
   be the WP9 design (stride-32 injection, controls, within- against held-out-site) on 69
   departements. A small or null gain is a likely and still reportable outcome. Suggested: run the
   official split first (2 GPU-hours) and decide on the region folds from that.
2. **The resolution caveat.** FLAIR is 0.2 m aerial, not drone and not 0.1 m. The paper title says
   "drone imagery". Either broaden it to "aerial and drone" or treat FLAIR as a robustness check.
3. **A 0.1 m second dataset needs a build, not a download.** Candidates: SWISSIMAGE 10 cm with
   swissTLM3D land cover (2017-2025, open, all of Switzerland), or Dutch 7.5 cm with BGT. Either is
   a new work package: vector-to-raster labels, much larger downloads, label quality not checked.
4. **Serbia UAV (0.04 m, 27 sites).** Usable only for a sparse-label test, and its processed record
   carries no licence. Contacting the authors is not allowed here, so it stays out unless the
   coordinator accepts the raw record's CC BY 4.0 as covering it.
5. **Class list.** Proposed: coarse 11 classes for the main table, official 15 for comparison with
   the dataset paper.
6. **Sentinel-2 product.** WP9's L1C composite was kept for comparability. L2A, or FLAIR-HUB's own
   time series, is the natural choice for a France-only study.

## What was searched and what was not

- **Searched** (all in `SEARCH_LOG.md`): every dataset named in the brief; TorchGeo's dataset list
  (first part of the page only); Hugging Face, Zenodo and web searches for UAV/aerial orthomosaic
  segmentation datasets with georeferencing; national open orthophoto + vector sources (Switzerland,
  Netherlands; Bavaria and NRW from search snippets only); prior fusion work through 24 web
  searches, 16 arXiv API queries, OpenAlex (citations of the AlphaEarth paper, six topic searches),
  Semantic Scholar (partly blocked by rate limits) and GitHub repository search.
- **Verified against the data itself:** FLAIR-HUB (metadata for all 241,100 patches; every prepared
  patch's CRS, pixel size and origin; label and image grids), the FLAIR-1-2 metadata JSON, the
  DroneDeploy download links, and the Serbia record (zip listing, all label shapefiles, one
  orthomosaic header). Everything else in the dataset table rests on official pages as logged.
- **Not searched or not opened:** Danish and Estonian national orthophotos, OpenEarth-OVS44,
  SemanticSeg4EO, MDAS, DLRSD, andrematte/dam-segmentation, Zenodo 20332029, the Open Cities
  documentation PDF, papers behind publisher log-ins (Taylor & Francis, Nature full text,
  Preprints.org), the second half of the TorchGeo list, and venues OpenAlex does not index.
  Chinese-language literature was not searched.
- The first agent on this package logged five failed web-tool calls (usage limit) before switching
  to direct fetches; those searches were redone by the sub-agents, not skipped.

## Reproduce

```
cd wp/10_public_drone            # interpreter A:\anaconda3\envs\gee\python.exe; data outside the repo (config.yaml)
python -m pubdrone.flair_index --fetch   # metadata by range requests; selection.json, sites.json, flair_hub_domains.csv
python -m pubdrone.flair_tiles           # 214 ROIs -> tiles8/, agg/, chunks8.json (range reads, ~35 min, ~20 GB)
python -m pubdrone.splits                # splits.json, flair_splits.csv, flair_regions.csv
python -m pubdrone.fetch_ee              # flight-year AlphaEarth + Sentinel-2 per chunk
python -m pubdrone.fetch_ee --controls   # AlphaEarth 2017-2025, Sentinel-2 +-1, +-2 years and off-season
python -m pubdrone.align                 # flair_registration.csv
python -m pubdrone.serbia_check --fetch --ortho Zlot   # serbia_labels.csv, serbia_ortho.csv
python -m pubdrone.summary               # flair_prepared.csv, ee_fetch.csv, disk.csv
python -m pubdrone.gpu_estimate          # gpu_estimate.csv
pytest wp/10_public_drone/tests          # synthetic data only
python -m pubdrone.flair_nir             # NIR band of the prepared tiles (range reads, ~47 min, 19.6 GB read)
python -m pubdrone.queue_lc              # addendum training queue (GPU; budget guard --budget-h)
python -m pubdrone.analyse_lc --tag addendum1   # results/lc_*_addendum1.csv
python -m pubdrone.queue_lc --only F1 F2 F1d F3 --budget-h 6   # round 3: fusion points and input dropout (GPU)
python -m pubdrone.queue_lc --only F4 F5 --budget-h 2.5        # round 3 follow-up: seeds 3-4, early + dropout
python -m pubdrone.report_fusion --tag r3b       # results/lc_fusion_*_r3b.csv, lc_fusion_r3b.md (r3: 3-seed snapshot)
python -m pubdrone.report_fusion --tag r3b --gpu    # lc_fusion_gpu_r3b.csv; --seeds, --water: per-seed and water tables
```
