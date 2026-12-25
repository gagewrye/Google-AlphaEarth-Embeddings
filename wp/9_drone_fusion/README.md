# WP9: drone fusion

**Question (Gage):** does a 0.1 m drone mangrove segmenter get better when it is also given coarse
satellite context: Sentinel-2, the AlphaEarth annual embedding (64-d, 10 m), or both?

Branch `wp/9_drone_fusion`, runs of 2026-12-17. Every number below is measured by the scripts in
this folder (commands at the end); tables are in `results/` (`tables.md`, `tables8.md` and the CSVs).
The literature review and the design choice are in `LIT_REVIEW.md`.

## Answer

**Yes for a new site, barely within a site, and with two strings attached.**

1. **Site held out (the case that matters for a new flight area):** with a ResNet18 U-Net,
   adding AlphaEarth raises mangrove IoU by +0.06 (Jamaica), +0.08 (La Paz) and +0.20 (Puerto San
   Carlos), all clear of seed noise. Sentinel-2 gives about half of that (+0.03, +0.05, +0.10).
   Both together is no better than AlphaEarth alone, and that model ignores its Sentinel-2 input.
2. **It is signal, not capacity.** A model trained with the satellite input of a random other
   tile scores the same as drone only (-0.001, -0.001, -0.024). Shuffling the input of a trained
   fused model at test time costs 0.13 to 0.42 IoU.
3. **Chunks held out within a site:** the gain is +0.01 to +0.02 IoU pooled, and Sentinel-2 is as
   good as AlphaEarth or slightly better. The satellite input mostly fixes what a drone model
   gets wrong when it has never seen the region.
4. **String one: it did not carry over to SegFormer as trained here.** The SegFormer-B2 pair with
   Jaccard loss gained +0.02, +0.01, +0.03 (only Jamaica clear), and its shuffle control shows it
   hardly used the embedding (0.00 to 0.07 IoU lost). Neither a higher learning rate for the
   fusion block nor injecting at every decode-head input changed that. See "Headline pair".
5. **String two: a fused model depends on its satellite input.** With the input replaced by its
   training mean, the AlphaEarth model falls below drone only (0.23 against 0.67 at Puerto San
   Carlos). Dropping the input for 30% of training crops mostly repairs that (0.61) at the price
   of part of the gain. And with a single training region the 8-class fused model got *worse* at mangrove on
   an unseen site (Puerto San Carlos, -0.23). See "8 classes" and "What a deliverable needs".
6. **A reviewer's three checks (round three) leave the result standing.** The gain is the same
   at twice the training schedule (+0.055, +0.083, +0.186). Combining the drone-only model with
   a satellite-only map after the fact gets a quarter to 70% of the gain; the fused network is
   0.04 to 0.06 IoU better. A shifted AlphaEarth input loses a smaller share of its gain than
   Sentinel-2 at every site, though not less IoU.
7. **Prior work from the same lab (Hicks et al. 2020) is now a baseline.** Their hybrid tile
   classifier reproduces on our data within a site (+0.02 to +0.23 tile IoU) and only partly on
   a held-out site. Their idea applied per pixel gains +0.011 / +0.086 / +0.144 with AlphaEarth
   on a held-out site against +0.059 / +0.075 / +0.196 for our injection: ours is better by
   0.05 at Jamaica and Puerto San Carlos (every seed), level at La Paz, and better with
   Sentinel-2 in every row; theirs is clearly better only within La Paz (+0.05).
   See "Baseline: the Hicks et al. hybrid CNN".
8. **Cost:** injecting at the stride-32 feature map adds 3.5% multiply-adds and no measurable
   inference time, and keeps all of the gain of stacking 64 full-resolution channels at the
   input, which costs 61% more multiply-adds and 63% more inference time.
9. **On the 8 classes, input dropout is not enough for one model to serve both cases (round
   seven).** Dropout cuts the mean loss with the embedding missing to -0.003 to -0.019 mIoU,
   but it keeps only 49% to 69% of the gain. Mangrove at a new region still drops when the
   embedding is missing, under every design. Ship late fusion without dropout plus a drone-only
   fallback. See "Round seven".

## Setup

- **Drone data.** 73 chunks at 0.1 m with a mangrove mask on the image grid: 62 Jamaica, 7 Puerto
  San Carlos, 4 La Paz. The chunk list, site rule and masks follow ml-mangrove's
  `train_multisite.py` (`mask_chunks`, `site_of`); `fix_masks.py`'s rebuilt masks are used for
  Chunk 10, Chunk 3 0-0, Chunk 12 and Chunk 1 0-2. Label: mangrove canopy / not mangrove /
  unlabelled. Imagery is never resampled.
- **Tiles.** 512 px, no overlap, at least 10% labelled, at most 300 per chunk (fixed random
  subset): 8,512 Jamaica, 1,247 Puerto San Carlos, 342 La Paz. Training uses 448 px crops.
- **Satellite inputs** (Earth Engine, UTM 10 m grid snapped to the native grid, so no resampling):
  - AlphaEarth `GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL`, flight year: 2022 for Jamaica, 2018 for
    both Baja sites. The collection holds 2017 to 2025 at all three sites (checked).
  - Sentinel-2 L1C top-of-atmosphere (`COPERNICUS/S2_HARMONIZED`; surface reflectance does not
    exist for Baja in mid 2018), Cloud Score+ `cs_cdf >= 0.6`, median over the flight month +- 1:
    Feb-Apr 2022 (Jamaica), Jun-Aug 2018 (La Paz), Apr-Jun 2018 (Puerto San Carlos). Bands B2,
    B3, B4, B5, B6, B7, B8, B8A, B11, B12, plus NDVI, NDWI and MNDWI: 13 channels. Median 14 to 31
    clear observations per pixel; no empty pixels.
- **Model.** ResNet18 encoder (ImageNet) with a U-Net decoder, 14.3 M parameters. The satellite
  map is sampled bilinearly at the encoder's stride-32 cells (3.2 m; a tile gets a 16 x 16 map
  covering about 5 x 5 satellite pixels) and injected at that feature map: 1 x 1 convolution,
  concatenate, 3 x 3 convolution, residual add (`bottleneck`). Compared with FiLM on the same
  feature map from the tile-averaged input (`film`) and with upsampling to 0.1 m and stacking at
  the input (`early`).
- **Training, identical for every arm.** 5 epochs of 6,000 crops, batch 16, AdamW 1e-4 with
  one-cycle schedule, soft Jaccard + BCE loss, flips, 90 degree turns and colour jitter, each
  training site sampled equally. The final epoch is scored; nothing is selected on test data.
  Seeds 0, 1, 2. Starts from ImageNet weights (not the drone project's FloodNet pretrain).
- **Splits.**
  - `loso_<site>`: every chunk of the site held out, the other two sites train.
  - `within`: whole spatial clusters held out of all three sites at once, each at least 100 m
    from any training chunk. Jamaica: Chunk 12 0-2 to 0-7, 13, 16, 2 2-2, 2 3-1, 2 3-2, 2 4-2.
    La Paz: Chunk 4, Chunk 6. Puerto San Carlos: Chunk 10 0-0, Chunk 13 0-0. The other 57 chunks train.
- **Scoring.** Whole 512 px tiles at 0.1 m: all tiles of the Baja chunks, a fixed 50 per chunk
  in Jamaica. Labelled pixels scored: 689 M (Jamaica), 294 M (Puerto San Carlos), 81 M (La Paz).

## Arms by site (mangrove IoU, mean ± sd over seeds; diff = paired difference against drone only)

ResNet18 U-Net, bottleneck fusion. `*` = all three seeds agree in sign and the mean difference
is larger than the seed sd of both arms.

| split | site | drone only | + Sentinel-2 | diff | + AlphaEarth | diff | + both | diff | both, shuffled in training | diff |
|---|---|---|---|---|---|---|---|---|---|---|
| site held out | Jamaica | 0.735 ± 0.009 | 0.763 ± 0.008 | +0.028 ± 0.002 * | 0.795 ± 0.005 | +0.059 ± 0.004 * | 0.774 ± 0.022 | +0.038 ± 0.023 * | 0.735 ± 0.004 | -0.001 ± 0.011 |
| site held out | La Paz | 0.764 ± 0.020 | 0.814 ± 0.009 | +0.050 ± 0.028 * | 0.839 ± 0.010 | +0.075 ± 0.014 * | 0.848 ± 0.004 | +0.084 ± 0.020 * | 0.763 ± 0.024 | -0.001 ± 0.044 |
| site held out | Puerto San Carlos | 0.670 ± 0.015 | 0.768 ± 0.021 | +0.099 ± 0.033 * | 0.866 ± 0.021 | +0.196 ± 0.020 * | 0.873 ± 0.011 | +0.203 ± 0.026 * | 0.645 ± 0.072 | -0.024 ± 0.088 |
| chunks held out | Jamaica | 0.728 ± 0.009 | 0.749 ± 0.006 | +0.021 ± 0.016 * | 0.735 ± 0.002 | +0.007 ± 0.007 | 0.738 ± 0.003 | +0.010 ± 0.012 * | 0.733 ± 0.011 | +0.005 ± 0.015 |
| chunks held out | La Paz | 0.709 ± 0.007 | 0.736 ± 0.015 | +0.027 ± 0.010 * | 0.716 ± 0.014 | +0.007 ± 0.013 | 0.729 ± 0.016 | +0.020 ± 0.016 * | 0.684 ± 0.023 | -0.024 ± 0.021 * |
| chunks held out | Puerto San Carlos | 0.856 ± 0.002 | 0.871 ± 0.006 | +0.015 ± 0.007 * | 0.874 ± 0.010 | +0.018 ± 0.012 * | 0.868 ± 0.017 | +0.013 ± 0.018 | 0.850 ± 0.010 | -0.006 ± 0.011 |
| chunks held out | all three pooled | 0.777 ± 0.003 | 0.797 ± 0.004 | +0.020 ± 0.007 * | 0.789 ± 0.005 | +0.012 ± 0.002 * | 0.790 ± 0.004 | +0.013 ± 0.004 * | 0.775 ± 0.008 | -0.002 ± 0.009 |

- Seed sd of the drone-only model is 0.01 to 0.02 here, not the 0.09 seen earlier at Puerto San
  Carlos with the 8-class multi-site setup. The site-held-out gains are 3 to 13 times that.
- The within-site gains are real by the rule above but small (0.01 to 0.03), and with three seeds
  a difference of 0.01 should not be leaned on.
- Precision, recall and balanced accuracy for every row: `results/tables.md`, `results/arms.csv`.

**No-drone reference** (logistic regression on the 10 m inputs alone, each predicted cell painted
onto its 0.1 m pixels and scored the same way; `results/noref.csv`):

| split | site | Sentinel-2 | AlphaEarth | both |
|---|---|---|---|---|
| site held out | Jamaica | 0.501 | 0.543 | 0.616 |
| site held out | La Paz | 0.641 | 0.697 | 0.598 |
| site held out | Puerto San Carlos | 0.793 | 0.787 | 0.788 |
| chunks held out | pooled | 0.577 | 0.543 | 0.564 |

At Puerto San Carlos the 10 m inputs alone (0.79) beat the drone-only model that has never seen
the site (0.67); the fused model (0.87) beats both. That is the mechanism: the drone model
transfers badly to a new site and the satellite input transfers well.

### Where the gain falls

Site held out, AlphaEarth against drone only (`results/strata.csv`, `class_fp.csv`):

- **Jamaica: precision.** 0.77 to 0.91, recall 0.94 to 0.86. On the hand-labelled chunks the
  share of "other tree" pixels called mangrove falls from 0.60 to 0.26 and of "low vegetation"
  from 0.33 to 0.12. The cost is at edges and in dense stands: IoU of pixels within 1 m of the
  canopy boundary falls by 0.07, interior pixels gain 0.08.
- **Puerto San Carlos: recall.** 0.69 to 0.91 at the same precision (0.96 to 0.95). The drone
  model trained elsewhere misses mangrove here; interior pixels gain 0.21, edge pixels 0.14.
- **La Paz: recall,** 0.81 to 0.88; all strata gain 0.05 to 0.09.
- A 10 m input cannot sharpen an edge, and it does not: where edges improve, it is because whole
  patches were being missed.

## Does the network need to be fused at all? Post hoc fusion

Asked by a reviewer; this is the late-fusion alternative named in the literature review, in its
simplest form. No fused network is trained: the drone-only U-Net's mangrove logit is combined per
0.1 m pixel with the logit of the satellite-only logistic regression for the 10 m cell the pixel
falls in (`fusion/posthoc.py`, `results/posthoc.csv`; site held out, the three drone-only
checkpoints, same test tiles as the fused runs).

- `product`: predict mangrove where logit_drone + logit_satellite > 0 (the product of the two
  odds). Nothing is fitted.
- `fitted`: a logistic regression on the two logits, fitted on pixels of the training sites only.

Mangrove IoU, mean over seeds; in brackets the paired difference against drone only (sd 0.000 to 0.013):

| site | input | drone only | satellite only, same tiles | post hoc, product | post hoc, fitted | fused U-Net (bottleneck) |
|---|---|---|---|---|---|---|
| Jamaica | AlphaEarth | 0.735 | 0.588 | 0.750 (+0.015) | 0.748 (+0.013) | 0.795 (+0.059) |
| La Paz | AlphaEarth | 0.764 | 0.701 | 0.800 (+0.036) | 0.788 (+0.024) | 0.839 (+0.075) |
| Puerto San Carlos | AlphaEarth | 0.670 | 0.785 | 0.809 (+0.140) | 0.711 (+0.041) | 0.866 (+0.196) |
| Jamaica | Sentinel-2 | 0.735 | 0.578 | 0.692 (-0.043) | 0.742 (+0.007) | 0.763 (+0.028) |
| La Paz | Sentinel-2 | 0.764 | 0.643 | 0.769 (+0.005) | 0.770 (+0.006) | 0.814 (+0.050) |
| Puerto San Carlos | Sentinel-2 | 0.670 | 0.790 | 0.790 (+0.121) | 0.706 (+0.036) | 0.768 (+0.099) |

- **Part of the gain needs no fused network.** Multiplying the two models' odds gives +0.015,
  +0.036 and +0.140 with AlphaEarth: a quarter, a half and about 70% of the fused network's gain.
- **The fused network is better than post hoc fusion with AlphaEarth at every site**, by 0.045,
  0.039 and 0.057 IoU, several times the seed sd. With Sentinel-2 it is better at Jamaica and La
  Paz and worse at Puerto San Carlos (0.768 against 0.790), where the satellite-only map alone
  already scores 0.790 and the fused Sentinel-2 network does not reach it.
- **The product rule is not safe by itself:** with Sentinel-2 in Jamaica it is 0.04 *below*
  drone only, because the satellite-only model over-calls mangrove there (precision 0.59) and
  the rule has no way to discount it.
- **The fitted rule is safe and weak.** It never falls below drone only, and gains 0.01 to 0.04.
  Its weights favour the drone model (about 0.9 to 1.0 on the drone logit, 0.13 to 0.28 on the
  satellite logit) because it is fitted where the drone model was trained and is most
  confident; that is exactly the confidence that does not transfer to a new site.
- **Answer:** fusion inside the network is not required to get a benefit, but it is worth 0.04
  to 0.06 IoU over the best simple combination with AlphaEarth, it needs no choice of rule, and
  it costs 3.5% more multiply-adds. Post hoc fusion keeps one advantage: it degrades to exactly
  the drone-only model when the satellite input is missing.

## Is the baseline strong enough? Twice the schedule

Drone only and drone + AlphaEarth (bottleneck) retrained for 10 epochs of 6,000 crops instead of
5, site held out, seeds 0-2 (`python -m fusion.queue long`; rows `...:epochs_10` in `results/arms.csv`).

| site | drone only, 5 epochs | drone only, 10 | + AlphaEarth, 5 | + AlphaEarth, 10 | gain at 5 | gain at 10 |
|---|---|---|---|---|---|---|
| Jamaica | 0.735 ± 0.009 | 0.742 ± 0.004 | 0.795 ± 0.005 | 0.797 ± 0.021 | +0.059 ± 0.004 | +0.055 ± 0.021 |
| La Paz | 0.764 ± 0.020 | 0.751 ± 0.025 | 0.839 ± 0.010 | 0.833 ± 0.016 | +0.075 ± 0.014 | +0.083 ± 0.013 |
| Puerto San Carlos | 0.670 ± 0.015 | 0.686 ± 0.021 | 0.866 ± 0.021 | 0.871 ± 0.002 | +0.196 ± 0.020 | +0.186 ± 0.021 |

- **The gain survives.** Doubling the schedule moves the drone-only model by -0.013 to +0.016
  IoU, inside its seed sd, and the paired gain from AlphaEarth is the same within noise at every
  site (all three seeds positive at each: +0.034 to +0.075, +0.071 to +0.097, +0.161 to +0.202).
- The drone-only model is not undertrained at 5 epochs; its limit on a new site is transfer, not
  optimisation. The 10-epoch fused models still read the embedding (shuffled-input loss 0.28 /
  0.18 / 0.44).

## Baseline: the Hicks et al. hybrid CNN

Hicks, Kastner, Schurgers, Hsu and Aburto (NeurIPS 2020 climate workshop; Hicks's 2023 UCSD
thesis) fused drone and satellite imagery for mangroves before this package did, with data from
the same lab and the same Baja region. `LIT_REVIEW.md` section 2 describes the paper and corrects
this package's earlier claim that no such paper existed. Tables: `results/tables_hicks.md`,
`hicks_tile.csv`, `hicks_controls.csv`, `cost_hicks.csv`; code `fusion/hybrid_tile.py`,
`fusion/tilescore.py`, `fusion/report_hicks.py`, and the `late` mode in `fusion/model.py`.

**What they did** (paper pp. 2-4, thesis pp. 25-26 and 46-48). A tile classifier: 3 cm drone
imagery cut into 85 x 85 px tiles, each the footprint of one 3 m PlanetScope pixel; a pretrained
EfficientNet-b0 on the tile, one dense layer on the pixel's R, G, B, NIR, NDVI and NDWI, the two
concatenated into a dense layer and the output. Tiles with both classes are removed. Mean IoU
over 5-fold cross-validation on the Baja data: hybrid 0.953, drone-only CNN 0.898 (paper Table 1,
p. 4; thesis Table 3, p. 49; both checked, and 0.949 appears in neither).

**Our numbers must not be set beside their 0.953 and 0.898.** Different imagery (0.1 m against
3 cm), a different satellite (free 10 m inputs against commercial 3 m PlanetScope), different
splits (theirs are folds within one region; ours hold out sites or clusters of chunks), and for
most of our tables a different unit (pixels including canopy edges against pure tiles). What can
be compared is their *design* against ours on our data, below.

**Two implementations.**

1. *Faithful tile classifier* (`hybrid_tile.py`). Departures from the paper, all forced:
   - tile = 100 x 100 px at 0.1 m, the footprint of one 10 m pixel, so the 100:1 ratio and "one
     satellite pixel per tile" are kept; tiles are the 5 x 5 grid of our stored 512 px tiles, not
     snapped to the satellite grid, with the satellite vector read at the tile centre;
   - satellite input (a) Sentinel-2, 10 bands + NDVI, NDWI, MNDWI, the nearest thing to theirs,
     and (b) the AlphaEarth embedding; no PlanetScope;
   - EfficientNet-b0 from `google/efficientnet-b0` (ImageNet); dense widths 64 and 128, which
     they do not give; one logit instead of two sigmoid outputs;
   - RMSprop and binary cross-entropy as theirs, but 5 epochs of 24,000 tiles and the final
     epoch scored, where they trained 30 epochs and kept the best;
   - trained on pure tiles only, as theirs; our splits and seeds 0-2, not random 5-fold.
   Scored three ways: `pure` (their rule: tiles at least 90% labelled and at least 98% one
   class), `majority` (every tile at least half labelled, majority class), and `pixel` (the tile
   decision painted onto its 0.1 m pixels). Our U-Nets are rescored at the same granularity by
   majority vote of their pixels in each tile (`tilescore.py`).
2. *Per-pixel adaptation* (`--fusion late`). Their idea inside our U-Net: a dense layer on the
   satellite vector, concatenated with the decoder's last feature map and passed through one
   dense layer to the output (1 x 1 convolutions). This is the "hybrid with a segmentation
   network" that the thesis lists as future work (p. 53). Same backbone, data, loss and schedule
   as our other arms, so it differs from `bottleneck` only in where and how the input enters.

### Does their finding reproduce? Tile IoU under their rule (pure tiles)

Mean of 3 seeds; in brackets the paired difference against the same family's drone-only model;
`*` clear of seed noise. Seed sd is 0.004 to 0.07 for the tile classifiers (sds per row in
`results/tables_hicks.md`).

| split | site | tile CNN, drone only | hybrid + Sentinel-2 | hybrid + AlphaEarth | U-Net, drone only | U-Net + AlphaEarth (bottleneck) |
|---|---|---|---|---|---|---|
| chunks held out | Jamaica | 0.791 | 0.861 (+0.069 *) | 0.840 (+0.049 *) | 0.833 | 0.868 (+0.035 *) |
| chunks held out | La Paz | 0.615 | 0.786 (+0.171 *) | 0.848 (+0.233 *) | 0.756 | 0.788 (+0.032 *) |
| chunks held out | Puerto San Carlos | 0.963 | 0.992 (+0.029 *) | 0.979 (+0.016 *) | 0.991 | 0.994 (+0.003) |
| site held out | Jamaica | 0.774 | 0.738 (-0.036 *) | 0.789 (+0.015) | 0.741 | 0.867 (+0.127 *) |
| site held out | La Paz | 0.786 | 0.925 (+0.139 *) | 0.955 (+0.169 *) | 0.859 | 0.942 (+0.083 *) |
| site held out | Puerto San Carlos | 0.772 | 0.805 (+0.033) | 0.928 (+0.156 *) | 0.746 | 0.957 (+0.211 *) |

- **Within a site: yes, it reproduces.** The hybrid beats the drone-only CNN at all three sites
  with both inputs, by 0.02 to 0.23 tile IoU, every difference clear. This is the setting
  closest to theirs, and the size at Puerto San Carlos (0.96 to 0.99) is like their 0.90 to 0.95.
- **On a held-out site: partly.** With AlphaEarth the hybrid gains 0.16 to 0.17 at the two Baja
  sites and nothing clear in Jamaica. With Sentinel-2, their kind of input, it gains at La Paz,
  not clearly at Puerto San Carlos, and is *worse* than drone only in Jamaica (-0.036).
- **Pure tiles flatter the tile classifiers most.** Scored on every tile by majority label they
  lose 0.03 to 0.20 IoU, and 0.07 to 0.29 painted onto pixels (drone-only tile CNN, site held
  out: 0.77 to 0.79 pure, 0.65 to 0.70 majority, 0.61 to 0.66 pixels). The U-Nets lose -0.01 to
  0.12 and 0.01 to 0.14 the same way: they are not trained to be right only away from edges.

### Their design against ours, at 0.1 m (mangrove pixel IoU, site held out)

Mean ± sd over seeds 0-2; in brackets the paired difference against the drone-only U-Net; `*`
clear of seed noise (rule as above). Post hoc rows have no sd of their own (see "Post hoc fusion").

| site | U-Net drone only | post hoc product, AlphaEarth | tile hybrid + AlphaEarth, painted | U-Net + AlphaEarth, late (their idea per pixel) | U-Net + AlphaEarth, FiLM | U-Net + AlphaEarth, bottleneck |
|---|---|---|---|---|---|---|
| Jamaica | 0.735 ± 0.009 | 0.750 (+0.015) | 0.686 ± 0.019 | 0.746 ± 0.008 (+0.011 *) | 0.779 ± 0.008 (+0.044 *) | 0.795 ± 0.005 (+0.059 *) |
| La Paz | 0.764 ± 0.020 | 0.800 (+0.036) | 0.750 ± 0.009 | 0.850 ± 0.013 (+0.086 *) | 0.820 ± 0.021 (+0.056 *) | 0.839 ± 0.010 (+0.075 *) |
| Puerto San Carlos | 0.670 ± 0.015 | 0.809 (+0.140) | 0.790 ± 0.048 | 0.813 ± 0.032 (+0.144 *) | 0.863 ± 0.001 (+0.193 *) | 0.866 ± 0.021 (+0.196 *) |

**Late against bottleneck, both inputs, both kinds of split** (mean ± sd; `results/arms.csv`).
The last column is the paired difference late minus bottleneck, mean ± sd over the three seeds,
with its range; "clear" when all three seeds agree in sign.

| split | site | drone only | + AlphaEarth, late | + AlphaEarth, bottleneck | late - bottleneck | + Sentinel-2, late | + Sentinel-2, bottleneck | late - bottleneck |
|---|---|---|---|---|---|---|---|---|
| site held out | Jamaica | 0.735 ± 0.009 | 0.746 ± 0.008 | 0.795 ± 0.005 | -0.049 ± 0.009, clear | 0.738 ± 0.013 | 0.763 ± 0.008 | -0.025 ± 0.005, clear |
| site held out | La Paz | 0.764 ± 0.020 | 0.850 ± 0.013 | 0.839 ± 0.010 | +0.011 ± 0.022 | 0.785 ± 0.015 | 0.814 ± 0.009 | -0.029 ± 0.014, clear |
| site held out | Puerto San Carlos | 0.670 ± 0.015 | 0.813 ± 0.032 | 0.866 ± 0.021 | -0.052 ± 0.050, clear | 0.696 ± 0.012 | 0.768 ± 0.021 | -0.072 ± 0.022, clear |
| chunks held out | Jamaica | 0.728 ± 0.009 | 0.744 ± 0.011 | 0.735 ± 0.002 | +0.009 ± 0.011 | 0.731 ± 0.004 | 0.749 ± 0.006 | -0.019 ± 0.008, clear |
| chunks held out | La Paz | 0.709 ± 0.007 | 0.767 ± 0.012 | 0.716 ± 0.014 | +0.051 ± 0.017, clear | 0.723 ± 0.011 | 0.736 ± 0.015 | -0.013 ± 0.015 |
| chunks held out | Puerto San Carlos | 0.856 ± 0.002 | 0.867 ± 0.003 | 0.874 ± 0.010 | -0.006 ± 0.012 | 0.863 ± 0.007 | 0.871 ± 0.006 | -0.008 ± 0.012 |
| chunks held out | all three pooled | 0.777 ± 0.003 | 0.796 ± 0.007 | 0.789 ± 0.005 | +0.007 ± 0.010 | 0.783 ± 0.003 | 0.797 ± 0.004 | -0.014 ± 0.003, clear |

The tile hybrid painted onto pixels, chunks held out: 0.608 ± 0.006 / 0.554 ± 0.022 / 0.781 ±
0.004 with AlphaEarth (drone-only tile CNN 0.573 / 0.430 / 0.747), below every U-Net.

- **Their idea works per pixel too, and the model reads the input** (shuffled-input loss 0.23 /
  0.49 / 0.46 with AlphaEarth). With AlphaEarth, joined at the output, it is clearly the best
  design within La Paz (+0.051 over bottleneck, every seed) and level with bottleneck at La Paz
  held out (+0.011 ± 0.022, inside the noise); it is clearly worse at Jamaica held out (-0.049,
  five times its sd) and at Puerto San Carlos held out (-0.052, every seed, but with sd 0.050).
  With Sentinel-2 it is worse than bottleneck in every row, clearly in five of seven.
- **Injecting at the stride-32 feature map is better overall when the site is new:** mean gain
  +0.110 against +0.080 with AlphaEarth and +0.059 against +0.017 with Sentinel-2. Joined at the
  output the satellite vector acts on each pixel separately; injected deep it can change what
  the decoder does with a whole patch. Within sites the two are level (pooled +0.012 against
  +0.020, both small).
- **A tile classifier cannot compete at 0.1 m.** Painted onto pixels the AlphaEarth hybrid
  scores 0.69 / 0.75 / 0.79, below every fused U-Net and, in Jamaica and La Paz, below the
  drone-only U-Net. That is the cost of one decision per 10 m cell, not of the fusion.
- **Controls** (`hicks_controls.csv`, `missing.csv`). The tile hybrids read their input: a
  shuffled vector costs 0.06 to 0.51 tile IoU. With the vector missing they lose up to 0.32, but
  in Jamaica, site held out, they *gain* on pure tiles (Sentinel-2 +0.063, AlphaEarth +0.011):
  there the satellite vector was hurting. The late U-Net with a missing input scores 0.747 / 0.712 / 0.529 (AlphaEarth, site
  held out) against 0.735 / 0.764 / 0.670 drone only: the same weakness as bottleneck, milder
  (bottleneck: 0.692 / 0.651 / 0.225).

### Cost (`cost_hicks.csv`; per 512 px tile of imagery, batch 16, mixed precision)

| model | parameters | G multiply-adds | inference ms | output |
|---|---|---|---|---|
| U-Net, drone only | 14.33 M | 21.59 | 0.80 | 0.1 m pixels |
| U-Net + AlphaEarth, bottleneck | 17.29 M | 22.35 (+3.5%) | 0.82 | 0.1 m pixels |
| U-Net + AlphaEarth, FiLM | 14.47 M | 21.59 | 0.82 | 0.1 m pixels |
| U-Net + AlphaEarth, late | 14.34 M (+9,264) | 22.91 (+6.1%) | 1.27 (+59%) | 0.1 m pixels |
| EfficientNet-b0 tile classifier, drone only | 4.17 M | 1.82 | 0.71 | one class per 10 m tile |
| hybrid tile classifier + AlphaEarth | 4.18 M (+12,352) | 1.82 | 0.71 | one class per 10 m tile |

- The late design adds almost no parameters but runs its dense layers on every 0.1 m pixel, so
  it is the slowest of our light injections (+59% inference time against +2% for bottleneck).
- The tile classifier needs a twelfth of the multiply-adds of the U-Net for the same area and
  about the same wall time (25 small forward passes per 512 px tile), and its satellite branch
  is nearly free. If a 10 m map of pure stands is the product, it is the cheap option.

### Which design wins, and what was checked

- **On a new site, our bottleneck injection wins.** Against the per-pixel hybrid, with
  AlphaEarth: +0.049 (Jamaica, five times the seed sd of the difference), -0.011 (La Paz, inside
  the noise), +0.052 (Puerto San Carlos, every seed, sd 0.050). Mean gain over drone only +0.110
  against +0.080. With Sentinel-2 the margin is +0.025 to +0.072 at all three sites, every seed.
- **Within a site it is a draw, except La Paz.** Pooled over the held-out clusters the late form
  is +0.007 ± 0.010 ahead with AlphaEarth and 0.014 ± 0.003 behind with Sentinel-2. Within La
  Paz (two training chunks) the late form with AlphaEarth is +0.051 ahead, every seed.
- **Their tile classifier is not a competitor at 0.1 m** (painted onto pixels it is below the
  drone-only U-Net in five of six rows), but it is the setting in which their claim was made,
  and there it reproduces within a site.
- **Verified here:** all 60 planned runs (36 tile classifiers, 24 late U-Nets: 4 splits x 3
  seeds) have result files and W&B runs; `tables_hicks.md`, `hicks_tile.csv`,
  `hicks_controls.csv`, `arms.csv`, `controls.csv`, `summary.csv` and `tables.md` were regenerated
  from the run files by `report_hicks.py` and `report.py` and came out byte-identical to the
  copies the numbers above were taken from; every number in this section was checked against
  those files. The 0.953 / 0.898 figures were checked in both the paper and the thesis.
- **Not re-run for this write-up:** `tilescore.py` (the U-Nets rescored per tile; reads the
  private checkpoints, about half an hour of GPU), `missing.py --only _late_` (also reads
  checkpoints) and `bench_hicks.py` (timings). Their CSVs are
  as the run that produced them left them; their parameter and multiply-add counts follow from
  the code. The tile classifiers' `pixel` scores cover the 500 x 500 px of each tile that the 5 x
  5 grid covers, so the U-Nets' own pixel IoU in `tile_granularity.csv` differs from `arms.csv`
  in the third decimal (for example 0.736 against 0.735).
- **Not done:** their exact data (3 cm, PlanetScope, their folds), their 30-epoch schedule with
  best-epoch selection, any tuning of the tile classifier's dense widths, or a test of the hybrid
  with input dropout.

### What this changes in how our result should be framed

- **Not first.** UAV-satellite fusion for mangroves was shown by the lab that owns this data in
  2020. Our contribution is narrower: segmentation at the drone's resolution (their stated next
  step), free 10 m inputs and an embedding instead of commercial imagery, held-out-site tests,
  and controls that show the gain is signal.
- **Their headline setting is the easy one.** Within a site, on pure tiles, everything scores
  0.79 to 0.99 and the satellite input adds a few points; the same design on a held-out site
  with their kind of input (optical bands) is unreliable (-0.04 to +0.14). The paper's 0.95
  describes that easy setting and should not be read as cross-site skill; ours should not be
  read as contradicting it.
- **Their qualitative reading matches ours.** The thesis attributes the hybrid's gain to water
  and ambiguous textures being fixed by the satellite features (p. 49); our 8-class runs found
  the same thing in numbers (water and mud).
- **The date question.** The thesis says the Baja surveys ran "between May 2018 and July 2019"
  around La Paz and Puerto San Carlos (p. 28); the 2020 paper says July 2018 to March 2020 (p.
  2). May 2018 for Puerto San Carlos and July 2018 for La Paz, our working dates, fit the thesis.

## Controls

**Shuffled input.** In the table above: training with a random tile's input gives no gain, so
the extra parameters are not the reason. At test time, giving a trained model another tile's
input costs (IoU, site held out): AlphaEarth 0.20 / 0.20 / 0.42, Sentinel-2 0.13 / 0.17 / 0.32
(Jamaica / La Paz / Puerto San Carlos). In the "both" model, shuffling only AlphaEarth costs
0.17 / 0.16 / 0.40 and only Sentinel-2 0.05 / 0.01 / 0.02: it leans on the embedding.

**Measured registration** (`fusion/align.py`, `results/registration*.csv`). The drone image,
averaged to 10 m at every offset on a 2 m grid, is regressed on each satellite input; the offset
with the best fit is the estimate. + = the orthomosaic fits best when moved east / north.

| site | best offset, Sentinel-2 (brightness, greenness) | best offset, AlphaEarth | per-chunk spread |
|---|---|---|---|
| Jamaica | (+2, 0) m, (+2, 0) m | (+4, +2) m, (0, 0) m | quartiles within ±4 m, 58 chunks |
| La Paz | (+6, -6) m, (+4, -4) m | (+4, -6) m, (+2, -4) m | 4 chunks, medians +3 to +7 east, -2 to -6 north |
| Puerto San Carlos | (0, -8) m, (-2, -8) m | (+2, -10) m, (+8, -14) m | 7 chunks, north offset quartiles -3 to -24 m |

- Jamaica is registered to within about 2 m. La Paz sits about half a satellite pixel off, and
  Puerto San Carlos about one pixel (drone image north of where it should be), with chunks that
  disagree by more than a pixel. WP3 saw the same at Puerto San Carlos with a whole-pixel test.
- The fit is flat near the peak (R2 falls by 0.01 to 0.09 ten metres away), so these estimates
  are good to a few metres at best. No correction was applied in any run.

**Shift test.** See the next section.

## Gage's hypothesis: AlphaEarth is less sensitive to date and alignment than Sentinel-2

Tested on the trained models without retraining, and on the satellite-only logistic regression
where the input is the whole signal. Full table: `results/sensitivity.csv`.

**Alignment: not supported in absolute IoU; supported as a share of what each input adds.**
Both inputs tolerate a one-pixel shift. AlphaEarth loses as much IoU as Sentinel-2 or more, but a
smaller part of its own gain, at every site and both shift sizes.

IoU lost when the input is read 1 or 2 satellite pixels off (mean of four directions; site held out):

| model | input | Jamaica 1 px / 2 px | La Paz 1 px / 2 px | Puerto San Carlos 1 px / 2 px |
|---|---|---|---|---|
| drone + one input (U-Net) | Sentinel-2 | 0.001 / 0.003 | 0.004 / 0.014 | 0.005 / 0.018 |
| drone + one input (U-Net) | AlphaEarth | 0.001 / 0.005 | 0.003 / 0.009 | 0.008 / 0.028 |
| logistic regression, no drone | Sentinel-2 | 0.015 / 0.040 | 0.032 / 0.090 | 0.024 / 0.071 |
| logistic regression, no drone | AlphaEarth | 0.013 / 0.043 | 0.028 / 0.086 | 0.019 / 0.062 |

- Seed sd of these drops is 0.001 to 0.003, so the differences between inputs are resolvable in
  the fused models, and they go both ways: AlphaEarth loses less at La Paz and more at Puerto San
  Carlos, where it also carries twice the gain. In the satellite-only model the two are within 0.01.
- A one-pixel error costs a fused model under 0.01 IoU and two pixels under 0.03, against gains
  of 0.06 to 0.20. Misregistration of the size measured above is not what limits the result.
- **Sign convention** of the variant `shift:<input>:dx,dy`: for a drone tile at ground position
  P the model is given the satellite raster's values at P + (10 dx, 10 dy) metres, x east and y
  north. "Read east" (dx = +1) means the raster's content has moved 10 m west as seen from the
  tile; it is the correction for an orthomosaic that sits 10 m west of where it should.
- **Per direction** (`fusion/shifts.py`, `results/shift_directions.csv`; IoU lost, mean of 3
  seeds, seed sd 0.000 to 0.007; negative = IoU rises):

  | site | input | 1 px: east / north / south / west | 2 px: east / north / south / west |
  |---|---|---|---|
  | Jamaica | Sentinel-2 | 0.000 / 0.001 / 0.000 / 0.002 | 0.001 / 0.004 / 0.002 / 0.004 |
  | Jamaica | AlphaEarth | 0.000 / 0.001 / 0.002 / 0.002 | 0.002 / 0.005 / 0.006 / 0.006 |
  | La Paz | Sentinel-2 | 0.000 / 0.007 / -0.001 / 0.009 | 0.010 / 0.017 / 0.005 / 0.022 |
  | La Paz | AlphaEarth | 0.010 / 0.000 / 0.003 / -0.003 | 0.022 / 0.005 / 0.009 / -0.001 |
  | Puerto San Carlos | Sentinel-2 | 0.009 / 0.017 / -0.008 / 0.002 | 0.025 / 0.040 / -0.007 / 0.014 |
  | Puerto San Carlos | AlphaEarth | 0.011 / 0.024 / -0.011 / 0.007 | 0.036 / 0.056 / -0.008 / 0.030 |

  The four-direction mean hides a spread: the worst direction costs up to 0.024 IoU at one
  pixel and 0.056 at two (AlphaEarth, Puerto San Carlos, reading north).
- **The direction that raises IoU at Puerto San Carlos is the one that corrects the measured
  offset.** Reading one pixel south raises IoU by 0.011 (AlphaEarth) and 0.008 (Sentinel-2), in
  every seed. The registration estimate above says the Puerto San Carlos orthomosaics fit best
  when moved 8 to 14 m south, that is, their tiles show ground about one pixel south of their
  nominal position, which is what reading south corrects; reading north doubles the error and is
  the worst direction. Two independent measurements agree on a one-pixel north-south error at
  this site, and correcting it would add about 0.01 IoU. At La Paz, where the measured offset is
  about half a pixel (east and south), the directions do not line up as cleanly: Sentinel-2
  barely moves reading east or south (0.000, -0.001), and AlphaEarth improves slightly reading
  west (-0.003).
- **As a share of each input's own gain over drone only** (`results/shift_share.csv`):

  | site | input | gain | 1 px loss | share of gain | 2 px loss | share of gain |
  |---|---|---|---|---|---|---|
  | Jamaica | Sentinel-2 | 0.028 | 0.0008 | 2.8% | 0.0029 | 10.3% |
  | Jamaica | AlphaEarth | 0.059 | 0.0012 | 2.1% | 0.0047 | 8.0% |
  | La Paz | Sentinel-2 | 0.050 | 0.0037 | 7.5% | 0.0136 | 27.2% |
  | La Paz | AlphaEarth | 0.075 | 0.0025 | 3.3% | 0.0087 | 11.6% |
  | Puerto San Carlos | Sentinel-2 | 0.099 | 0.0048 | 4.9% | 0.0180 | 18.3% |
  | Puerto San Carlos | AlphaEarth | 0.196 | 0.0079 | 4.0% | 0.0284 | 14.5% |

  This confirms the reviewer's reading (about 8% against 10%, 12% against 27%, 15% against 18%
  at two pixels). AlphaEarth loses more absolute IoU at Jamaica and Puerto San Carlos and less
  at La Paz, but a smaller share of its gain at all three sites and both shift sizes. The gains
  in the denominators have seed sds of 0.002 to 0.033 (the La Paz Sentinel-2 gain is 0.050 ±
  0.028), so the size of the difference in share is uncertain, most of all at La Paz; its sign
  is the same six times out of six. So: the embedding does not make misregistration cost less
  IoU, it makes it cost less of what the input is worth.
- **Smoothness does not separate them either.** The correlation between a pixel and its
  neighbour 10 / 20 / 30 m away, averaged over channels, is 0.96-0.97 / 0.91-0.93 / 0.85-0.88 for Sentinel-2 and
  0.97 / 0.92-0.94 / 0.85-0.88 for AlphaEarth within chunks (`results/autocorrelation.csv`); the drone
  mangrove fraction at 10 m has 0.91-0.94 / 0.82-0.85 / 0.75-0.78. Both inputs are smoother than the thing they
  help predict, which is why a shift costs little. One measure does favour AlphaEarth: as a
  linear predictor of drone greenness its fit falls by 0.01 to 0.02 R2 ten metres off the best
  offset, where Sentinel-2's falls by 0.05 to 0.09. That did not turn into a smaller IoU loss.

**Date: supported for season, not supported for year.**

IoU lost when the input comes from another date (site held out; negative = better):

| model | input | site | year -2 | year -1 | year +1 | year +2 | off season |
|---|---|---|---|---|---|---|---|
| drone + one input | Sentinel-2 | Jamaica | 0.009 | 0.004 | 0.007 | -0.009 | 0.018 |
| drone + one input | AlphaEarth | Jamaica | -0.006 | -0.006 | -0.010 | 0.011 | n/a |
| drone + one input | Sentinel-2 | La Paz | no data | 0.004 | 0.001 | 0.003 | -0.021 |
| drone + one input | AlphaEarth | La Paz | no data | 0.001 | -0.003 | 0.001 | n/a |
| drone + one input | Sentinel-2 | Puerto San Carlos | no data | 0.004 | 0.005 | 0.017 | -0.065 |
| drone + one input | AlphaEarth | Puerto San Carlos | no data | -0.003 | -0.010 | 0.002 | n/a |
| logistic regression | Sentinel-2 | Jamaica | 0.011 | 0.012 | -0.004 | 0.007 | 0.013 |
| logistic regression | AlphaEarth | Jamaica | 0.014 | 0.043 | -0.041 | -0.037 | n/a |
| logistic regression | Sentinel-2 | La Paz | no data | 0.016 | -0.018 | 0.011 | -0.095 |
| logistic regression | AlphaEarth | La Paz | no data | -0.016 | 0.001 | 0.026 | n/a |
| logistic regression | Sentinel-2 | Puerto San Carlos | no data | 0.015 | -0.001 | 0.009 | 0.037 |
| logistic regression | AlphaEarth | Puerto San Carlos | no data | -0.001 | 0.010 | 0.006 | n/a |

- **"Year -2" for the Baja sites does not exist.** The flights were in 2018 and the embedding
  collection starts in 2017, so there is no 2016 embedding. `train.py` fell back to the
  flight-year raster for that variant; the fallback is flagged in each run file, dropped from
  every table here, and removed from the W&B summaries (`fusion/wandb_clean.py`). Baja has -1,
  +1, +2 (2017, 2019, 2020); Jamaica has all four (2020, 2021, 2023, 2024).
- **Year:** in the fused models a swap of one or two years moves IoU by at most 0.02 for either
  input, with seed sd of 0.002 to 0.02: no difference between inputs can be claimed. In the
  satellite-only model AlphaEarth moves *more* than Sentinel-2 in Jamaica (±0.04 against ±0.01).
- **Season:** the Sentinel-2 composite's window moves IoU by 0.02 to 0.10 in either direction.
  An annual embedding has no window to choose, and in that sense it is the less date-sensitive input.

**Why the off-season Sentinel-2 composite scores higher in Baja** (`fusion/season.py`,
`results/season.csv`). It is a domain-shift effect, not a date-match effect:

| site | window | clear obs (median) | water-like cells (MNDWI > 0) | mangrove NDVI | distance from the training sites' feature means (sd units) |
|---|---|---|---|---|---|
| La Paz | flight, Jun-Aug 2018 | 16 | 0.39 | 0.44 | 0.45 |
| La Paz | off, Jan-Mar 2018 | 13 | 0.46 | 0.52 | 0.39 |
| Puerto San Carlos | flight, Apr-Jun 2018 | 14 | 0.27 | 0.52 | 0.67 |
| Puerto San Carlos | off, Oct-Dec 2018 | 12 | 0.53 | 0.60 | 0.15 |
| Jamaica | flight, Feb-Apr 2022 | 31 | 0.41 | 0.61 | 0.52 |
| Jamaica | off, Aug-Oct 2022 | 26 | 0.48 | 0.63 | 0.66 |

- The models scored here were trained on *other* sites. At Puerto San Carlos the autumn
  composite looks far more like the training sites' composites (0.15 sd away against 0.67) than
  the flight-season one does, so the model reads it better. In Jamaica the off-season composite
  is further from training and scores worse. The ranking of the three sites by this distance
  matches the ranking of the IoU change.
- What differs between the windows: top-of-atmosphere reflectance is not corrected for sun
  angle or atmosphere, so the bright desert and mud around the Baja stands are brighter in the
  high-sun window (non-mangrove SWIR 0.23 against 0.16 at Puerto San Carlos) and mangrove NDVI
  is lower (0.52 against 0.60). The share of water-like cells is also higher in the off-season
  window (0.53 against 0.27), which is consistent with more high-tide scenes or wetter flats in
  the median; we did not pull tide heights, so tide is not separated from sun angle here.
- Cloud is not the reason: both windows have 12 to 16 clear observations per pixel.
- With chunks of the site in training (`within` split) the effect mostly goes away at Puerto San
  Carlos (0.006 worse off-season) and stays at La Paz (0.020 better), which has only two
  training chunks.

## Cost of each design

512 px tile, batch 16, mixed precision, RTX 5090 (`fusion/bench.py`, `results/cost.csv`).
Gain = mean over the three site-held-out splits of the paired IoU difference.

| design | parameters | G multiply-adds per tile | inference ms per tile | inference peak GB | train ms per crop | train peak GB | IoU gain |
|---|---|---|---|---|---|---|---|
| drone only | 14.33 M | 21.59 | 0.84 | 1.72 | 3.07 | 2.75 | |
| + AlphaEarth, bottleneck | 17.29 M (+2.96 M) | 22.35 (+3.5%) | 0.85 | 1.74 | 3.12 | 2.81 | +0.110 |
| + AlphaEarth, FiLM | 14.47 M (+0.14 M) | 21.59 (+0.0%) | 0.85 | 1.79 | 3.12 | 2.82 | +0.098 |
| + AlphaEarth, full channels at input | 14.53 M (+0.20 M) | 34.75 (+61%) | 1.38 (+63%) | 2.58 (+50%) | 3.70 (+20%) | 3.20 | +0.088 |
| + Sentinel-2, bottleneck | 17.28 M | 22.35 (+3.5%) | 0.87 | 1.74 | 3.13 | 2.81 | +0.059 |
| + Sentinel-2, FiLM | 14.46 M | 21.59 (+0.0%) | 0.85 | 1.75 | 3.10 | 2.81 | +0.033 |
| + Sentinel-2, full channels at input | 14.37 M | 24.26 (+12%) | 1.00 (+18%) | 1.78 | 3.21 | 2.89 | +0.056 |
| + both, bottleneck | 17.29 M | 22.35 (+3.5%) | 0.87 | 1.74 | 3.14 | 2.81 | +0.108 |

- **The light injection keeps all of the gain.** For AlphaEarth, bottleneck injection scores
  the same as full channels in Jamaica and La Paz (+0.059 against +0.054, +0.075 against +0.076)
  and higher at Puerto San Carlos (+0.196 against +0.135), for 3.5% more multiply-adds instead
  of 61%. Within sites, full-channel AlphaEarth is the one design with no gain (-0.003 pooled).
- **FiLM is nearly free and keeps most of it** for AlphaEarth (+0.044, +0.056, +0.193): one
  vector per tile already carries most of the signal. For Sentinel-2 FiLM loses the gain at
  Puerto San Carlos (+0.028, not clear). FiLM is also the design that degrades least when the
  input is missing (below).
- Measured epoch times in the real runs are 21 to 25 s for every ResNet18 design: data loading,
  not the model, sets the pace at this size.
- 8-class head: 7 more output channels, +1,015 parameters; nothing else changes.
- **Satellite data** (`results/cost_data.csv`): one flight-year layer for all 73 chunks (6,220 ha
  of footprint, 7,926 ha fetched with the 60 m margin) is 34 MB for AlphaEarth (5.5 kB per
  footprint hectare, float16, compressed) and 9 MB for Sentinel-2 (1.5 kB per hectare). A fresh
  request takes 0.9 s for AlphaEarth (1.5 s per 100 ha) and 3.0 s for the Sentinel-2 composite
  (5.2 s per 100 ha), measured on 8 chunks. The embedding is a lookup; the composite is computed.

## Headline pair: SegFormer-B2 with Jaccard loss

Drone only against drone + AlphaEarth (bottleneck), site held out, seeds 0-2, Jaccard loss only,
batch 8, learning rate 6e-5, otherwise the same schedule.

| site | drone only | + AlphaEarth | diff | clear | IoU lost when the input is shuffled |
|---|---|---|---|---|---|
| Jamaica | 0.720 ± 0.002 | 0.736 ± 0.010 | +0.016 ± 0.010 | yes | 0.001 |
| La Paz | 0.802 ± 0.016 | 0.815 ± 0.012 | +0.014 ± 0.015 | no | 0.005 |
| Puerto San Carlos | 0.650 ± 0.084 | 0.684 ± 0.040 | +0.035 ± 0.045 | no | 0.072 |

- **The gain does not carry over, and the reason is that this model does not read the input.**
  Shuffling the embedding costs the U-Net 0.20 to 0.42 IoU and this SegFormer 0.00 to 0.07.
- **Follow-up (lead note `leads/2026-12-17-segformer-fusion-lr.md`): not a learning-rate
  problem.** With the fusion block at 10 times the learning rate the gains are +0.014 ± 0.017,
  +0.009 ± 0.014 and +0.039 ± 0.037, none clear, and the shuffle losses 0.001, 0.028, 0.087.
- **Likely cause, not tested:** the injection is at the stride-32 stage, which in SegFormer is
  one of four inputs to an MLP decode head; in the U-Net the decoder starts from that map.
- **The drone-only SegFormer is not ahead of the drone-only U-Net** on this 30,000-crop schedule
  (0.720 / 0.802 / 0.650 against 0.735 / 0.764 / 0.670), and the fused U-Net (0.795 / 0.839 /
  0.866) is the best model of the package at every site. Seed sd at Puerto San Carlos is 0.08
  for the SegFormer, the size of noise reported from earlier work.
- **Second attempt, approved by the coordinator: inject at every decode-head input** (`multi`:
  one bottleneck-style block on each of the four stage outputs, the satellite map interpolated
  to each grid; +4.1 M parameters; same schedule; drone-only runs reused).

  | site | drone only | + AlphaEarth, every stage | diff | clear | IoU lost when the input is shuffled | IoU with the input missing |
  |---|---|---|---|---|---|---|
  | Jamaica | 0.720 ± 0.002 | 0.747 ± 0.010 | +0.027 ± 0.010 | yes | 0.002 ± 0.002 | 0.745 |
  | La Paz | 0.802 ± 0.016 | 0.817 ± 0.006 | +0.015 ± 0.013 | no | 0.010 ± 0.004 | 0.803 |
  | Puerto San Carlos | 0.650 ± 0.084 | 0.655 ± 0.089 | +0.005 ± 0.057 | no | 0.058 ± 0.020 | 0.585 |

  **It still does not read the embedding.** Shuffling the input costs 0.00 to 0.06 IoU, the same
  as before, and the gains are no larger. The small Jamaica gain survives a shuffled or missing
  input (0.745), so it is not coming from the embedding's content. We stopped here as agreed.
- **What is established and what is not.** Three SegFormer variants (last stage, last stage with
  a fast fusion block, every stage) all train to a model that leans on the image alone, with
  the same data and schedule on which the U-Net learns to use the embedding within five epochs.
  Not tested: the ADE20K-pretrained decode head starting from a much stronger image-only
  solution than the U-Net's random decoder (a longer schedule, or freezing the image path for
  the first epochs, would test it), and injection as extra tokens inside the encoder.
- So the headline is the ResNet18 U-Net pair, and SegFormer fusion is an open item for the
  deliverable, whose final model is a SegFormer.

## 8 classes (hand relabels only)

Asked for after the binary results. Trained and scored on the hand 8-class relabels only; no
pseudo-label is read. Tables: `results/tables8.md`, `eight_*.csv`.

**Inventory** (millions of hand-labelled 0.1 m pixels; `results/eight_inventory.csv`):

| site | chunks | mangrove | other tree | low vegetation | water | bare soil / mud | building | road / impervious | car |
|---|---|---|---|---|---|---|---|---|---|
| Jamaica | 10 | 66.6 | 8.6 | 9.7 | 68.2 | 61.8 | 0.73 | 3.5 | 0.001 |
| La Paz | 1 | 16.0 | 0.02 | 3.4 | 2.4 | 18.8 | 0 | 0.01 | 0 |
| Puerto San Carlos | 2 | 20.2 | 0.6 | 4.9 | 17.8 | 16.0 | 1.35 | 5.2 | 0.17 |

- 13 chunks. Label file per chunk: `labels_merged.tif`, else `labels_final-oldmangrove.tif`,
  else `labels_final_v2.tif`, else `labels_final.tif`. Chunk 3 3-2 has only a file that will not
  open and is left out.
- **Too rare to score:** car everywhere (0.17 M pixels at one site, none to train on);
  building and road at La Paz; other tree at La Paz. A class is scored at a site only with at
  least 100,000 test pixels, and mIoU is the mean over those classes (listed per split in
  `tables8.md`). Building rests on about 1 M pixels per site and should be read loosely.
- **Loss, same for all arms:** cross-entropy with class weights proportional to (training pixel
  share)^-0.5, share floored at 0.1%, plus soft Jaccard averaged over the classes present in the batch.
- **Splits.** La Paz has one chunk and Puerto San Carlos two, so the strictest hold-out the
  data supports is by region: `to_baja` trains on the 10 Jamaica chunks and tests on the 3 Baja
  chunks; `to_jamaica` is the reverse; `within8` holds out Jamaica Chunk 2 3-1, 2 3-2, 4 0-0 and
  Puerto San Carlos Chunk 1 3-0 (each at least 100 m from a training chunk; La Paz's one chunk trains).

**Results** (mean ± sd over seeds; diff against drone only; `*` clear of seed noise):

| split | site | metric | drone only | + Sentinel-2 | + AlphaEarth | + both |
|---|---|---|---|---|---|---|
| Jamaica to Baja | La Paz | mIoU (4 classes) | 0.391 ± 0.002 | 0.521 (+0.130 *) | 0.563 (+0.172 *) | 0.525 (+0.134 *) |
| Jamaica to Baja | La Paz | mangrove IoU | 0.720 ± 0.078 | 0.678 (-0.041) | 0.823 (+0.104 *) | 0.739 (+0.020) |
| Jamaica to Baja | Puerto San Carlos | mIoU (8 classes) | 0.345 ± 0.018 | 0.375 (+0.030) | 0.346 (+0.001) | 0.358 (+0.013) |
| Jamaica to Baja | Puerto San Carlos | mangrove IoU | 0.567 ± 0.134 | 0.430 (-0.138) | 0.340 (-0.227 *) | 0.261 (-0.306 *) |
| Baja to Jamaica | Jamaica | mIoU (7 classes) | 0.460 ± 0.012 | 0.483 (+0.023 *) | 0.476 (+0.016 *) | 0.478 (+0.017) |
| Baja to Jamaica | Jamaica | mangrove IoU | 0.804 ± 0.007 | 0.838 (+0.033 *) | 0.820 (+0.015 *) | 0.821 (+0.017 *) |
| chunks held out | Jamaica | mIoU (7 classes) | 0.493 ± 0.009 | 0.531 (+0.038 *) | 0.510 (+0.017) | 0.511 (+0.018 *) |
| chunks held out | Jamaica | mangrove IoU | 0.745 ± 0.011 | 0.801 (+0.056 *) | 0.784 (+0.039 *) | 0.772 (+0.028 *) |
| chunks held out | Puerto San Carlos | mIoU (5 classes) | 0.624 ± 0.003 | 0.624 (-0.000) | 0.668 (+0.044 *) | 0.677 (+0.053 *) |
| chunks held out | Puerto San Carlos | mangrove IoU | 0.859 ± 0.011 | 0.834 (-0.025 *) | 0.834 (-0.025 *) | 0.858 (-0.001) |

**Which classes it helps and hurts** (per-class IoU and confusion pairs in `tables8.md`):

- **Water and bare soil / mud: helped everywhere.** Water IoU rises by 0.05 to 0.30 in every
  split and site, clear in all of them. The pair behind it is bare soil / mud called water: 0.40
  to 0.10 at La Paz, 0.23 to 0.03 at Puerto San Carlos, 0.12 to 0.01 in Jamaica. Dark wet mud and
  shallow water look alike in RGB and not in near-infrared or in the embedding.
- **Low vegetation called mangrove: reduced** (0.30 to 0.17 at La Paz, 0.15 to 0.02 at Puerto
  San Carlos), and other tree called mangrove (0.44 to 0.31 within Jamaica).
- **Road / impervious: helped** where it is scored (+0.10 to +0.18 site held out), mostly by no
  longer being called water or bare soil.
- **Mangrove at Puerto San Carlos: hurt, badly, when only Jamaica trains.** The share of
  mangrove pixels called "other tree" goes from 0.15 to 0.55 with AlphaEarth. Jamaica has 8.6 M
  pixels of other tree and the Baja sites almost none; a model that has seen one region learns
  which embeddings mean "tree that is not mangrove" there and applies it to a desert lagoon. La
  Paz, under the same model, gains. This is the location-shortcut risk from the literature
  review showing up across regions.
- **Building: hurt** when Baja trains and Jamaica tests (0.43 to 0.19 with AlphaEarth), on few pixels.

**Controls** (mIoU lost; `eight_controls.csv`): shuffled input 0.13 to 0.34; input replaced by
its mean 0.06 to 0.22; a one-pixel shift 0.000 to 0.004 and two pixels 0.004 to 0.013; a year
swap within ±0.03 with seed sd of 0.01 to 0.02 (Baja again has no year -2); off-season Sentinel-2
0.04 to 0.05 *better* in Baja when Jamaica trains, as in the binary runs. In the "both" model
shuffling AlphaEarth costs 0.06 to 0.22 and shuffling Sentinel-2 0.01 to 0.03.

**How far this generalises.** Not far. 13 chunks, one annotator, three sites, of which one has a
single chunk; every site-level number rests on one to three chunks at the Baja end. The
direction for water, mud and low vegetation is consistent across all splits and is the part to
trust. The mangrove result flips sign between La Paz and Puerto San Carlos under the same
models, so the 8-class runs do not say whether the satellite input helps mangrove on a new site;
the binary runs, with 73 chunks and two regions in training, say it does.

## Round five: an input from another year, 8 classes first

**Question (Gage):** can a previous year's, or a much older or newer, AlphaEarth embedding or
Sentinel-2 composite still help, so that fusion does not need date-matched inputs? The 8-class
models are the main result, with per-class IoU; binary mangrove on the 73-chunk set supports it.
Tables: `results/tables_temporal.md`; CSVs `results/temporal_*.csv`; code `fusion/temporal.py`,
`fusion/report_temporal.py`, the `--train-year` / `--year-aug` options of `fusion/train8.py`, and
the `aem` / `ae3` inputs in `fusion/data.py`.

**What was done.**

- **Every year 2017-2025, explicit years.** Both inputs were fetched for every year and all 76
  chunks (632 new files, 2 requests at a time, in the account's restricted quota mode; one request
  failed once and was retried). Sentinel-2 is the flight-month window of each year (same season).
  A year is scored at a site only when every test chunk has it; nothing is replaced by another
  year (`fusion/data.py` raises on a missing explicit year; the old ±2 tags keep their flagged
  fallback only for the earlier tables). No year was missing. The 2017 Sentinel-2 composites rest
  on 6 to 8.5 clear observations per pixel (median), against 13 to 38 in later years.
- **Models.** The existing 8-class checkpoints (`to_baja`, `to_jamaica`, `within8`; drone only,
  + AlphaEarth, + Sentinel-2, bottleneck; seeds 0-2) and the binary site-held-out checkpoints were
  scored with the input of each year, without retraining. The flight-year scores reproduce the
  earlier tables exactly (8-class confusion matrices identical bit for bit). New 8-class models
  (seeds 0-2, same schedule; 72 runs): trained on the input of flight year + 2, or of 2025 at
  every site (+3 for Jamaica, +7 for Baja); trained with a random year per crop from 2017-2025
  ("year-aug"); and two multi-year AlphaEarth inputs, the mean of 2017-2025 (`aem`, 64 channels,
  the same at every test year) and the years Y-1, Y, Y+1 stacked (`ae3`, 192 channels; test years
  2018-2024 only).
- Offsets are test year minus flight year (Jamaica 2022; La Paz and Puerto San Carlos 2018).
  "Clear" is the package rule (all three seeds agree in sign and the mean is larger than the seed
  sd of both sides).

### 1. A trained model fed another year's input (8 classes, mIoU)

Models trained on the flight year. Range = lowest to highest mean mIoU over the nine test years;
"gain at worst year" is against drone only; last column = test years whose gain over drone only
is clear, of the years scored.

| split | site | drone only | input | flight year | range over 2017-2025 | gain at worst year | mean gain | years with a clear gain |
|---|---|---|---|---|---|---|---|---|
| Jamaica to Baja | La Paz | 0.391 ± 0.002 | AlphaEarth | 0.563 ± 0.035 | 0.531 to 0.582 | +0.140 | +0.173 | 9 / 9 |
| Jamaica to Baja | La Paz | | Sentinel-2 | 0.521 ± 0.029 | 0.501 to 0.523 | +0.110 | +0.122 | 9 / 9 |
| Jamaica to Baja | Puerto San Carlos | 0.345 ± 0.018 | AlphaEarth | 0.346 ± 0.041 | 0.346 to 0.386 | +0.001 | +0.025 | 3 / 9 |
| Jamaica to Baja | Puerto San Carlos | | Sentinel-2 | 0.375 ± 0.016 | 0.365 to 0.377 | +0.020 | +0.026 | 1 / 9 |
| Baja to Jamaica | Jamaica | 0.460 ± 0.012 | AlphaEarth | 0.476 ± 0.015 | 0.468 to 0.486 | +0.008 | +0.016 | 5 / 9 |
| Baja to Jamaica | Jamaica | | Sentinel-2 | 0.483 ± 0.001 | 0.471 to 0.487 | +0.011 | +0.021 | 7 / 9 |
| chunks held out | Jamaica | 0.493 ± 0.009 | AlphaEarth | 0.510 ± 0.017 | 0.510 to 0.522 | +0.017 | +0.023 | 6 / 9 |
| chunks held out | Jamaica | | Sentinel-2 | 0.531 ± 0.013 | 0.518 to 0.533 | +0.026 | +0.035 | 9 / 9 |
| chunks held out | Puerto San Carlos | 0.624 ± 0.003 | AlphaEarth | 0.668 ± 0.011 | 0.663 to 0.674 | +0.039 | +0.043 | 9 / 9 |
| chunks held out | Puerto San Carlos | | Sentinel-2 | 0.624 ± 0.012 | 0.615 to 0.625 | -0.009 | -0.002 | 0 / 9 |

- **mIoU barely depends on the year.** The change against the flight year is at most 0.040
  (AlphaEarth) and 0.021 (Sentinel-2) in any split and year; the mean absolute change over the off
  years is 0.003 to 0.027 for AlphaEarth and 0.003 to 0.010 for Sentinel-2. No year takes a
  fused model clearly below drone only. Where the flight-year gain was clear, it stays at least
  +0.008 in every year.
- **AlphaEarth moves more than Sentinel-2 in mIoU, mostly upward.** The largest moves are in
  Jamaica to Baja at Puerto San Carlos, where *every* other year scores higher than the flight year
  (up to +0.040). The flight-year (2018) embedding is the outlier there, not the other years
  (next point).

**Per class** (all numbers in `tables_temporal.md`, "IoU against test year"; changes are against
the flight year, `*` clear):

- **Mangrove.** Stable within ±0.02 in Jamaica and La Paz with both inputs, except after Hurricane
  Beryl (below). At Puerto San Carlos, Jamaica-trained, the AlphaEarth model's mangrove IoU is 0.34
  with the 2018 embedding and 0.38 to 0.62 with any other year (+0.04 to +0.28; three years
  clear). The large loss of mangrove at that site under the 8-class Jamaica-only model (round
  two, -0.23 against drone only) is therefore specific to the 2018 embedding there. With
  Sentinel-2 the same model moves -0.02 to +0.04.
- **Water.** With AlphaEarth, within ±0.01 everywhere except La Paz from Jamaica (-0.09 to +0.07,
  none clear). With Sentinel-2, lower in every off year at La Paz (-0.002 to -0.04, six of eight
  clear), and -0.07* in Jamaica with the 2023 composite.
- **Bare soil / mud.** Sentinel-2 in Jamaica: -0.08* with 2023 (the same year as the water drop),
  others within ±0.02. AlphaEarth: -0.05 to +0.05, and at Puerto San Carlos higher in six years.
- **Low vegetation.** Sentinel-2, Baja to Jamaica: lower in every year before the flight
  (-0.02 to -0.05, all five clear). AlphaEarth within ±0.04.
- **Road / impervious.** AlphaEarth at Puerto San Carlos, Jamaica-trained: lower in every off year
  (-0.03 to -0.09, four clear); chunks held out at the same site -0.01 to -0.06. Sentinel-2
  -0.00 to -0.01.
- **Building** (about 1 M pixels per site): Sentinel-2 in Jamaica swings from +0.07* (2023) to
  -0.09* (2024). Other tree and car are too small or too rarely right to read.

**Hurricane Beryl (Jamaica, July 2024).** The flight was March 2022; the 2024 embedding covers a
year that includes the storm and 2025 the year after; the 2025 Sentinel-2 window (February to
April) is after it.

- Binary mangrove, Jamaica held out (62 chunks): AlphaEarth 0.795 at 2022, 0.784 at 2024 (-0.011),
  **0.760 at 2025 (-0.035 ± 0.010, clear)**; the gain over drone only falls from +0.059 to +0.025.
  The other seven years are within -0.004 to +0.011. Sentinel-2: 2025 -0.008, 2024 +0.008.
- On the quarter of Jamaica tiles whose embedding changed most between 2022 and 2025, the binary
  model loses 0.122 ± 0.070 mangrove IoU, against 0.010 on the rest (2024: 0.041 against 0.005).
- 8 classes: mangrove IoU -0.01* at 2024 and 2025 with AlphaEarth (Baja to Jamaica); with
  Sentinel-2 -0.01* and -0.03*, and -0.06* at 2025 on the held-out Jamaica clusters.
- So the one test year that follows a disturbance is the one year where a recent embedding
  clearly costs mangrove skill. One storm at one site; not a general estimate.

### 2. How much the inputs change between years (`temporal_change.csv`)

Per 3.2 m cell of the scored tiles, against the flight year: cosine distance (AlphaEarth 64
values; Sentinel-2 its 10 reflectance bands, i.e. the spectral angle) and the standardised
distance (RMS over channels of the change in units of each channel's sd across the flight-year
rasters, so the two inputs can be compared). A cell takes a hand class that covers at least half
of it.

| site | input | ±1 year (standardised) | furthest years | mangrove, furthest | water, furthest | bare soil / mud, furthest | low vegetation, furthest |
|---|---|---|---|---|---|---|---|
| Jamaica | AlphaEarth | 0.32 / 0.32 | 0.53 (-5), 0.54 (+3) | 0.50 / 0.53 | 0.38 / 0.34 | 0.72 / 0.79 | 0.68 / 0.64 |
| Jamaica | Sentinel-2 | 0.29 / 0.30 | 0.30 (-5), 0.24 (+3) | 0.27 / 0.19 | 0.21 / 0.14 | 0.45 / 0.38 | 0.39 / 0.31 |
| La Paz | AlphaEarth | 0.42 / 0.39 | 0.39 (+7) | 0.30 | 0.32 | 0.44 | 0.42 |
| La Paz | Sentinel-2 | 0.11 / 0.10 | 0.18 (+7) | 0.15 | 0.23 | 0.20 | 0.11 |
| Puerto San Carlos | AlphaEarth | 0.36 / 0.43 | 0.47 (+7) | 0.47 | 0.31 | 0.57 | 0.54 |
| Puerto San Carlos | Sentinel-2 | 0.19 / 0.09 | 0.19 (+7) | 0.11 | 0.21 | 0.22 | 0.17 |

(13 hand-labelled chunks; the binary chunks give the same picture. Cosine distances: AlphaEarth
0.016 to 0.027 at ±1 year and 0.020 to 0.052 at the far years; Sentinel-2 spectral angles are below
0.01 throughout, so the standardised column is the comparable one.)

- **The embedding changes more from year to year than the same-season composite**, in standardised
  units 1.1 to 2.3 times as much in Jamaica and 2 to 5 times in Baja, and it grows with the gap in Jamaica (0.32 at ±1 to 0.53 at
  -5). Sentinel-2's year-to-year change does not grow with the gap; it is set by the scene mix in
  each window (Jamaica 2023: bare soil / mud 0.82, the year the water and mud IoU fall).
- **By class:** in the embedding, bare soil / mud and low vegetation change most and water least
  (0.72 to 0.79 against 0.34 to 0.38 in Jamaica); mangrove is in between. Jamaica's mangrove
  cells change most in 2025 (cosine 0.051, the largest of any year there). In Sentinel-2 at the Baja
  sites water changes most (0.13 to 0.32), consistent with tide.
- **A larger input change does not by itself cost IoU.** On the quarter of tiles that changed most,
  the IoU loss against the flight year is no larger than on the rest at La Paz and Puerto San
  Carlos with either input (-0.04 to +0.01 mIoU on the top quarter, within 0.01 of the rest),
  which suggests the model reads the stable part of the
  signal. The exceptions are the disturbance year (above) and the thin 2017 and 2018 Sentinel-2
  composites in Jamaica (binary, top quarter -0.08 and -0.07).

### 3. Trained on another year's input

Gain in mIoU over drone only at the training year ("matched") and over all nine test years.
Seeds 0-2 per model; the flight-year-trained model is repeated for reference.

| split | site | input | trained on flight year: gain at flight / worst year | trained +2: matched / worst | trained 2025: matched / worst | year-aug: at flight / worst |
|---|---|---|---|---|---|---|
| Jamaica to Baja | La Paz | AlphaEarth | +0.172 / +0.140 | +0.138 / +0.106 | +0.213 / +0.159 | +0.130 / +0.113 |
| Jamaica to Baja | La Paz | Sentinel-2 | +0.130 / +0.110 | +0.135 / +0.126 | +0.077 / +0.071 | +0.088 / +0.073 |
| Jamaica to Baja | Puerto San Carlos | AlphaEarth | +0.001 / +0.001 | +0.045 / +0.026 | +0.029 / -0.007 | +0.009 / +0.008 |
| Jamaica to Baja | Puerto San Carlos | Sentinel-2 | +0.030 / +0.020 | +0.029 / +0.026 | +0.012 / +0.007 | +0.026 / +0.022 |
| Baja to Jamaica | Jamaica | AlphaEarth | +0.016 / +0.008 | +0.030 / +0.030 | +0.004 / -0.006 | +0.019 / +0.014 |
| Baja to Jamaica | Jamaica | Sentinel-2 | +0.023 / +0.011 | +0.015 / +0.015 | +0.008 / +0.008 | +0.044 / +0.032 |
| chunks held out | Jamaica | AlphaEarth | +0.017 / +0.017 | +0.021 / +0.013 | +0.015 / +0.004 | +0.023 / +0.022 |
| chunks held out | Jamaica | Sentinel-2 | +0.038 / +0.026 | +0.031 / +0.025 | +0.026 / +0.025 | +0.041 / +0.027 |
| chunks held out | Puerto San Carlos | AlphaEarth | +0.044 / +0.039 | +0.040 / +0.036 | +0.057 / +0.042 | +0.046 / +0.039 |
| chunks held out | Puerto San Carlos | Sentinel-2 | +0.000 / -0.009 | +0.006 / +0.005 | -0.006 / -0.011 | -0.002 / -0.009 |

- **Training on a year two years off keeps the gain.** With +2 the gain is clear in every test
  year in eight of the ten rows (8 of 9 years and 5 of 9 in the other two), and no row falls
  below drone only in any year. Matched and
  mismatched test years differ by little (the +2 models' range over the nine years is 0.006 to
  0.056 mIoU).
- **Training on 2025 is the weak option for the embedding in Jamaica-related splits:** the gain
  over drone only is gone in Baja to Jamaica (+0.004 matched, never clear) and at Puerto San
  Carlos from Jamaica (not clear in any year), and smaller on the held-out Jamaica clusters
  (+0.015, none clear). Jamaica's 2025 embedding is the post-storm year; the Baja 2025 rows (+0.213
  at La Paz, +0.057 within Puerto San Carlos) do not show a loss. Sentinel-2 trained on 2025
  keeps a smaller gain everywhere, not clear at Puerto San Carlos in either split.
- **Year augmentation does not buy stability for the embedding** (it was already stable) and
  costs gain at La Paz (+0.130 against +0.172). For Sentinel-2 it is the best Jamaica model
  (+0.044 Baja to Jamaica, all years clear) and among the lowest at La Paz (+0.088 against +0.130).
- Model-to-model differences here are differences between separately trained sets of three
  seeds; the per-seed sd of a mIoU is 0.01 to 0.09 at La Paz and Puerto San Carlos from Jamaica,
  so the columns of one row should be compared only where they differ by more than that.

### 4. Several years as one input

| split | site | AlphaEarth, flight year | 3-year stack (Y-1, Y, Y+1) | stack, worst test year | mean 2017-2025 | stack minus single, paired |
|---|---|---|---|---|---|---|
| Jamaica to Baja | La Paz | +0.172 | +0.191 | +0.189 | +0.135 | +0.019 ± 0.019 |
| Jamaica to Baja | Puerto San Carlos | +0.001 | +0.033 | +0.033 | +0.029 | +0.032 ± 0.029 |
| Baja to Jamaica | Jamaica | +0.016 | +0.020 | +0.013 | +0.007 | +0.004 ± 0.026 |
| chunks held out | Jamaica | +0.017 | +0.022 | +0.019 | +0.021 | +0.006 ± 0.019 |
| chunks held out | Puerto San Carlos | +0.044 | +0.060 | +0.051 | +0.047 | +0.016 ± 0.018 |

(mIoU gain over drone only at the flight year; the stack is also scored at 2018-2024 test windows.)

- **The stack is at least as good as one year in all five rows** (+0.004 to +0.032), with all three
  seeds positive at both Baja sites, but no difference is clear by the package rule. It also
  removes the Puerto San Carlos 2018 anomaly (+0.033 against +0.001) and its gain is clear in 6 of
  7 test windows there.
- **The 9-year mean is no better than one year** and worse at La Paz (+0.135 against +0.172); it
  has the advantage that it has no year at all.
- **Cost** (`temporal_cost.csv`): the stack adds 16,384 parameters and under 0.1% multiply-adds (the
  first 1 x 1 convolution of the fusion block); it needs three annual layers per site (13.8 kB per
  fetched hectare against 4.6); the mean needs nine (41.4 kB).

### Answer: can we use any recent year, and for which classes is that unsafe?

- **Yes for mIoU and for mangrove at stable sites.** A model trained on the flight year and fed
  any year 2017-2025 kept its gain over drone only wherever it had one: the change against the
  flight year is at most 0.04 mIoU, never clearly below drone only, and binary mangrove moves at
  most 0.012 with AlphaEarth outside the storm year (Sentinel-2 up to 0.020, with the thin
  2017-2018 composites in Jamaica). Training on a year two years off also kept the gain.
- **Unsafe after a disturbance.** In Jamaica the 2025 embedding (after Hurricane Beryl) costs
  0.035 binary mangrove IoU and 0.12 on the tiles that changed most, and a model trained on it lost
  the gain on Jamaica splits. Use the latest year *before* a known disturbance, or check the
  year-to-year cosine distance at the site first (it was largest exactly there).
- **Unsafe classes with Sentinel-2:** water, bare soil / mud and low vegetation (clear losses of
  0.02 to 0.08 in single years: tide and season fill the window differently each year), and
  building. With AlphaEarth: road / impervious at Puerto San Carlos (-0.03 to -0.09) and, more
  loosely, water at La Paz (±0.09, not clear).
- **Practical choice:** the embedding is the safer input for "any recent year" (smaller class
  swings in water and mud), and a 3-year stack is a cheap hedge against one odd year.

**Limits.** 13 hand-labelled chunks, one annotator, three sites; La Paz is one chunk and Puerto
San Carlos two, so each Baja number rests on one or two chunks. Tide state is confounded with year
for water and mud: neither the embedding (a year) nor the composite (three months) is tied to one
tide, and we pulled no tide heights. Only one disturbance (Beryl, one site). The off-year
*training* runs use one schedule and three seeds; their differences from the flight-year models
are often inside the seed spread. AlphaEarth 2017 and Sentinel-2 2017 are thinner (fewer sensors;
6 to 8.5 Sentinel-2 observations).

## Input dropout with FiLM and late fusion (owner's request)

Binary mangrove, ResNet18, drone + AlphaEarth, site held out, seeds 0-2; the embedding is zeroed
for 30% or 50% of training crops, as in the bottleneck dropout runs above. Each model is scored
with the embedding present and with it missing (replaced by its training mean, as
`fusion/missing.py` does). Mangrove IoU, mean ± sd; gain and loss are paired against drone only
by seed, `*` clear of seed noise. Files: `results/dropout_designs.csv` (new rows),
`results/dropout_designs_summary.csv`, `results/tables_dropout.md`; the bottleneck and
no-dropout rows are the existing `missing.csv` rows.

| site | design | dropout | present | gain when present | missing | change against drone only when missing |
|---|---|---|---|---|---|---|
| Jamaica | drone only | | 0.735 ± 0.009 | | | |
| Jamaica | bottleneck | 0 / 0.3 / 0.5 | 0.795 / 0.782 / 0.765 | +0.059* / +0.047* / +0.030* | 0.692 / 0.747 / 0.746 | -0.043* / +0.012* / +0.011* |
| Jamaica | FiLM | 0 / 0.3 / 0.5 | 0.779 / 0.770 / 0.764 | +0.043* / +0.035* / +0.028* | 0.752 / 0.752 / 0.748 | +0.017 / +0.017* / +0.013* |
| Jamaica | late | 0 / 0.3 / 0.5 | 0.746 / 0.744 / 0.745 | +0.011* / +0.009 / +0.010* | 0.747 / 0.744 / 0.743 | +0.012* / +0.009 / +0.008 |
| La Paz | drone only | | 0.764 ± 0.020 | | | |
| La Paz | bottleneck | 0 / 0.3 / 0.5 | 0.839 / 0.815 / 0.803 | +0.075* / +0.051* / +0.039* | 0.651 / 0.756 / 0.746 | -0.113* / -0.008 / -0.019 |
| La Paz | FiLM | 0 / 0.3 / 0.5 | 0.820 / 0.803 / 0.798 | +0.056* / +0.039* / +0.034* | 0.727 / 0.742 / 0.744 | -0.037* / -0.022 / -0.020 |
| La Paz | late | 0 / 0.3 / 0.5 | 0.850 / 0.818 / 0.813 | +0.086* / +0.053* / +0.049* | 0.712 / 0.736 / 0.756 | -0.052* / -0.028 / -0.008 |
| Puerto San Carlos | drone only | | 0.670 ± 0.015 | | | |
| Puerto San Carlos | bottleneck | 0 / 0.3 / 0.5 | 0.866 / 0.782 / 0.772 | +0.196* / +0.112* / +0.103* | 0.225 / 0.606 / 0.629 | -0.445* / -0.063* / -0.040 |
| Puerto San Carlos | FiLM | 0 / 0.3 / 0.5 | 0.863 / 0.847 / 0.813 | +0.193* / +0.177* / +0.144* | 0.329 / 0.636 / 0.651 | -0.341* / -0.033 / -0.019 |
| Puerto San Carlos | late | 0 / 0.3 / 0.5 | 0.813 / 0.772 / 0.752 | +0.144* / +0.102* / +0.083* | 0.529 / 0.677 / 0.673 | -0.141* / +0.007 / +0.003 |

Mean over the three sites (gain when present / change when missing / worst site when missing):

| dropout | bottleneck | FiLM | late |
|---|---|---|---|
| 0 | +0.110 / -0.200 / -0.445 | +0.098 / -0.120 / -0.341 | +0.080 / -0.060 / -0.141 |
| 0.3 | +0.070 / -0.020 / -0.063 | +0.084 / -0.013 / -0.033 | +0.055 / -0.004 / -0.028 |
| 0.5 | +0.057 / -0.016 / -0.040 | +0.069 / -0.009 / -0.020 | +0.047 / +0.001 / -0.008 |

- **Best trade: FiLM with 30% dropout.** It keeps the most gain of any dropout model (+0.084
  over the sites; +0.177 at Puerto San Carlos, against +0.112 for the bottleneck) and costs
  0.013 on average when the embedding is missing, with no site clearly below drone only. The
  bottleneck with dropout keeps less gain and is the only dropout model clearly below drone
  only when the input is missing (Puerto San Carlos at 0.3, -0.063).
- **Late fusion with 50% dropout is the safest** (missing: +0.001 on average, worst -0.008) but
  keeps the least gain (+0.047; +0.010 in Jamaica). Use it if a missing embedding is likely and
  the gain matters less.
- Dropout always trades some present-input gain for safety: 0.3 already removes most of the
  missing-input loss for every design; 0.5 adds a little safety and costs more gain.
- Missing-input scores at Puerto San Carlos have seed sd 0.03 to 0.08, so differences between
  designs there under about 0.05 are not reliable. Three sites and three seeds.

## Round six: the fusion point on the 8 classes, and a deliverable candidate

The last planned round before the fusion experiments are frozen. Tables: `results/tables_r6.md`.
New files: `results/fusion8_designs.csv`, `fusion_binary_rank.csv`, `candidate_binary.csv`,
`candidate_missing.csv`, `results/runs8_r6/`, `results/runs_temporal_r6/`. Code:
`fusion/report_r6.py`, `fusion/temporal.py --set r6`, and `--aux-dropout` in `fusion/train8.py`.
Seeds 0-2 throughout. Differences are paired against drone only by seed; `*` means clear of seed
noise. "Missing" means the satellite input was set to its training mean (zero after
standardising).

### 1. Fusion point on the 8 classes

- **Runs:** drone + AlphaEarth with early (full channels), FiLM and late fusion on `to_baja`,
  `to_jamaica` and `within8` (27 new runs), and drone + Sentinel-2 with FiLM and late (18 runs).
- **Comparison:** the existing drone-only and bottleneck runs. None of these models was trained
  with input dropout.

AlphaEarth, mIoU (difference against drone only):

| split | site | drone only | bottleneck | early | FiLM | late |
|---|---|---|---|---|---|---|
| Jamaica to Baja | La Paz | 0.391 ± 0.002 | 0.563 (+0.172*) | 0.472 (+0.081*) | 0.457 (+0.066*) | 0.472 (+0.081*) |
| Jamaica to Baja | Puerto San Carlos | 0.345 ± 0.018 | 0.346 (+0.001) | 0.351 (+0.005) | 0.368 (+0.023*) | 0.425 (+0.080*) |
| Baja to Jamaica | Jamaica | 0.460 ± 0.012 | 0.476 (+0.016*) | 0.476 (+0.016) | 0.487 (+0.027*) | 0.489 (+0.029*) |
| chunks held out | Jamaica | 0.493 ± 0.009 | 0.510 (+0.017) | 0.509 (+0.016*) | 0.509 (+0.016*) | 0.515 (+0.022*) |
| chunks held out | Puerto San Carlos | 0.624 ± 0.003 | 0.668 (+0.044*) | 0.679 (+0.055*) | 0.671 (+0.046*) | 0.680 (+0.056*) |
| **mean gain; rows clear** | | | **+0.050; 3 of 5** | **+0.035; 3 of 5** | **+0.036; 5 of 5** | **+0.054; 5 of 5** |
| **input missing: mean, worst** | | | -0.087, -0.174 | -0.078, -0.216 | -0.064, -0.078 | -0.041, -0.072 |

**Classes that move** (IoU against drone only, input present):

- **Water gains under every design and split** (+0.07 to +0.30, all clear). Bare soil / mud
  gains in most rows (up to +0.25), but not with bottleneck or early at Puerto San Carlos from
  Jamaica.
- **Mangrove at Puerto San Carlos, Jamaica-trained.**
  - Bottleneck, early and FiLM lose it (-0.21 to -0.28, clear).
  - Late fusion gains it (+0.18, clear). This explains why late is best there.
- **Mangrove in Jamaica** is the reverse.
  - Late fusion is clearly *below* drone only: -0.019 Baja to Jamaica, -0.047 chunks held out.
  - Bottleneck and FiLM are clearly above it (+0.015 to +0.039).
- **Building in Jamaica** (Baja-trained): -0.23* with bottleneck; -0.06 to -0.08 with FiLM and
  early, not clear; +0.02 with late.
- **Road / impervious:** +0.09 to +0.13 with bottleneck and FiLM (clear in the
  Jamaica-to-Baja and Baja-to-Jamaica splits); less with late.

Sentinel-2, mIoU:

- **Bottleneck** gains most: +0.044 mean (3 of 5 rows clear); missing input -0.044.
- **FiLM** gains +0.034 (3 of 5 clear) and is the safest when the input is missing: -0.020 mean,
  worst -0.043.
- **Late** is the weakest: +0.014 mean, clearly *below* drone only at Puerto San Carlos from
  Jamaica (-0.063); missing input -0.069.

**Does the binary ranking carry over?**

- **Safety when the input is missing: yes for AlphaEarth.** Late is safest and FiLM second, on
  both tasks.
- **Gain when the input is present: no for AlphaEarth.**
  - Binary order: bottleneck +0.110, FiLM +0.098, early +0.088, late +0.080.
  - 8-class order: late +0.054, bottleneck +0.050, FiLM +0.036, early +0.035. Late moves from
    last to first.
  - On the 8 classes, late is the only design that does not lose Puerto San Carlos mangrove
    when trained on Jamaica. Its cost is a small clear loss of mangrove in Jamaica.
  - FiLM is the only AlphaEarth design whose gain is clear in all five rows *and* whose loss
    when missing is never worse than -0.08.
- **Sentinel-2: the ranking carries over.** Bottleneck gains most and FiLM is safest on both
  tasks; late is last for gain on both.
- **Without dropout, every AlphaEarth design loses mIoU when the input is missing** (worst rows -0.07 to -0.22), so
  any deliverable needs input dropout.

### 2. Deliverable candidate: FiLM, 30% input dropout, 3-year AlphaEarth stack

- **Runs:** binary mangrove, site held out, seeds 0-2.
- **Input:** the years Y-1, Y and Y+1 stacked into 192 channels.
- **How dropout withholds the stack:** in training, each crop draws one number. With
  probability 0.3 the *whole* standardised satellite tensor (all 192 channels, every cell) is
  multiplied by zero, i.e. set to the training mean. One draw per crop, so the three years are
  always withheld together (`aux * (rand(B, 1, 1, 1) >= 0.3)` in `fusion/train.py`; the same
  line is now in `train8.py`).
- **Scoring:**
  - Present at the flight year; missing (mean-filled).
  - At every centre year 2017-2025. The stack needs Y-1 and Y+1, and the collection covers
    2017-2025, so centre years 2017 and 2025 are no data for it.
- **Comparison:** the existing single-year FiLM + 0.3 dropout runs, re-scored the same way.

Mangrove IoU, mean ± sd (difference against drone only):

| site | drone only | model | present | missing | centre years | worst year | years with a clear gain | stack minus single, present / missing |
|---|---|---|---|---|---|---|---|---|
| Jamaica | 0.735 ± 0.009 | FiLM + 0.3, one year | 0.770 ± 0.008 (+0.035*) | 0.752 ± 0.005 (+0.017*) | 2017-2025 | 0.764 (2018) | 9 of 9 | |
| Jamaica | | FiLM + 0.3, 3-year stack | 0.784 ± 0.008 (+0.049*) | 0.757 ± 0.009 (+0.021*) | 2018-2024 | 0.780 (2018) | 7 of 7 | +0.014 ± 0.014 / +0.004 ± 0.013 |
| La Paz | 0.764 ± 0.020 | FiLM + 0.3, one year | 0.803 ± 0.009 (+0.039*) | 0.742 ± 0.028 (-0.022) | 2017-2025 | 0.802 (2021) | 9 of 9 | |
| La Paz | | FiLM + 0.3, 3-year stack | 0.811 ± 0.008 (+0.047*) | 0.751 ± 0.015 (-0.013) | 2018-2024 | 0.807 (2021) | 7 of 7 | +0.008 ± 0.016 / +0.009 ± 0.025 |
| Puerto San Carlos | 0.670 ± 0.015 | FiLM + 0.3, one year | 0.847 ± 0.007 (+0.177*) | 0.636 ± 0.083 (-0.033) | 2017-2025 | 0.834 (2021) | 9 of 9 | |
| Puerto San Carlos | | FiLM + 0.3, 3-year stack | 0.832 ± 0.034 (+0.163*) | 0.577 ± 0.050 (-0.092*) | 2018-2024 | 0.824 (2020) | 7 of 7 | -0.015 ± 0.041 / -0.059 ± 0.034 |

- **The stack adds nothing that is clear on top of dropout.**
  - With the input present it is +0.014 (Jamaica), +0.008 (La Paz) and -0.015 (Puerto San
    Carlos), none clear.
  - With the input missing it is worse at Puerto San Carlos: -0.059 against the single year.
    It is the only candidate clearly below drone only there (-0.092).
- **The single-year FiLM + dropout model is safe across years.**
  - Its mangrove IoU varies by at most 0.006 (Jamaica), 0.003 (La Paz) and 0.013 (Puerto San
    Carlos) over the nine centre years.
  - Its gain over drone only is clear in every year at every site.
  - That includes Jamaica 2025, after Hurricane Beryl: 0.767 against 0.770 at the flight year.
    The bottleneck model without dropout lost 0.035 there (round five).
- **With the input missing**, the single-year model is clearly *above* drone only in Jamaica
  (+0.017*) and within seed noise of it at La Paz (-0.022) and Puerto San Carlos (-0.033).

**Recommendation.** Ship the ResNet18 U-Net with drone + AlphaEarth (one year: the flight year,
or the most recent year before a known disturbance), FiLM fusion, trained with 30% input
dropout.

- It keeps +0.035 to +0.177 mangrove IoU over drone only when the embedding is present.
- It barely moves with the embedding's year.
- With no embedding it falls back to about drone-only skill.
- The 3-year stack costs three annual layers for no clear gain and less safety; do not ship it.
- If the larger gain without dropout matters more than safety, the bottleneck model without
  dropout gains more (+0.110 against +0.084 mean over sites). But it loses up to 0.445 when the
  embedding is missing.

### 3. Not run: the candidate on the 8 classes

The GPU budget ran out first; see the GPU note below. The 8-class candidate stage
(`fusion.queue r6_candidate8`: the stack and the single year, FiLM + 0.3, three splits) was
stopped during its first run. That run left no result file and is marked
`stopped-incomplete` in W&B. Its 8-class result is not known. The 8-class FiLM runs above had
no dropout, and they lost -0.039 to -0.078 mIoU when the input was missing.

### Limits

- Three sites and three seeds.
- The 8-class labels are 13 chunks from one annotator, with one La Paz chunk.
- The missing-input scores at Puerto San Carlos have seed sd 0.03 to 0.08.
- The 8-class design comparison has no dropout arm, so it ranks the designs as trained, not as
  they would be shipped.
- The 8-class "missing" variant comes from the same run files as the earlier 8-class tables (the
  `mean` variant written by `train8.py`).

**GPU time, round six:** 5.5 h against the 4 h budget. Runs slowed from about 155 s to 450-700 s
each during the Sentinel-2 stage, and the binary re-scoring took 0.4 h. The overrun was noticed
only when the last stage began, and the queue was then stopped by hand.

## Round seven: input dropout on the 8 classes

Round six ranked the fusion designs on the 8 classes without input dropout, and every design lost
mIoU when the embedding was missing. Dropout had only been tested on the binary task. This round
fills that gap.

- **Runs (36 new):** 8 classes, drone + AlphaEarth (one year), splits `to_baja`, `to_jamaica`
  and `within8`, seeds 0-2. Late, FiLM and bottleneck fusion with whole-input dropout 0.3; late
  with 0.5 as well. Dropout sets the whole standardised embedding to its training mean for that
  share of training crops (`--aux-dropout` in `train8.py`).
- **Comparison:** the existing drone-only and no-dropout runs (`runs8`, `runs8_r6`). Nothing
  was retrained.
- **Scoring:** each model with the embedding present and missing (mean-filled). Differences are
  paired against drone only by seed. `*` means clear, by the rule in `report_r6.py`.
- **Files:** `results/runs8_r7/`, `results/fusion8_dropout.csv` (mIoU and per class),
  `fusion8_dropout_vs_nodrop.csv`, `fusion8_dropout_summary.csv`, `results/tables_r7.md`.
  Code: `fusion/report_r7.py`, `python -m fusion.queue r7_dropout8 r7_late05`.

mIoU difference against drone only, input present / input missing:

| split | site | drone only | bottleneck 0 | bottleneck 0.3 | FiLM 0 | FiLM 0.3 | late 0 | late 0.3 | late 0.5 |
|---|---|---|---|---|---|---|---|---|---|
| Jamaica to Baja | La Paz | 0.391 | +0.172* / -0.038 | +0.113* / -0.017 | +0.066* / -0.069* | +0.031 / -0.043* | +0.081* / +0.007 | +0.052* / -0.043* | +0.058* / -0.016 |
| Jamaica to Baja | Puerto San Carlos | 0.345 | +0.001 / -0.072* | +0.018 / -0.013 | +0.023* / -0.065* | +0.016 / -0.027* | +0.080* / -0.071* | +0.048* / -0.016 | +0.040 / -0.015 |
| Baja to Jamaica | Jamaica | 0.460 | +0.016* / -0.072* | -0.010 / -0.030* | +0.027* / -0.069* | +0.014 / -0.014 | +0.029* / -0.072* | +0.017 / -0.014 | +0.007 / -0.023 |
| chunks held out | Jamaica | 0.493 | +0.017 / -0.079* | +0.020 / +0.004 | +0.016* / -0.039* | +0.013* / +0.000 | +0.022* / -0.010 | +0.003 / -0.012 | +0.001 / -0.010 |
| chunks held out | Puerto San Carlos | 0.624 | +0.044* / -0.174* | +0.031* / -0.020* | +0.046* / -0.078* | +0.035* / -0.012* | +0.056* / -0.058* | +0.043* / -0.008 | +0.029* / -0.010 |

Mean over the five rows:

| design | dropout | gain, present | share of the no-dropout gain kept | rows with a clear gain | change, missing | worst row, missing | rows clearly below drone only, missing |
|---|---|---|---|---|---|---|---|
| bottleneck | 0 | +0.050 | | 3 of 5 | -0.087 | -0.174 | 4 |
| bottleneck | 0.3 | +0.034 | 69% | 2 of 5 | -0.015 | -0.030 | 2 |
| early | 0 | +0.035 | | 3 of 5 | -0.078 | -0.216 | 3 |
| early | 0.3 (addition) | +0.017 | 49% | 1 of 5 | -0.003 | -0.023 | 1 |
| FiLM | 0 | +0.036 | | 5 of 5 | -0.064 | -0.078 | 5 |
| FiLM | 0.3 | +0.022 | 62% | 2 of 5 | -0.019 | -0.043 | 3 |
| late | 0 | +0.054 | | 5 of 5 | -0.041 | -0.072 | 3 |
| late | 0.3 | +0.033 | 61% | 3 of 5 | -0.019 | -0.043 | 1 |
| late | 0.5 | +0.027 | 50% | 2 of 5 | -0.015 | -0.023 | 0 |

- **Dropout removes most of the missing-input loss on the 8 classes too.** For every design,
  the mean loss falls from between -0.04 and -0.09 to between -0.015 and -0.019. Against the
  same design without dropout, dropout 0.3 raises the missing-input score in 13 of 15
  design-and-row pairs, 11 of them clearly (`fusion8_dropout_vs_nodrop.csv`).
- **It costs more of the gain than on the binary task.** With the input present, dropout 0.3
  keeps 61% to 69% of the gain. On the binary task FiLM kept +0.084 of +0.098. Only 2 or 3 of
  the 5 rows stay clear.
- **FiLM + 0.3, the binary recommendation, does not carry over.** It has the smallest gain of
  any dropout model (+0.022, clear in 2 rows). It is clearly below drone only in three rows when
  the embedding is missing (worst -0.043, La Paz).
- **Bottleneck + 0.3 keeps the most gain** (+0.034), mostly from La Paz (+0.113). It gains
  nothing when Jamaica is the new site (-0.010). With the input missing it is clearly below drone
  only in two rows, both by small amounts (-0.030 Jamaica, -0.020 Puerto San Carlos).
- **Late + 0.5 is the only model never clearly below drone only on mIoU when the input is
  missing** (worst -0.023). It keeps half the gain (+0.027). In Jamaica that gain is about zero
  (+0.007 and +0.001).

**Addition: early fusion with dropout 0.3** (coordinator's request, 9 runs). On the public
FLAIR data (WP10 round 3), early + 0.3 gave +0.043 present / -0.017 missing. The drone table had
no early + dropout row to compare with. Same settings as the other runs above. Tables:
`results/tables_r7_r7b.md`, `fusion8_dropout_r7b.csv`, `fusion8_dropout_vs_nodrop_r7b.csv`,
`fusion8_dropout_summary_r7b.csv`, from `python -m fusion.report_r7 --designs early bottleneck
film late --suffix _r7b`. The other rows in those files are the same as in the files without
the suffix.

| split | site | early 0 (round six) | early 0.3 |
|---|---|---|---|
| Jamaica to Baja | La Paz | +0.081* / -0.009 | +0.046 / -0.005 |
| Jamaica to Baja | Puerto San Carlos | +0.005 / -0.034 | +0.002 / +0.013 |
| Baja to Jamaica | Jamaica | +0.016 / -0.049* | +0.010 / +0.004 |
| chunks held out | Jamaica | +0.016* / -0.081* | +0.009 / -0.001 |
| chunks held out | Puerto San Carlos | +0.055* / -0.216* | +0.018* / -0.023* |

- **Early + 0.3 is the safest model when the embedding is missing**: -0.003 mean, worst -0.023,
  one row clearly below drone only.
- **It also has the smallest gain**: +0.017, 49% of early's gain without dropout, clear in 1 of
  5 rows.
- **Mangrove at Puerto San Carlos, Jamaica trained, drops more with dropout**: -0.344* with
  the input present, against -0.276* without dropout. With the input missing it is -0.125.
- **It keeps its water gains** (+0.05 to +0.22, clear in four rows).
- **Against FLAIR:** the missing-input result agrees (-0.003 here, -0.017 there). The gain does
  not: +0.017 here against +0.043 there. Bottleneck + 0.3 is closer between the two (+0.034 /
  -0.015 here, +0.044 / -0.006 there). On the drone data, late fusion with dropout is about as
  robust as the others (late + 0.5 has no clear loss). On FLAIR it is not.
- **The recommendation below does not change.** Early + 0.3 trades almost all of the gain for
  safety on mIoU, and it does not protect mangrove at a new region.

**Classes** (IoU against drone only; full tables in `tables_r7.md`):

- **No design keeps mangrove safe at a new region when the input is missing.** Jamaica to Baja,
  input missing:

  | site | bottleneck 0.3 | FiLM 0.3 | late 0.3 | late 0.5 |
  |---|---|---|---|---|
  | La Paz | -0.102 | -0.127 | -0.118* | -0.066 |
  | Puerto San Carlos | -0.155 | -0.244* | -0.131 | -0.181* |

  Drone-only mangrove IoU has seed sd 0.08 and 0.13 there, so few of these are clear, but every
  one is negative. In the other three rows the dropout models stay within 0.05 of drone-only
  mangrove when the input is missing.
- **Late fusion still loses mangrove in Jamaica with dropout.** Chunks held out, input present:
  -0.047* without dropout, -0.044* at 0.3, -0.039* at 0.5. Bottleneck and FiLM with 0.3 stay
  above drone only there (+0.025, +0.021*).
- **Late fusion keeps most of its Puerto San Carlos mangrove gain from Jamaica training** (+0.114
  at 0.3, +0.080 at 0.5, against +0.181* without dropout). Bottleneck and FiLM lose that
  mangrove with or without dropout (-0.185 and -0.181* at 0.3).
- **Water and bare soil:** late fusion with dropout keeps about half its gains. For example,
  water at Puerto San Carlos, Jamaica trained, goes from +0.184* to +0.083*. Bottleneck and FiLM
  keep most of theirs. With the input missing, dropout brings the large water and road losses of
  the no-dropout models to within 0.06 of drone only.
- **Building in Jamaica, Baja trained:** the bottleneck still loses it (-0.178 at 0.3, not
  clear). Late fusion gains a little (+0.028* at 0.3).

**Recommendation for an 8-class model: no single design + dropout model is safe.**

- Late + 0.5 comes closest: it is the only model never clearly below drone only on mIoU with the
  embedding missing. But it has three problems:
  - It loses mangrove at both Baja sites when trained on Jamaica and the embedding is missing
    (-0.066 and -0.181*).
  - It loses mangrove in Jamaica even with the embedding present.
  - It keeps only half the gain of late fusion without dropout.
- Early + 0.3 (the addition) has the smallest mean loss with the embedding missing (-0.003), but
  it is clearly below drone only in one row. Its gain is the smallest of all (+0.017), and it
  loses the most mangrove at Puerto San Carlos.
- **What I would ship is two models:**
  - **Late fusion without dropout** when the embedding is available. It gains +0.054 mIoU and is
    clear in all five rows.
  - **The drone-only model** when the embedding is not available, which gives drone-only skill
    exactly.
- The annual embedding covers any site for 2017-2025, so a missing embedding should be rare.
- If only one model can be shipped, use late + 0.5. Without the embedding, do not trust its
  mangrove map at a new region.

**Limits**

- Three seeds and five split/site rows.
- The labels are 13 hand-labelled chunks from one annotator, with one La Paz chunk.
- At the Baja sites, Jamaica trained, drone-only mangrove has a seed sd of 0.08 to 0.13.
  Mangrove differences under about 0.1 there are not reliable.
- Not tried: dropout rates other than 0.3 and 0.5, and 0.5 for FiLM, bottleneck and early.
- The bottleneck no-dropout runs come from `runs8` (the first 8-class round), and FiLM and late
  from round six. All use the same code path, config and test tiles.

**GPU time, round seven:** 2.60 h of queue time against the 5 h budget, plus 0.39 h for the
early-fusion addition (1 h allowed); 0.31 h of the addition was training (`tables_r7_r7b.md`). Of that, 2.32 h was
training (`tables_r7.md`). Runs took 130-175 s (FiLM, bottleneck) and 360-540 s (late). No run
was stopped.

## What a deliverable needs

- **Fetching the embedding for a new flight.** `fusion/fetch_ee.py` is the recipe: take the
  orthomosaic's bounds, snap outward to multiples of 10 m in its UTM zone, add a margin, and call
  `ee.data.computePixels` on `ee.ImageCollection("GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL")
  .filterDate(year).mosaic()` with that grid. About a second and 5.5 kB per hectare. It needs an
  Earth Engine account; nothing but the footprint's coordinates leaves the machine. The model
  reads the raster at 3.2 m cell centres with bilinear interpolation (`fusion/data.py`).
- **Which year when the flight year is not released.** Use the most recent year available
  *before* any known disturbance. Fed every year 2017-2025 (round five, above), the fused models
  kept their gain over drone only in mIoU and in mangrove IoU at every year, except that in
  Jamaica the year after Hurricane Beryl (2025) cost 0.035 binary mangrove IoU, 0.12 on the
  quarter of tiles whose embedding changed most. A three-year stack of embeddings is a cheap
  hedge against one odd year. The collection currently ends at 2025.
- **If the embedding is missing, do not feed the fused model a blank.** With the input replaced
  by its training mean (zeros after standardising), site held out (`results/missing.csv`):

  | site | drone only | fused, AlphaEarth present | bottleneck, input missing | FiLM, input missing | full channels, input missing |
  |---|---|---|---|---|---|
  | Jamaica | 0.735 | 0.795 | 0.692 | 0.752 | 0.572 |
  | La Paz | 0.764 | 0.839 | 0.651 | 0.727 | 0.662 |
  | Puerto San Carlos | 0.670 | 0.866 | 0.225 | 0.329 | 0.221 |

  The fused model falls **below** the drone-only score, far below at Puerto San Carlos.
- **Input dropout mostly fixes that, for a price** (approved follow-up; ResNet18 bottleneck,
  drone + AlphaEarth, site held out, seeds 0-2; the input is replaced by its mean for a share of
  training crops; `python -m fusion.queue dropout`):

  | site | drone only | no dropout: present / missing | dropout 0.3: present / missing | dropout 0.5: present / missing |
  |---|---|---|---|---|
  | Jamaica | 0.735 ± 0.009 | 0.795 / 0.692 | 0.782 ± 0.019 / 0.747 ± 0.005 | 0.766 ± 0.007 / 0.746 ± 0.004 |
  | La Paz | 0.764 ± 0.020 | 0.839 / 0.651 | 0.815 ± 0.016 / 0.756 ± 0.005 | 0.803 ± 0.024 / 0.746 ± 0.002 |
  | Puerto San Carlos | 0.670 ± 0.015 | 0.866 / 0.225 | 0.782 ± 0.046 / 0.606 ± 0.061 | 0.772 ± 0.044 / 0.629 ± 0.064 |

  - With 30% dropout a missing embedding gives the drone-only score at Jamaica and La Paz (0.747
    and 0.756 against 0.735 and 0.764) and 0.61 against 0.67 at Puerto San Carlos, up from 0.23.
  - The price is part of the gain with the embedding present: +0.047, +0.051, +0.112 against
    drone only (all still clear), down from +0.059, +0.075, +0.196. 50% dropout costs more
    (+0.030, +0.039, +0.102) and buys almost nothing further when the input is missing.
  - The dropout models also lean on the embedding less: a shuffled input costs 0.04 / 0.12 / 0.21
    at 30% against 0.20 / 0.20 / 0.42 without dropout.
  - **Recommendation:** if one model must serve both cases, train with about 30% dropout. If two
    models can be shipped, the no-dropout fused model plus a drone-only fallback is better in
    both cases at every site (0.795 / 0.839 / 0.866 with, 0.735 / 0.764 / 0.670 without).
- **Train on more than one region.** The one clear failure here (8-class, Jamaica only, tested
  at Puerto San Carlos) came from a fused model that had seen a single region.
- **Registration** needs no special care at the sizes measured: a 10 m error costs under 0.01 IoU.
- **Sentinel-2 instead** needs a season rule, cloud masking and atmospheric consistency between
  sites; the embedding needs none of those, costs a third of the fetch time and gave about twice
  the gain on a new site.

## Open label question: "0 No data instead of 255" (Jamaica Chunk 12 0-2 to 0-7)

`_info.txt` lists these six chunks under that heading without saying which file it means.
Checked without Gage and without training (`fusion/labelcheck.py`, `results/label_question_*.csv`):

**What the files hold.** The note fits the *imagery*, not the labels.

| | the six chunks | five ordinary Jamaica chunks |
|---|---|---|
| mean RGB of image no-data pixels (alpha = 0) | 0.00 (black) | 180 to 240 (white) |
| label files contain 255 | yes, 37% to 70% of pixels | yes, 8% to 42% |
| image no-data pixels labelled 255 | 99.8% to 100% | 99.2% to 100% |
| label-0 pixels lying on image no-data | 0.0% to 0.2% | 0.0% to 0.8% |
| image-data pixels labelled 255 | 0.1% to 0.2% | 0.0% to 0.1% |
| label no-data tag | 255 | 255 |

- In these six orthomosaics the area outside the footprint is filled with 0 where the other
  chunks are filled with 255. Their label files follow the same convention as every other
  chunk: 255 outside the footprint, 0 = not mangrove inside it.
- The tiling here never relied on the fill colour: a pixel with alpha = 0 is set to unlabelled
  whatever its RGB and label, so those pixels were already dropped. Code that detects no-data by
  "RGB = 255" would miss it in these six chunks; code that uses "RGB = 0" would miss it in the others.
- This is an inference from the files. If Gage meant something else by the note (for example that
  the *label* 0 inside the footprint is untrustworthy there), the sensitivity below is what would matter.

**Whether results depend on them.** Jamaica rows recomputed from the stored per-chunk counts
with the six chunks left out of scoring (mangrove IoU gain against drone only):

| split | arm | gain, all chunks | gain, without the six | seed sd of the gain | still clear |
|---|---|---|---|---|---|
| site held out (62 to 56 chunks) | + Sentinel-2 | +0.028 | +0.020 | 0.002 | yes |
| site held out | + AlphaEarth | +0.059 | +0.046 | 0.004 | yes |
| site held out | + both | +0.039 | +0.025 | 0.023 | yes |
| site held out | both, shuffled in training | -0.001 | -0.005 | 0.011 | no (as before) |
| chunks held out (12 to 6 chunks) | + Sentinel-2 | +0.021 | +0.022 | 0.016 | yes |
| chunks held out | + AlphaEarth | +0.007 | +0.011 | 0.007 | yes (was no) |
| chunks held out | + both | +0.010 | +0.015 | 0.012 | yes |

- No gain changes sign in any arm or design (`label_question_scores.csv` has all nine).
- Two site-held-out gains move by more than their seed sd (AlphaEarth by 0.014, Sentinel-2 by
  0.008), because those seed sds are tiny; both stay positive and clear. The six chunks are 1%
  to 10% mangrove, so they are where a drone-only model over-calls mangrove most and the
  satellite input helps precision most. Without them every arm scores higher (drone only 0.735
  to 0.761) and the gap narrows a little.
- As training data, when La Paz or Puerto San Carlos is held out, the six chunks are 797 of
  8,512 Jamaica tiles: 9.4% of Jamaica and 4.7% of the crops drawn.
- Nothing was retrained: the labels look ordinary and no conclusion moves.

## What was cut, and what is not verified

- **Not run:** late fusion with a separately trained satellite branch (the post hoc form and the
  jointly trained Hicks-style form were run, above); the Hicks baselines with both inputs, with
  input dropout, or on the 8-class labels; drone + both with FiLM or
  full channels; SegFormer with Sentinel-2 or with both; 8-class runs with FiLM or full channels;
  a tide-height covariate; input dropout on the 8-class models for designs and rates beyond
  round seven's (bottleneck, FiLM and late at 0.3, late at 0.5); the round-six deliverable candidate (FiLM + 30% dropout) on the 8-class labels (stopped: GPU budget).
- **Tide is not controlled.** The Sentinel-2 composite is a median over three months of
  whatever tides were imaged, and the embedding a summary of a year.
- **Puerto San Carlos's flight date.** May 2018 is the working date. It comes from E4E's file
  and folder names, not from flight logs; Gage has said it sounds right, and Hicks's thesis gives
  May 2018 as the start of the Baja surveys (p. 28).
- **`_info.txt` lists Chunk 12 0-2 to 0-7 under "0 No data instead of 255".** See "Open label
  question" below: it describes the imagery's fill colour, the labels are ordinary, and no result
  depends on those chunks.
- **Three seeds.** The site-held-out gains are far outside seed noise; the within-site ones are not.
- **Jamaica is scored on 50 tiles per chunk** (689 M pixels), the same tiles for every arm.
- **Logistic regression has no seed** (one deterministic fit per split) and is scored on every
  labelled pixel of the held-out chunks, not the tile subset.
- **Multiply-adds** count convolution and linear layers; SegFormer's attention products are not
  counted, so its figure is a lower bound.
- The lit review's citations were each opened; which ones rest on the abstract alone is marked there.
- GPU time used: about 21.4 hours of the 30 allowed (12; + 6 for the 8-class addition; + 5 for the dropout and second SegFormer follow-ups, which took 2.3; + 3 for the reviewer's controls, which took 1.5; + 4 for the Hicks et al. baseline, which took 3.8).
  Round five (8 GPU hours allowed): 3.13 h for the off-year, multi-year and year-aug 8-class runs and the re-scoring of
  every checkpoint at every year, and 2.68 h for the FiLM / late dropout runs with their missing-input scoring; 5.8 h in all.
  Round six (4 GPU hours allowed): 5.5 h, over budget; see the round-six section.
  Round seven (5 GPU hours allowed, + 1 for the early-fusion addition): 2.6 h + 0.39 h.

## Rounds eight to fourteen: more labels, outside data, partner zones, SegFormer

These rounds moved from the drone sites to the partner's 0.3 m mosaics. All use the 8 classes and the split
`within8_r8` (the four `within8` test chunks, trained on the 20 other hand-labelled chunks). Scores are mean IoU over
the 8 classes, mean of 3 seeds unless a row says otherwise. Every table named here is under `results/`.

| Round | Question | Result | Tables |
|---|---|---|---|
| 8 | Do 11 more hand-labelled chunks help? | +0.04 to +0.06 on the unchanged test chunks | `round8_more_labels.csv`, `round8_dino_backbone.csv` |
| 9 | Do FloodNet and OpenEarthMap help? | OpenEarthMap helps on a 0.3 m stand-in test, FloodNet does not | `ext_r9_summary.csv`, `ext_r9_per_seed.csv` |
| 10 | Does the ml-mangrove loss or a boundary term help? | No clear gain over the default loss | `loss_r10_summary.csv` |
| 11 | Hand labels of one partner zone as training data | Held-out blocks of that zone: 0.293 to 0.675 | `zone_r11_summary.csv` |
| 12 | Agent-labelled tiles of three more zones; class mapping, resolution input, mixing shares | Best mix: zone 15%, agent tiles 30%, 0.3 m drone copies 15% | `agent_r12/iou8*.csv` |
| 13 | The agent tiles relabelled with the final rulebook | Zone 189 blocks 0.699 to 0.714 with the model unchanged | `agent_r13/iou8.csv` |
| 14 | SegFormer-B2 that reads the embedding | As 64 extra input channels it uses the embedding fully | `seglora_r14/summary.csv`, `seg_r14/iou8*.csv`, `seg_r14/ens/` |

Round fourteen on the round-thirteen recipe (drone test / Zone 189 held-out blocks / Zone 190 tiles where both label
versions agree):

| Model | Drone test | Zone 189 | Zone 190 |
|---|---|---|---|
| ResNet18, image only | 0.494 | 0.679 | 0.619 |
| ResNet18 + AlphaEarth (bottleneck, input dropout 0.3) | 0.526 | 0.714 | 0.654 |
| SegFormer-B2, image only | 0.557 | 0.693 | 0.658 |
| SegFormer-B2 + AlphaEarth (input channels, input dropout 0.3) | 0.576 | 0.729 | 0.721 |
| Mean of the six image-only networks (one average) | not scored | 0.714 | 0.689 |
| Mean of the six fused networks (one average) | not scored | 0.738 | 0.749 |

The partner test sets are not fully independent: they come from the same mosaics or the same labelling process as
the training tiles. Zone 190 was never trained on.

### Reproduce rounds eight to fourteen

Environment used: Python 3.11.17, torch 2.14.1 (CUDA 13.0), transformers 4.57.6, numpy 2.4.6, rasterio 1.4.4,
scipy 1.17.1, pyproj 3.7.2, earthengine-api 1.7.49, wandb 0.31.0, one RTX 5090. `requirements-rounds8-14.txt` pins
these. Pretrained weights are downloaded on first use (the torchvision ResNet18 ImageNet weights by URL,
`nvidia/segformer-b2-finetuned-ade-512-512`, and for the backbone test timm's DINOv3 ViT-L/16 SAT-493M).

Data. The drone data and the partner zones are private and are not in this repository. Copy
`config.local.example.yaml` to `config.local.yaml` and set the paths there. The public datasets of round nine
(FloodNet, OpenEarthMap from Zenodo record 7223446) go under `external_dir`. `partner_zones/README.md` lists the files
the partner scripts expect.

Each queue script records the exact training and scoring commands of its round, runs from this folder and takes the
interpreter from `PY` (default `python`). Every training run writes a run file with its settings, seed and confusion
matrices; the report modules build the tables from those files alone, so the tables can be rebuilt without retraining.

```
cd wp/9_drone_fusion         # PYTHONPATH=../../src
# round 8: 24 hand-labelled chunks (config hand_overrides), split within8_r8
python -m fusion.tiles --hand && python -m fusion.fetch_ee --chunks chunks8.json
for s in 0 1 2; do python -m fusion.train8 --split within8_r8 --arm drone --seed $s --out-sub runs8_r8
                   python -m fusion.train8 --split within8_r8 --arm drone_ae --aux-dropout 0.3 --seed $s --out-sub runs8_r8; done
python -m fusion.report_r8             # round8_more_labels.csv
python -m fusion.report_dino           # round8_dino_backbone.csv (runs: train8 --arch dinov3_vitl16_sat --out-sub runs8_dino)
python -m fusion.label_chunks --split within8_r8 --model drone_ae_bottleneck --tag v4ae   # pseudo-labels, written beside the private data
# round 9: outside data
python -m fusion.external convert && python -m fusion.proxy03 --chunks all
bash diag_external/queue_e0_e3.sh; bash diag_external/queue_followup.sh; bash diag_external/queue_e5more.sh
bash diag_external/queue_e4.sh "<ext spec>" <log tag> "<note>"     # the 0.3 m drone copies, see its header
python -m fusion.report_external       # ext_r9_summary.csv, ext_r9_per_seed.csv, ext_r9_exposure*.csv
# round 10: loss comparison
bash diag_loss/queue_loss.sh && python -m fusion.report_loss
# round 11: Zone 189 hand relabel
python -I partner_zones/fetch_ae.py 2024 <zones_dir>/mosaics/Zone_*.tif
python -I partner_zones/build_zone_train.py
bash diag_zone/queue_zone.sh && python -m fusion.report_zone
# round 12: agent-labelled tiles (a to g), tables iou8.csv to iou8_i.csv
python -I partner_zones/build_agent_train.py && python -I partner_zones/build_agent_train_mbox.py
python -I partner_zones/build_agent_train_v2.py && python -I partner_zones/build_agent_test_cons.py
for q in agent agent_b agent_c agent_d agent_e agent_f agent_g; do bash diag_zone/queue_$q.sh; done
python -m fusion.report_agent <tag>
# round 13: guideline 4.2 relabel
python -I partner_zones/build_agent_train_v42.py
bash diag_zone/queue_agent_h.sh && python -m fusion.report_agent13
# round 14: SegFormer
bash diag_zone/queue_seg_lora.sh "0 1 2"; bash diag_zone/queue_seg_lora2.sh; python -m fusion.report_seglora
bash diag_zone/queue_seg8.sh <arm> "0 1 2"; bash diag_zone/queue_res8_drone.sh; bash diag_zone/queue_seg8_eval.sh
python -m fusion.report_seg8 <tag>     # seg_r14/iou8<tag>.csv
python -m fusion.eval_ens --name <label> --out-sub seg_r14/ens results/.../<run>.json ...   # mean of several networks
ZONES_DIR=<zones_dir> bash partner_zones/run_seg14_zones.sh       # the delivered zone maps
```

`diag_building/` and `diag_chm/` hold two side checks (why building IoU fell on the drone chunks after round eight,
and whether a public canopy-height map separates trees from low vegetation), each with its own scripts and tables.

What was checked on 2026-12-25, and what was not. The 20 package tests pass. `report_seg8`, `report_seglora` and
`report_agent13` rebuilt their tables from the run files byte for byte. `partner_zones/predict_ae.py` reproduced the
delivered Zone 190 map on a 2048 px window. Nothing was retrained for this check, so seed-to-seed repeatability of
training is not verified; GPU training here is not bit-exact. The run files of these rounds record commit `de2c10a`
because the code was committed only afterwards. `report_loss`, `report_zone`, `report_external`, `report_r8` and
`report_dino` rewrite their tables in place; the other report modules take a tag and refuse to overwrite.

## Reproduce

```
cd wp/9_drone_fusion         # PYTHONPATH=../../src; machine paths go in config.local.yaml
python -m fusion.tiles                 # 0.1 m tiles and 1 m aggregates (data/, never committed)
python -m fusion.fetch_ee              # AlphaEarth and Sentinel-2 per chunk, flight year and others
python -m fusion.align                 # registration.csv, registration_spread.csv, autocorrelation.csv
python -m fusion.noref                 # noref.csv
python -m fusion.season                # season.csv
python -m fusion.queue main designs    # 108 ResNet18 runs -> results/runs/*.json
python -m fusion.tiles --hand && python -m fusion.fetch_ee --chunks chunks8.json
python -m fusion.queue eight           # 36 8-class runs -> results/runs8/*.json
python -m fusion.missing               # missing.csv
python -m fusion.bench --fetch         # cost_models.csv, cost_data.csv
python -m fusion.queue headline --arm drone_ae --fusion bottleneck --splits loso_la_paz loso_puerto_san_carlos loso_jamaica
python -m fusion.queue headline_fuselr --arm drone_ae --fusion bottleneck --splits loso_la_paz loso_puerto_san_carlos loso_jamaica
python -m fusion.queue dropout headline_multi && python -m fusion.missing --only drop0 multi
python -m fusion.labelcheck            # label_question_*.csv
python -m fusion.shifts                # shift_directions.csv, shift_share.csv
python -m fusion.posthoc               # posthoc.csv
python -m fusion.queue long            # drone and drone + AlphaEarth at 10 epochs
python -m fusion.queue hicks_tile hicks_pixel          # Hicks et al. baseline: tile classifiers, per-pixel form
python -m fusion.missing --only _late_ && python -m fusion.tilescore && python -m fusion.bench_hicks
python -m fusion.report_hicks          # hicks_tile.csv, hicks_controls.csv, tables_hicks.md
python -m fusion.report && python -m fusion.report8    # summary.csv, arms.csv, tables.md, tables8.md, ...
python -m fusion.fetch_ee --years 2017-2025 --inputs ae,s2 --no-off --workers 2 --pause 1   # round five: every year, explicit
python -m fusion.fetch_ee --chunks chunks8.json --years 2017-2025 --inputs ae,s2 --no-off --workers 2 --pause 1
python -m fusion.queue t_offyear t_multi t_aug t_eval  # off-year, multi-year, year-aug 8-class runs; re-scoring by year
python -m fusion.temporal --task change               # temporal_change.csv
python -m fusion.report_temporal       # temporal_*.csv, tables_temporal.md
python -m fusion.queue dropout_designs dropout_designs_05   # FiLM and late, dropout 0.3 and 0.5 -> dropout_designs.csv
python -m fusion.report_dropout        # dropout_designs_summary.csv, tables_dropout.md
python -m fusion.queue r6_fusion8 r6_candidate r6_fusion8_s2   # round six (r6_candidate8 was not run)
python -m fusion.report_r6             # fusion8_designs.csv, fusion_binary_rank.csv, candidate_*.csv, tables_r6.md
python -m fusion.queue r7_dropout8 r7_late05 --budget-h 4.75   # round seven: 8-class dropout runs -> results/runs8_r7/
python -m fusion.report_r7             # fusion8_dropout*.csv, tables_r7.md
python -m fusion.queue r7_early --budget-h 0.85 && python -m fusion.report_r7 --designs early bottleneck film late --suffix _r7b
python -m fusion.wandb_clean
pytest wp/9_drone_fusion/tests         # 20 tests on synthetic data
```

W&B: project `alphaearth-mangrove-paper`, group `wp9`, one run per training run, scalars only.
`results/summary.csv` uses the shared columns (binary runs and the no-drone reference);
`results/summary8.csv` the same columns for the 8-class runs.
