# WP3: drone-label validation

**Question:** do the maps agree with independent hand labels?

## Answer

**Partly, and most of the gap comes from the training labels. The maps find almost all
drone-labelled canopy (recall 0.95-1.00) but, like the GMW v3.0 labels they were trained on, also
mark mud, water and gaps in and beside the stands. Against drone canopy mangrove IoU is 0.43 in
Jamaica and 0.61-0.70 in Baja California Sur; against the v3-based labels the same models score
0.83-0.87.**

**Revised 2026-12-18.** This section first called the gap a difference of target (drone labels
measure canopy, GMW measures extent). What was measured since: GMW v3.0 (25 m) and GMW v4.0
(10 m), both extent maps for 2020, agree with each other at only 0.40-0.71 IoU on these drone
cells, and v4.0 scores 0.70-0.81 IoU against drone canopy where v3.0 scores 0.33-0.61. The same
logistic regression trained on labels rebuilt from v4.0 scores 0.70-0.82 against canopy with the
region held out. Extent against canopy accounts for what is left (v4.0 still marks 300 to 1,593
cells per site with under half canopy), not for the gap reported below. See the addendum.

All numbers below are measured, by `python -m drone_val.score` (commit dfe9bec,
2026-12-16), with the drone fraction threshold at 0.5, the argmax map, the flight-year
embedding and seeds 0-2 (mean ± sd). Full tables: `results/tables.md`.

### Mangrove against the canopy target (pixels the reference map calls unchanged; `mask = stable`)

| site | map | IoU | precision | recall | scored pixels |
|---|---|---|---|---|---|
| Jamaica | logreg, `jamaica` held out | 0.425 ± 0.001 | 0.43 | 0.98 | 19,137 |
| Jamaica | MLP, `jamaica` held out | 0.437 ± 0.022 | | | 19,137 |
| Jamaica | logreg, pooled | 0.428 ± 0.001 | 0.43 | 0.98 | 19,137 |
| Jamaica | **2020 extent label** | 0.411 | | | 15,171 |
| La Paz | logreg, `mexico_pacific` held out | 0.674 ± 0.013 | 0.68 | 1.00 | 3,450 |
| La Paz | MLP, `mexico_pacific` held out | 0.639 ± 0.053 | | | 3,450 |
| La Paz | logreg, pooled | 0.614 ± 0.006 | 0.61 | 1.00 | 3,450 |
| La Paz | **2020 extent label** | 0.616 | | | 2,906 |
| Puerto San Carlos | logreg, `mexico_pacific` held out | 0.694 ± 0.011 | 0.72 | 0.95 | 5,943 |
| Puerto San Carlos | logreg, pooled | 0.660 ± 0.001 | 0.67 | 0.99 | 5,943 |
| Puerto San Carlos | **2020 extent label** | 0.689 | | | 5,361 |

- Year sensitivity at Puerto San Carlos (held-out logreg): 0.716 / 0.694 / 0.709 / 0.721 with
  2017 / 2018 / 2019 / 2020 embeddings; pooled 0.663 / 0.660 / 0.661 / 0.669. The result does
  not depend on the year.
- Without the `stable` mask the IoUs are 0.02-0.07 lower (Jamaica held-out logreg 0.404, La Paz
  0.629, Puerto San Carlos 0.676); the mask keeps 89-95% of pixels.
- The validation-tuned threshold instead of argmax adds 0.01-0.03.
- kNN scores within 0.03 of logreg at every site against canopy (Jamaica 0.413 held out),
  although it is far behind against the extent labels there (0.43 against 0.83).
- Pooled training does not help against canopy: at every site the pooled logreg is level with or
  below the held-out one. Having the region in training makes the map follow the region's extent
  labels more closely.

### Extent labels vs canopy labels (the lead)

On pixels where the 2020 label is defined, threshold 0.5, logreg with the region held out
(`results/attribution.csv`):

| site | pixels | extent label mangrove, canopy < 0.5 | canopy ≥ 0.5, extent label not mangrove | map IoU vs canopy | extent label IoU vs canopy | map IoU vs extent label |
|---|---|---|---|---|---|---|
| Jamaica | 16,042 | 5,783 | 137 | 0.370 | 0.401 | 0.830 |
| La Paz | 3,320 | 960 | 1 | 0.634 | 0.572 | 0.751 |
| Puerto San Carlos | 5,639 | 845 | 29 | 0.707 | 0.665 | 0.825 |

- **The two targets differ in one direction and the maps follow the extent labels.** In Jamaica
  the extent label marks 5,783 pixels mangrove that have under 50% canopy and leaves out 137
  canopy pixels. A model that never saw Jamaica sides with the extent label on 5,393 of those
  5,920 pixels.
- **The canopy labels describe the image.** `drone_val/greenness.py` measures green vegetation
  on the drone image with neither label. Jamaica pixels where extent label and canopy agree are
  90% green; the 4,884 extent-mangrove pixels with under 10% canopy are 12% green, and the drone
  labellers called them 67% bare soil / mud and 27% water (La Paz: 730 pixels, 10% green; Puerto
  San Carlos: 582 pixels, 44% green). The drone mangrove mask is E4E's original hand-drawn mask,
  so it does not depend on the November 2026 relabelling.
- **It is not change between 2020 and the flight.** Applied to the 2020 embeddings the Jamaica
  maps score 0.438 (held out) and 0.445 (pooled) against canopy, within 0.02 of the 2022 scores.
- **Interpretation (revised 2026-12-18).** GMW v3.0 maps mangrove extent at about 25 m and
  marks mud flats, channels and gaps inside and beside stands; the drone labels measure canopy
  (confirmed by Gage). A model trained on v3.0 labels learns v3.0's extent. The embeddings do
  carry the distinction at 10 m: the held-out models side with canopy on 9% of the disputed
  pixels in Jamaica, 43% in La Paz and 37% in Puerto San Carlos.
- **How much is the product and how much the target.** This was first left open ("whether
  GMW's extent is too generous is not something canopy labels can decide"). The 10 m GMW v4.0
  answers part of it: it is also an extent map, it agrees with v3.0 at only 0.40-0.71 IoU on
  these cells, and it is far closer to drone canopy (0.70-0.81 IoU against 0.33-0.61). Most of
  the gap is v3.0, not the definition of extent. The addendum has the numbers; the earlier
  follow-up (`leads/2026-12-16-canopy-supported-labels.md`) repaired the v3.0 labels with NDVI.
- The extent label also masks canopy pixels as "ambiguous": 1,994 of the 4,207 masked Jamaica
  pixels have at least 50% canopy.
- Jamaica is uneven: per chunk, extent-label IoU against canopy runs from 0.05 to 0.84
  (`results/per_chunk.csv`). One chunk that the extent label calls 81% mangrove has 6% canopy.

### Water, buildings, roads

| site | class | logreg, held out | logreg, pooled | 2020 global-product label | drone positives |
|---|---|---|---|---|---|
| Jamaica | water | 0.525 ± 0.007 | 0.496 ± 0.002 | 0.679 | 3,630 |
| Puerto San Carlos | water | 0.826 ± 0.007 | 0.696 ± 0.021 | 0.874 | 1,178 |
| La Paz | water | 0.025 ± 0.008 | 0.000 | 0.000 | 120 |
| Jamaica | building | 0.039 ± 0.006 | 0.046 ± 0.006 | 0.035 | 34 |
| Puerto San Carlos | building | 0.084 ± 0.004 | 0.146 ± 0.006 | 0.161 | 82 |
| Jamaica | road | 0.076 ± 0.007 | 0.087 ± 0.005 | 0.093 | 216 |
| Puerto San Carlos | road | 0.154 ± 0.005 | 0.069 ± 0.007 | 0.064 | 417 |
| Jamaica | building + road | 0.106 ± 0.018 | 0.128 ± 0.008 | 0.130 | 258 |
| Puerto San Carlos | building + road | 0.238 ± 0.004 | 0.163 ± 0.006 | 0.162 | 526 |

- **Water** (intertidal pixels excluded): precision is 0.99-1.00 everywhere; the maps miss water
  (recall 0.50-0.83). What the map calls water is water; the drone water it misses is mostly
  called mangrove (46% of water-dominated drone pixels in Jamaica, 18% in Puerto San Carlos, all
  masks; the 2020 label calls 25% and 11% of them mangrove; `results/confusion.csv`). This is the
  extent-versus-canopy difference seen from the water side: channels inside a stand are extent. The exclusion matters: with
  intertidal pixels left in, IoU is 0.05-0.14 lower in Jamaica and Puerto San Carlos. La Paz has
  only 120 water pixels left after the exclusion, in a lagoon the products call seasonal or
  tidal; its water score carries no weight.
- **Buildings and roads** are scored against built-up, the only class available. IoU is under
  0.25 everywhere. Drone positives are few (no buildings or roads at all in the La Paz chunk).
  The 2020 labels are as poor as the maps, so this is mostly a limit of the built-up label
  (WorldCover or GHSL ≥ 50%), not of the models.

### Narrow roads

Road pixels are split by road width measured on the drone labels: narrow = road under 10 m wide.
Share of pixels mapped built-up, logreg (`results/narrow_roads.csv`):

| site | pixels | n | held out | pooled | 2020 label |
|---|---|---|---|---|---|
| Jamaica | narrow road ≥ 10% of the pixel | 724 | 0.25 | 0.31 | 0.54 |
| Jamaica | narrow road ≥ 50% | 212 | 0.20 | 0.28 | 0.50 |
| Jamaica | no road or building | 19,138 | 0.004 | 0.006 | 0.018 |
| Puerto San Carlos | narrow road ≥ 10% | 590 | 0.26 | 0.12 | 0.09 |
| Puerto San Carlos | wide road ≥ 10% | 368 | 0.47 | 0.17 | 0.15 |
| Puerto San Carlos | no road or building | 4,866 | 0.039 | 0.014 | 0.011 |

- In Jamaica 93-98% of road area is narrow (4 or 5 pixels have wide road, too few to score).
- A narrow road is mapped built-up in a fifth to a third of its pixels, against under 1% of
  pixels with no road, so the embeddings do respond to roads narrower than a pixel, but most
  narrow-road pixels are missed.
- In Puerto San Carlos wide roads are found about twice as often as narrow ones (0.47 vs 0.26,
  held out).

### Fraction-cover MAE per site

Mean absolute error between predicted class probability and drone fraction (logreg, region held
out; `results/fraction_mae.csv` has every model, the hard-map MAE and the bias):

| site | mangrove | water | building | road | mean drone mangrove fraction | mangrove bias |
|---|---|---|---|---|---|---|
| Jamaica | 0.389 | 0.117 | 0.018 | 0.021 | 0.314 | +0.376 |
| La Paz | 0.200 | 0.051 | 0.004 | 0.004 | 0.460 | +0.173 |
| Puerto San Carlos | 0.134 | 0.056 | 0.111 | 0.135 | 0.330 | +0.069 |

The 2020 label's own hard-map mangrove MAE is 0.374 (Jamaica), 0.277 (La Paz) and 0.148 (Puerto
San Carlos). Nearly all of the mangrove difference is in one direction: in Jamaica the map's mangrove area
is more than twice the canopy area (0.72 of pixels against a mean canopy cover of 0.31).

### Fraction threshold: recommend 0.5

| Jamaica, logreg held out | 0.3 | 0.5 | 0.7 |
|---|---|---|---|
| mangrove IoU | 0.475 | 0.425 | 0.377 |
| water IoU | 0.479 | 0.525 | 0.573 |
| share of pixels that are mangrove positives | 0.352 | 0.313 | 0.277 |

- **0.5 keeps area unbiased.** At 0.5 the share of positive pixels equals the mean fractional
  cover (mangrove 0.313 vs 0.314, water 0.220 vs 0.223 in Jamaica), so a 0.5 map has the same
  area as the drone labels. 0.3 inflates the truth area by 12% and 0.7 shrinks it by 12%.
- **Results move by about ±0.05 IoU and no conclusion changes.** Mangrove IoU falls with the
  threshold (the maps mark more than canopy, so a stricter truth leaves more false positives) and water IoU
  rises (the maps under-map water). The spread from 0.3 to 0.7 is 0.08-0.12 IoU for mangrove and
  0.05-0.09 for water. The ranking of sites and the map-vs-label comparison are the same at all three.
- Buildings and roads depend most on the threshold (IoU roughly halves from 0.3 to 0.5), since
  few pixels are mostly road. For those, read the 0.3 rows and the narrow-road table.

### Checks and caveats

- **Registration.** Moving the map by whole pixels does not raise mangrove IoU in Jamaica or La
  Paz (best shift within 0.003 of no shift). In Puerto San Carlos a shift of one pixel east and
  north gains 0.02-0.03, so that orthomosaic may sit up to 10 m off; its scores are slightly
  pessimistic.
- **README contradiction.** These fits score 0.828 ± 0.009 mangrove IoU on the 2020 labels with
  Jamaica held out (logreg), where the README table and `results/model_comparison/pixel_logreg`
  give 0.58. kNN (0.425 vs 0.433) and MLP (0.766 vs 0.786) agree with the repo. The chips are a
  fresh extraction and the 11 regions here include `mexico_pacific`; which of these moved logreg
  is not established. See the question in the PR.
- **The "unchanged" mask comes from a map under test.** The `stable` mask is defined by the
  pooled logreg's own year-to-year agreement, so it removes pixels where that map is unsure and
  flatters the maps. Unmasked scores are 0.02-0.07 lower and are in every table.
- **One annotator, few sites.** 13 chunks at three sites; the La Paz result rests on one chunk.
- **Canopy vs extent.** The drone labels measure canopy at flight time and GMW maps extent, so
  the mangrove scores above are agreement with canopy. They are not by themselves a test of an
  extent map; the comparison of GMW v3.0 with v4.0 in the addendum is what shows v3.0 over-maps.
- Models scored are the per-pixel ones (logreg, MLP, kNN). FCN and SegFormer were not run.

## Lead: canopy-supported training labels

Lead note: `leads/2026-12-16-canopy-supported-labels.md`. Code: `drone_val/canopy.py`. Tables:
`results/canopy/tables.md`. All numbers measured; 13 chunks at three sites, one of them (La
Paz) a single chunk.

**Result: dropping or relabelling the training pixels that the extent label calls mangrove but
that have low Sentinel-2 NDVI moves the maps toward the canopy target at every site, with a small
cost against the extent labels. At the threshold fixed in advance (NDVI 0.2) it closes part of
the gap; it does not close it.**

**Setup.**
- Canopy signal: NDVI of the 2020 Sentinel-2 annual median (Cloud Score+ masked), on the shared
  chip grids, pulled by WP1 and read from its folder. Global, and independent of the drone data.
- Threshold: 0.2, fixed before any model was scored against drone labels (commit f1f2d9e,
  `results/canopy/threshold.json`). Rule: the NDVI value that best separates label-mangrove
  pixels from label water, tidal flat, seasonal water and barren pixels (maximum Youden J, 0.90)
  on the seed-0 training pixels of all 11 regions.
- Pixels that fail (label mangrove, NDVI < 0.2): variant `mask` drops them from training;
  variant `relabel` makes them water if MNDWI > 0 and tidal flat otherwise.
- How many fail: 0.8% (Papua) to 16% (Mekong) of a region's label-mangrove training pixels;
  7% in Jamaica, 5% in `mexico_pacific` (`results/canopy/label_effect.csv`).
- Models: logreg and a regularized pixel MLP (128-64, BatchNorm, dropout 0.1; my own
  implementation on sampled pixels, not the repo's `train-seg` run), 30,000 pixels per training
  region, seeds 0-2. The `original` rows are refits under this lead's sampling and agree with the
  main results (Jamaica held-out logreg 0.424 here, 0.425 above).
- Targets: **canopy** = drone mangrove fraction ≥ 0.5 (`stable` mask); **extent** = the original
  2020 labels on 100,000 pixels of the held-out region's chips.

**Region held out, NDVI 0.2 (mean over seeds 0-2):**

| site | model | canopy IoU: original | mask | relabel | extent IoU: original | mask | relabel |
|---|---|---|---|---|---|---|---|
| Jamaica | logreg | 0.424 | 0.460 | 0.658 | 0.827 | 0.826 | 0.805 |
| Jamaica | MLP | 0.443 | 0.494 | 0.661 | 0.815 | 0.816 | 0.795 |
| La Paz | logreg | 0.655 | 0.754 | 0.745 | 0.870 | 0.847 | 0.859 |
| La Paz | MLP | 0.655 | 0.705 | 0.729 | 0.890 | 0.909 | 0.903 |
| Puerto San Carlos | logreg | 0.680 | 0.743 | 0.735 | 0.870 | 0.847 | 0.859 |
| Puerto San Carlos | MLP | 0.706 | 0.701 | 0.714 | 0.890 | 0.909 | 0.903 |

(The two Mexican sites share one held-out region, so their extent columns are the same numbers.)

- **Gain against canopy:** +0.04 to +0.10 IoU with `mask` (one exception: the MLP at Puerto San
  Carlos, −0.005, inside its seed spread of 0.03). With `relabel`, +0.22 to +0.23 in Jamaica and
  +0.01 to +0.09 at the Mexican sites.
- **Cost against extent:** from +0.02 to −0.02 IoU on the held-out region's chips.
- **Where the gain comes from:** precision. Jamaica held-out logreg precision goes 0.43 → 0.46
  (`mask`) → 0.67 (`relabel`) while recall stays at 0.98.
- **Relabelling matters most in Jamaica.** Masking only removes the low-NDVI examples; relabelling
  tells the model what they are. On the Jamaica drone pixels the relabelled model's agreement
  with the extent label falls from 0.83 to 0.56 IoU, the mirror image of its canopy gain.
- **Pooled models gain less** than held-out ones at the Mexican sites (logreg `mask`: +0.03 La
  Paz, +0.02 Puerto San Carlos) and the same in Jamaica (+0.04; `relabel` +0.22). Pooled extent
  IoU on validation blocks: 0.923 → 0.923 (`mask`) → 0.910 (`relabel`) for logreg.
- **Mangrove fraction-cover MAE** (held-out logreg): Jamaica 0.394 → 0.320 → 0.168; La Paz
  0.219 → 0.140 → 0.137; Puerto San Carlos 0.140 → 0.107 → 0.108 (original → mask → relabel).
- **Water** (held-out logreg, intertidal excluded): Jamaica 0.513 → 0.541 → 0.657; Puerto San
  Carlos 0.826 → 0.833 → 0.792.

**Sensitivity to the NDVI threshold (reported after the fact; not used to choose 0.2).**
`mask` variant, held-out logreg, canopy IoU / extent IoU:

| site | original | 0.2 (fixed) | 0.3 | 0.4 | 0.5 |
|---|---|---|---|---|---|
| Jamaica | 0.424 / 0.827 | 0.460 / 0.826 | 0.489 / 0.824 | 0.573 / 0.820 | 0.659 / 0.815 |
| La Paz | 0.655 / 0.870 | 0.754 / 0.847 | 0.776 / 0.843 | 0.789 / 0.842 | 0.804 / 0.834 |
| Puerto San Carlos | 0.680 / 0.870 | 0.743 / 0.847 | 0.750 / 0.843 | 0.762 / 0.842 | 0.772 / 0.834 |

Canopy IoU rises with the threshold at every site and extent IoU falls by 0.01-0.04. The
threshold chosen in advance is the most cautious of the four. A higher one would have scored
better against canopy, but picking it from this table would be tuning on the test sites; it would
need its own rule or other canopy labels.

**What this does and does not show.**
- It shows that the extent-versus-canopy gap is partly learnable from a global canopy signal:
  the embeddings carry the distinction, and the label decides which side the map takes.
- It does not show that GMW's extent is wrong, and canopy labels cannot show that.
- Even the best row leaves Jamaica at 0.66 IoU against canopy. Three sites, 13 chunks.
- Not run: the per-pixel FCN and SegFormer. The FCN trains through `train-seg` on whole chips;
  retraining it on modified labels needs a relabelled copy of all 3,300 chips. The regularized
  pixel MLP is the same kind of model (per pixel, 64 inputs).
- Whether the paper reports against extent, canopy or both is not decided here.

Reproduce (after the main steps):

```bash
python -m drone_val.canopy sample      # data/canopy/samples_s*.npz (reads WP1's S2 chips; --s2-dir)
python -m drone_val.canopy threshold   # results/canopy/threshold.json, label_effect.csv; no drone data
python -m drone_val.canopy run         # results/canopy/canopy_detail.csv, extent_detail.csv; W&B group wp3
python -m drone_val.canopy report > results/canopy/tables.md
```

## Addendum (2026-12-18): GMW v4.0 and a 30 m canopy-cover product on the same cells

Lead note: `leads/2026-12-18-gmw-v4-and-canopy-cover.md`. Code: `drone_val/products.py`. Tables:
`results/products/tables.md`. All numbers measured; nothing was trained, so there is no W&B run.

**Reading.** GMW v4.0 is far closer to the drone canopy than GMW v3.0 at all three sites (IoU
0.70 against 0.33 in Jamaica, 0.81 against 0.50 at La Paz, 0.78 against 0.61 at Puerto San
Carlos), because it marks far fewer cells without canopy (precision 0.77-0.84 against 0.41-0.67)
and also finds more of the canopy (recall 0.89-0.96 against 0.65-0.86). It beats the embedding
maps trained on v3-based labels at every site (0.40-0.68), is level with the Sentinel-2 NDVI rule
in Jamaica, above it at La Paz and below it at Puerto San Carlos, and the NDVI rule inside v4.0
scores within 0.02 of the NDVI rule inside the embedding map (0.65-0.85 against 0.65-0.86).

**What was scored before.** Every "GMW" or "2020 extent label" number above and in WP8 is GMW
**v3.0, 2020 epoch, about 25 m** (0.000222°, L-band radar and Landsat), read from the Earth
Engine community copy `projects/sat-io/open-datasets/GMW/extent/GMW_V3`, image `gmw_v3_2020`,
and put on the 10 m grid by nearest neighbour. No 10 m GMW had been scored.

**Mangrove IoU against drone canopy ≥ 0.5: all fully covered cells / `stable` cells.** The same
cells for every row of a site (20,249 / 19,137 Jamaica, 3,880 / 3,450 La Paz, 6,305 / 5,943
Puerto San Carlos). Embedding rows are the mean over seeds 0-2; the others have no seed.

| map | Jamaica | La Paz | Puerto San Carlos |
|---|---|---|---|
| GMW v3.0 2020 extent, 25 m | 0.334 / 0.341 | 0.504 / 0.538 | 0.607 / 0.630 |
| **GMW v4.0 2020 extent, 10 m** | **0.701 / 0.710** | **0.810 / 0.811** | **0.778 / 0.789** |
| AlphaEarth logreg, region held out | 0.404 / 0.425 | 0.629 / 0.674 | 0.676 / 0.694 |
| AlphaEarth logreg, pooled | 0.410 / 0.428 | 0.540 / 0.614 | 0.607 / 0.660 |
| Sentinel-2 NDVI rule alone | 0.708 / 0.728 | 0.647 / 0.648 | 0.857 / 0.868 |
| GMW v3.0 and NDVI rule | 0.564 / 0.571 | 0.596 / 0.596 | 0.765 / 0.775 |
| GMW v4.0 and NDVI rule | 0.773 / 0.784 | 0.647 / 0.648 | 0.846 / 0.858 |
| AlphaEarth logreg held out and NDVI rule | 0.770 / 0.792 | 0.646 / 0.647 | 0.828 / 0.842 |
| AlphaEarth logreg pooled and NDVI rule | 0.777 / 0.795 | 0.647 / 0.648 | 0.856 / 0.868 |
| Canopy cover ≥ 50%, flight year, 30 m | 0.621 / 0.633 | 0.599 / 0.600 | 0.715 / 0.727 |
| Canopy cover ≥ 50%, flight year, inside GMW v4.0 | 0.698 / 0.708 | 0.609 / 0.609 | 0.731 / 0.742 |
| Canopy cover ≥ 50%, 2020, 30 m | 0.634 / 0.640 | 0.548 / 0.550 | 0.730 / 0.742 |

Precision / recall / balanced accuracy on all cells (`results/products/product_scores.csv` has
every row, the 0.3 and 0.7 thresholds and the cells where the training label is defined):

| map | Jamaica | La Paz | Puerto San Carlos |
|---|---|---|---|
| GMW v3.0 2020 | 0.41 / 0.65 / 0.62 | 0.57 / 0.81 / 0.70 | 0.67 / 0.86 / 0.83 |
| GMW v4.0 2020 | 0.77 / 0.89 / 0.89 | 0.84 / 0.96 / 0.92 | 0.82 / 0.94 / 0.92 |
| AlphaEarth logreg, region held out | 0.41 / 0.97 / 0.68 | 0.63 / 1.00 / 0.80 | 0.71 / 0.93 / 0.88 |
| Sentinel-2 NDVI rule alone | 0.72 / 0.98 / 0.91 | 0.98 / 0.66 / 0.82 | 0.92 / 0.93 / 0.94 |
| Canopy cover ≥ 50%, flight year | 0.69 / 0.86 / 0.85 | 0.91 / 0.63 / 0.80 | 0.88 / 0.79 / 0.87 |

**Extent against canopy, both ways** (all cells, `results/products/extent_agreement.csv`):

| site | map | IoU vs canopy | IoU vs GMW v3.0 extent | mapped, canopy < 0.5 | canopy ≥ 0.5, not mapped |
|---|---|---|---|---|---|
| Jamaica | GMW v3.0 | 0.334 | | 5,783 | 2,131 |
| Jamaica | GMW v4.0 | 0.701 | 0.404 | 1,593 | 703 |
| Jamaica | AlphaEarth logreg, held out | 0.404 | 0.613 | 8,600 | 163 |
| La Paz | GMW v3.0 | 0.504 | | 960 | 304 |
| La Paz | GMW v4.0 | 0.810 | 0.593 | 300 | 58 |
| La Paz | AlphaEarth logreg, held out | 0.629 | 0.623 | 928 | 6 |
| Puerto San Carlos | GMW v3.0 | 0.607 | | 845 | 276 |
| Puerto San Carlos | GMW v4.0 | 0.778 | 0.708 | 421 | 118 |
| Puerto San Carlos | AlphaEarth logreg, held out | 0.676 | 0.723 | 755 | 142 |

- **The two GMW versions disagree with each other** (IoU 0.40 in Jamaica, 0.59 at La Paz, 0.71
  at Puerto San Carlos), and v4.0 is the one that follows the canopy. Both are extent products,
  so the gap between v3.0 and the drone labels reported above is not only extent against canopy:
  much of it is v3.0 itself. The caveat still holds for what is left: v4.0 marks 300 to 1,593
  cells per site that are under half canopy.
- **Canopy-fraction error** (mean absolute error against the drone mangrove fraction, all
  cells): GMW v4.0 as 0/1 0.123 / 0.109 / 0.092 (Jamaica / La Paz / Puerto San Carlos), GMW
  v3.0 0.394 / 0.327 / 0.182, the canopy-cover product of the flight year 0.213 / 0.206 / 0.143,
  and 0.114 / 0.174 / 0.120 when set to zero outside GMW v4.0.
- **The 30 m canopy-cover product** (Zhang et al. 2026, CGMD-AFCC30) sits between the two GMW
  versions: above v3.0 everywhere, below v4.0 everywhere, below the NDVI rule at every site. It
  is conservative in Baja (precision 0.88-0.91, recall 0.63-0.79).

**Data and grid.**
- GMW v4.0: Bunting et al. (2024), "Global Mangrove Watch: Annual Mangrove Extent", Zenodo
  doi:10.5281/zenodo.12756047, version 4.0.19, published 2024-07-17, CC BY 4.0. One layer,
  2020, from Sentinel-2. Tiles are 1° GeoTIFFs in EPSG:4326 with 0.0001° pixels (about 11 m
  north-south and 10.1-10.6 m east-west at these sites); 1 = mangrove.
- Canopy cover: Zhang et al. (2026), CGMD-AFCC30, Zenodo doi:10.5281/zenodo.18732598 (the
  2012-2023 part of doi:10.5281/zenodo.18496588), CC BY 4.0. Annual, from Landsat, 1° GeoTIFFs
  in EPSG:4326 with 0.00026949° pixels (30 m), percent canopy. Scored for the flight year
  (2022 Jamaica, 2018 Mexico) and for 2020.
- Both were read from Zenodo with HTTP range requests, so only the 1° tiles over the sites (three
  for GMW v4.0, six for canopy cover) were downloaded, about 34 MB read in all, into the gitignored
  `data/products/`. Earth Engine was not used for either product.
- **Grid difference, handled by nearest neighbour.** The drone cells are on the embeddings' UTM
  10 m grid and both products are in geographic coordinates. Each cell takes the value of the
  product pixel that contains the cell's centre; nothing is averaged or resampled. This is how
  GMW v3.0 was put on the grid. A 30 m canopy pixel answers for about nine cells.
- Registration: moving GMW v4.0 by one cell changes IoU by 0.002 in Jamaica, 0.000 at La Paz
  and 0.013 at Puerto San Carlos (east and north, the same direction as the embedding maps
  there), `results/products/shift_check.csv`.
- The NDVI rule is WP8's: mean Sentinel-2 NDVI of the flight year at or above the threshold
  fitted on the other drone sites (0.324 Jamaica, 0.417 La Paz, 0.373 Puerto San Carlos; read
  from WP8's cache and `drone_threshold.json`). It uses drone labels from other sites, so it is
  not label-free. The embedding rows are this package's logreg models, unchanged.

**Caveats.**
- GMW v4.0 is a 2020 map; the flights were in 2018 and 2022. The embedding rows use the flight
  year.
- The canopy-cover record advises masking with the authors' annual extent. That layer is a
  0.5 GB global shapefile per year and was not downloaded; GMW v4.0 was used as the mask.
- Whether any E4E label reached GMW v4.0's reference samples was not checked.
- Three sites, 13 chunks; La Paz is one chunk. The `stable` cells come from an embedding map.
- The embedding rows above are the models trained on v3-based labels; the refit on v4.0 labels
  follows.

Reproduce (after the main steps; the NDVI rows need WP8's cache, paths in `config.yaml`):

```bash
python -m drone_val.products fetch     # data/products/ (Zenodo tiles), results/products/sources.json
python -m drone_val.products score     # results/products/*.csv
python -m drone_val.products report > results/products/tables.md
```

### Refit on labels rebuilt from GMW v4.0

Code: `drone_val/refit_v4.py`. Tables: `results/products_v4labels/tables.md`. Measured; 18
logistic-regression fits, each a W&B run in group `wp3`.

**Reading.** A logistic regression on AlphaEarth trained on v4.0 labels, with the site's region
held out, matches GMW v4.0 itself against drone canopy in Jamaica (0.699 against 0.701) and at
La Paz (0.820 against 0.810) and falls 0.03 short at Puerto San Carlos (0.746 against 0.778); it
does not beat v4.0 by more than 0.01 anywhere. That holds only when the pixels that v3.0 alone
calls mangrove stay in training as not mangrove: with those pixels left out, Jamaica reaches 0.51.

**Labels.** GMW v4.0 was put on all 3,300 shared chips (`leads/label_product/`, nearest
neighbour on each chip's UTM grid). The source layers of the other ten classes are not on disk
and Earth Engine is in restricted mode, so the v4.0 label is the v3-based label with the mangrove
class replaced: mangrove where v4.0 says so, the old class elsewhere, masked where the old label
was masked and v4.0 is not mangrove. Pixels that only v3.0 calls mangrove (2.2 million of 48.6
million defined chip pixels) have no known class, hence two variants:
- `v4 labels, v3-only left out`: those pixels are dropped from training.
- `v4 labels, v3-only kept`: they are kept as a twelfth class, "not mangrove, class unknown".

Everything else is `train_models.py` unchanged: same sampler, splits, seeds 0-2, scikit-learn
logistic regression, flight-year embedding, argmax map. The package has no Sentinel composite
logistic regression, so none was refit here (the benchmark lead below has one).

**Mangrove IoU against drone canopy ≥ 0.5, all cells / `stable` cells; precision / recall on all
cells.** Same cells as the table above; mean over seeds 0-2.

| map | Jamaica | La Paz | Puerto San Carlos |
|---|---|---|---|
| GMW v4.0 2020 itself | 0.701 / 0.710; 0.77 / 0.89 | 0.810 / 0.811; 0.84 / 0.96 | 0.778 / 0.789; 0.82 / 0.94 |
| logreg, v3-based labels, region held out | 0.404 / 0.425; 0.41 / 0.97 | 0.629 / 0.674; 0.63 / 1.00 | 0.676 / 0.694; 0.71 / 0.93 |
| logreg, v4 labels, v3-only left out, held out | 0.505 / 0.512; 0.51 / 0.97 | 0.789 / 0.789; 0.80 / 0.98 | 0.739 / 0.752; 0.81 / 0.89 |
| **logreg, v4 labels, v3-only kept, held out** | **0.699 / 0.709**; 0.74 / 0.93 | **0.820 / 0.821**; 0.84 / 0.97 | **0.746 / 0.758**; 0.84 / 0.87 |
| logreg, v3-based labels, pooled | 0.410 / 0.428; 0.41 / 0.98 | 0.540 / 0.614; 0.54 / 1.00 | 0.606 / 0.660; 0.62 / 0.98 |
| logreg, v4 labels, v3-only left out, pooled | 0.519 / 0.524; 0.53 / 0.97 | 0.676 / 0.678; 0.68 / 1.00 | 0.689 / 0.700; 0.71 / 0.96 |
| logreg, v4 labels, v3-only kept, pooled | 0.694 / 0.703; 0.73 / 0.93 | 0.765 / 0.765; 0.77 / 1.00 | 0.723 / 0.734; 0.76 / 0.93 |
| logreg, v4 labels (v3-only kept), held out, and NDVI rule | 0.782 / 0.794 | 0.647 / 0.647 | 0.802 / 0.816 |

- Seed spread is 0.002-0.006 for the `v3-only kept` rows and up to 0.03 in Jamaica for the
  `left out` rows.
- The refit map follows v4.0: its IoU with the GMW v4.0 extent on these cells is 0.82 / 0.90 /
  0.86 (held out, `v3-only kept`), where the v3-trained map has 0.48 / 0.71 / 0.81.
- Why the variant matters: with the v3-only pixels dropped, nothing in training says that the
  ground between the two extents is not mangrove, and the model fills it in (Jamaica: 5,599
  cells mapped with under half canopy, against 2,011 with the pixels kept and 8,600 for the
  v3-trained map).
- Pooled training is again no better than held out against canopy.
- With the NDVI rule on top, the label product stops mattering (within 0.03 of the v3-trained
  rows at every site).
- Against the v4.0 labels of its own held-out region the refit scores 0.88 (Jamaica) and 0.91
  (`mexico_pacific`) with `v3-only kept` (`results/products_v4labels/train_metrics_v4n.csv`).
- The earlier NDVI `relabel` variant on v3.0 labels reached 0.658 in Jamaica and 0.745 / 0.735
  in Baja (held-out logreg, `stable` cells); v4.0 labels give 0.709 / 0.821 / 0.758 there.

```bash
python -m leads.label_product.lp fetch               # GMW v4.0 on the shared chips (from wp/3_drone)
python -m drone_val.refit_v4                         # v3-only left out -> data/models_v4labels/
python -m drone_val.refit_v4 --variant v4n           # v3-only kept
python -m drone_val.products score --model-dirs models models_v4labels --results-dir results/products_v4labels
python -m drone_val.products report --results-dir results/products_v4labels > results/products_v4labels/tables.md
```

### Does the benchmark depend on the label product?

Outside this package's subject, so it has its own folder, README, tests and results:
`leads/label_product/`. In short: on the 11 regions' chips GMW v3.0 and v4.0 agree at 0.74-0.96
IoU where the v3-based label is defined; AlphaEarth stays ahead of the Sentinel-2 + Sentinel-1
composite for logistic regression under v4.0 labels, by 0.006-0.016 instead of 0.025; Jamaica
stops being a hard region and Papua does not.

## What was scored

**Truth.** E4E's hand-relabelled 0.1 m drone orthomosaic labels (private, read from
`A:\Drone_Data\0_1m_relabelled`; path is a parameter of every script). The pixel values match
`LABEL_KEY.txt`: every scored file holds only values 0-8, and the class table embedded in the
files equals the key. Value counts per file are in `results/label_inventory.csv`.

One label file is scored per chunk: `labels_merged.tif` (the hand relabel with E4E's original
hand-drawn mangrove mask burned in, as the key describes), or `labels_final_v2.tif` for the one
chunk exported after the merge. The other files in a chunk folder (old 0/1/255 mangrove masks,
earlier relabel versions, a v2 pseudo-label copy) are listed in the inventory and not scored.
Nothing under `0_1m` (pseudo-labels) is used.

**Sites**, assigned from each chunk's CRS and footprint, cross-checked with the names:

| site | chunks scored | flight | embedding year | held-out region | fully covered 10 m pixels |
|---|---|---|---|---|---|
| Jamaica | 10 | March 2022 | 2022 | `jamaica` | 20,249 |
| La Paz | 1 | July 2018 | 2018 | `mexico_pacific` | 3,880 |
| Puerto San Carlos | 2 | May 2018 | 2018 | `mexico_pacific` | 6,305 |

- No relabelled chunk is on the duplicates list in `_info.txt`.
- La Paz lies about 3 km south of the `mexico_pacific` box (south edge 24.2° N), so no training
  chip covers it under either split; "pooled" there means the region is in training, not the lagoon.
- Flight dates for all three sites are known only from E4E's file and folder names (the spec
  gives March 2022 for Jamaica and July 2018 for La Paz; the Puerto San Carlos mask files carry
  May 2018).
- Puerto San Carlos is in Magdalena Bay, inside the `mexico_pacific` box. Three relabelled chunk
  folders are georeferenced there; two hold labels and are scored, one holds only an empty
  (0-byte) relabel file. 2017 and 2019 embeddings are scored too (`extra_years` in `config.yaml`).
- Two more chunk folders sit directly under `A:\Drone_Data`, outside `0_1m_relabelled`; they are
  not scored.

**Class mapping** (from `LABEL_KEY.txt`; `drone_val/common.py`):

| scored class | drone classes (truth) | map classes counted as positive |
|---|---|---|
| mangrove | 1 mangrove | 1 mangrove |
| water (permanent) | 4 water | 4 water (JRC ≥ 10 months); 5 seasonal water is not a positive |
| building | 6 building | 6 built-up |
| road | 7 road / impervious | 6 built-up |
| impervious | 6 building + 7 road / impervious | 6 built-up |

The 11-class map has no road class, so built-up is the only class that can answer for roads,
buildings or both. Drone classes 2 other tree, 3 low vegetation, 5 bare soil / mud and 8 car are
not scored as targets; they appear in `results/confusion.csv`.

**Aggregation.** The embeddings are stored in UTM with pixel edges on multiples of 10 m
(checked per site against the collection's projection), and every chunk is in the same UTM zone
as the embeddings over it (EPSG:32618 Jamaica, EPSG:32612 Mexico), so nothing is reprojected or
resampled. Each drone pixel goes to the 10 m pixel containing its centre; class fractions are
counts / 10,000. A 10 m pixel is scored only if all 10,000 of its drone pixels exist and are
labelled (value 1-8). Pixels covered by two overlapping chunks are counted once.
`results/shift_check.csv` moves the map by whole pixels as a registration check.

**Maps.** Per-pixel models from the repo (`mangrove_embed.pixel`): logistic regression, the
128-64 MLP and kNN (k = 5), seeds 0-2 (kNN votes are computed on the GPU in `score.py`,
identical to scikit-learn's), trained on the shared **2020** chips (2020 embeddings,
2020 labels from the global products) and applied unchanged to the flight-year embeddings
(2022 Jamaica, 2018 Mexico). Splits: `holdout_<region>` (the site's region left out) and
`pooled` (all 11 regions). The prediction is the argmax class; for mangrove the
validation-tuned probability threshold is reported too (`decision = tuned`).

**Fraction thresholds.** A 10 m pixel is a positive for a class when its drone fraction is
≥ 0.3, 0.5 or 0.7.

**Masks.** Both are explicit and every table also has the unmasked (`mask = all`) rows.

- `stable` (mangrove unchanged between flight and embedding year): the reference map, pooled
  logistic regression seed 0, gives the same mangrove / not-mangrove answer on the embeddings of
  the year before, the flight year and the year after (2021-2023 Jamaica, 2017-2019 Mexico).
  The mask is built from a map under test, so it removes pixels where maps are unsure and
  flatters the maps slightly; compare with `mask = all`.
- `no_intertidal` (water only): drops pixels that JRC Global Surface Water calls seasonal
  (water 1-9 months a year), that GWL_FCS30 calls tidal flat in the flight year, or that the 2020
  training label calls tidal flat or seasonal water. A drone flight sees one tide stage; these
  are the pixels where "water" depends on it.

**The training labels themselves** (mangrove extent, from GMW v3) are scored the same way (`model = labels_2020`, and
`labels_2018` at the Mexican sites), on the pixels where the label is defined (the label masks
"ambiguous" pixels and pixels outside the coastal zone).

## Reproduce

From the repo root, on the machine that holds the drone data (commit dfe9bec, 2026-12-16):

```bash
export PYTHONPATH="$PWD/src"        # the package is not installed
cd wp/3_drone
python -m drone_val.inventory       # results/label_inventory.csv
python -m drone_val.aggregate       # data/agg/ (private), results/aggregation.csv
python -m drone_val.fetch_ee        # data/ee/ (embeddings 2017-2023 and label-source layers per chunk)
python -m drone_val.train_models    # data/models/, results/train_metrics.csv, W&B group wp3
python -m drone_val.score           # every other table in results/
python -m drone_val.greenness       # results/lead_label_disagreement.csv
python -m drone_val.report > results/tables.md
pytest wp/3_drone                   # from the repo root; synthetic rasters only
```

Paths are in `config.yaml` (`labels_dir`, `label_key`, `shared_data_dir`) and can be overridden
with `--labels-dir`, `--label-key`, `--chips-dir`, `--data-dir`. `run_all.sh` runs the six steps.

## Files

| file | content |
|---|---|
| `results/tables.md` | every table below in full, generated by `drone_val/report.py` |
| `results/summary.csv` | team format: one row per model, seed, split, site and metric (primary masks, flight-year embedding) |
| `results/iou_by_threshold.csv` | mean and sd over seeds: IoU, precision, recall, balanced accuracy per class, threshold, mask, split, embedding year |
| `results/detail.csv` | the per-seed rows behind it |
| `results/fraction_mae.csv` | fraction-cover MAE and bias per site and class |
| `results/narrow_roads.csv` | built-up rate on narrow-road vs wide-road pixels |
| `results/attribution.csv` | mangrove: map vs canopy, extent label vs canopy, map vs extent label |
| `results/confusion.csv` | drone dominant class vs label class and vs predicted class |
| `results/per_chunk.csv` | mangrove IoU per chunk |
| `results/shift_check.csv` | registration check |
| `results/scored_pixels.csv`, `results/aggregation.csv` | pixel counts per mask and per chunk |
| `results/label_inventory.csv` | value counts and key check per label file |
| `results/train_metrics.csv` | each fitted model's score on the 2020 labels |
| `results/lead_label_disagreement.csv` | lead: label vs drone disagreement checked on the drone image |
| `results/products/product_scores.csv`, `product_detail.csv` | addendum: GMW v3.0, GMW v4.0, canopy cover, embedding maps and NDVI rule on the same cells (mean over seeds, and per seed) |
| `results/products/extent_agreement.csv`, `shift_check.csv` | addendum: each map against canopy and against the v3.0 extent; registration check |
| `results/products/summary.csv`, `tables.md`, `sources.json` | addendum: team-format rows, generated tables, Zenodo records and tiles used |
| `results/products_v4labels/` | addendum: the same tables with the logreg refit on GMW v4.0 labels added; `train_metrics.csv` (v3-only left out) and `train_metrics_v4n.csv` (kept) |
| `leads/label_product/` | lead: GMW v3.0 against v4.0 on the 11 regions' chips and LORO under each label product |

Nothing derived from the drone data is committed except these aggregate tables. The 10 m
fraction rasters, embeddings and models stay in the gitignored `data/`.
