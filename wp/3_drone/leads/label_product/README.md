# Lead: does the benchmark depend on the label product? GMW v3.0 against GMW v4.0

Opened and closed 2026-12-18, on the coordinator's instruction after GMW v4.0 turned out far
closer to the drone canopy than v3.0 (`../2026-12-18-gmw-v4-and-canopy-cover.md`). It sits in
WP3's lead branch but is not about the drone data and uses none of it: every model in the project
was trained and scored on labels whose mangrove class is GMW v3.0 (25 m), so the 11-region
leave-one-region-out (LORO) benchmark is rerun with the mangrove class taken from GMW v4.0 (10 m).

All numbers are measured. 2020, 11 regions, seeds 0-2, logistic regression only, CPU.

## Answer

- **The two extents agree well on the benchmark chips, much better than on the drone cells.**
  IoU 0.74 (Mekong) to 0.96 (Papua) per region on pixels the v3-based label defines, 0.90 over
  all regions. The disagreement is one-sided there: 2.16 million pixels are mangrove only in
  v3.0, 0.17 million only in v4.0. But 2.53 million more v4.0 mangrove pixels lie on pixels the
  v3-based label masks as ambiguous, which the benchmark never trains or scores on.
- **AlphaEarth stays ahead of the Sentinel-2 + Sentinel-1 composite for logistic regression, by
  less.** The gap is 0.025 IoU with v3 labels (WP1's number, reproduced) and 0.016 with v4.0
  labels on the same pixels (0.006 with the stricter v4.0 training label, 0.014 on pools redrawn
  for v4.0). AlphaEarth leads in 10 of 11 regions under v3 and in 6 or 7 under v4.0. Seed spread
  of the gap is 0.001-0.002.
- **Jamaica was hard because of the labels; Papua is not.** Jamaica goes from 0.83 (AlphaEarth)
  and 0.80 (composite) to 0.86-0.89 and 0.89 under v4.0 labels, and to 0.93 on redrawn pools;
  under v4.0 the composite is level with or ahead of AlphaEarth there. Papua stays at 0.50
  (AlphaEarth) and 0.55-0.58 (composite) in every cell of the table, with precision 0.5 and recall
  1.0; the two products agree best there (0.96), so its failure is over-mapping by the model, not
  a label artefact that v4.0 removes.
- **How much of the cross-region difficulty was the labels: about 0.03 IoU on the same pixels,
  about 0.05 when the disputed pixels are left out.** Mean AlphaEarth IoU is 0.850 (train and
  test v3), 0.878 (train and test v4.0, same pixels) and 0.90 on redrawn pools; without Papua
  0.885, 0.916 and 0.94. The spread between regions does not shrink (sd 0.13 throughout) because
  Papua sets it. A model trained on v3 labels loses 0.03 when scored against v4.0 (0.821).

## What was done

**GMW v4.0 on the chips.** A shared chip is 128 × 128 pixels of 10 m on a UTM grid; its west and
north edges are `x0`, `y1` in `<chips>/<region>/index.csv` with the CRS beside them (the
`computePixels` grid in `src/mangrove_embed/chips.py`; WP1 reads them the same way). GMW v4.0
(doi:10.5281/zenodo.12756047, version 4.0.19, 2020, CC BY 4.0) is 1° tiles of 0.0001° pixels in
EPSG:4326. Each chip pixel takes the v4.0 pixel under its centre; nothing is averaged. All 36
tiles the 3,300 chips touch are in the release (`results/tiles.csv`), read with HTTP range
requests (63 MB). Check: moving v4.0 by one pixel in any direction raises its IoU with v3.0 by at
most 0.011 (Mahakam), 0.005 or less elsewhere (`results/shift_check.csv`).

**The v4.0 label.** The chips store only the finished 11-class label (mangrove = GMW v3.0 extent;
255 = "ambiguous" or outside the coastal zone). The layers behind the other classes are not on
disk and Earth Engine is in restricted mode, so the v4.0 label is built from the stored label and
the v4.0 extent:

| pixel | v4.0 training label | v4.0 test truth |
|---|---|---|
| v4.0 mangrove | mangrove | mangrove |
| v3 label is a non-mangrove class, v4.0 not mangrove | that class | not mangrove |
| only v3.0 says mangrove | `v4`: left out; `v4n`: a twelfth class, "not mangrove, class unknown" | not mangrove |
| v3 label masked, v4.0 not mangrove | left out | left out |

`v4n` trains on what the test truth says; `v4` is the stricter reading that a pixel with no
known class cannot be trained on. A label rebuilt from the source layers would keep most of the
v3-only pixels with a real class, which `v4n` is closer to. This is a judgement, so both are
reported.

**Protocol.** WP1's (`wp/1_baselines`, commit 7a8e313): its pixel pools (30,000 training pixels
per region, 100,000 test pixels in the held-out region, seeds 0-2), its cached AlphaEarth and
Sentinel-2 + Sentinel-1 composite features (10 bands, NDVI, MNDWI, VV, VH; z-scored on the
training regions), and its logistic regression (scikit-learn's objective by L-BFGS), copied into
`lp.py` and run on the CPU. WP1's pools and features are read, not modified. Train v3 / test v3
is therefore WP1's experiment: it gives 0.850 and 0.826 where WP1 reports 0.850 and 0.825.

**Two pixel sets.**
- *WP1's pools*: pixels the v3-based label defines. The same pixels in every cell of the table.
  They contain the v3-only pixels and none of the v4.0 mangrove on masked pixels.
- *Redrawn pools* (`--native`): drawn the same way from the pixels the v4.0 label defines, so
  they contain the v4.0 mangrove on masked pixels (about 5% of the pool) and no v3-only pixels.
  The v3 cells there are scored on the pixels the v3 label defines. With no v3-only pixels, `v4`
  and `v4n` are the same thing.

## Agreement of v3.0 and v4.0 on the chip pixels (`results/agreement.csv`)

| region | v3.0 mangrove share | v4.0 mangrove share | IoU | only v3.0 | only v4.0 | v4.0 mangrove on masked pixels |
|---|---|---|---|---|---|---|
| everglades | 0.577 | 0.543 | 0.906 | 191,667 | 45,649 | 378,982 |
| jamaica | 0.211 | 0.170 | 0.791 | 190,154 | 9,753 | 150,106 |
| mahakam | 0.395 | 0.328 | 0.805 | 281,864 | 21,800 | 463,438 |
| matang | 0.530 | 0.499 | 0.931 | 158,700 | 12,945 | 85,240 |
| mekong | 0.423 | 0.318 | 0.737 | 461,339 | 14,976 | 288,335 |
| mexico_pacific | 0.202 | 0.176 | 0.864 | 124,259 | 3,038 | 101,723 |
| niger_delta | 0.761 | 0.724 | 0.936 | 189,423 | 24,250 | 285,169 |
| papua | 0.473 | 0.463 | 0.962 | 64,596 | 16,509 | 201,990 |
| para | 0.521 | 0.485 | 0.927 | 167,456 | 6,090 | 188,228 |
| rufiji | 0.436 | 0.396 | 0.895 | 180,524 | 12,840 | 257,055 |
| sundarbans | 0.679 | 0.649 | 0.953 | 146,835 | 4,113 | 131,723 |
| all | 0.474 | 0.434 | 0.900 | 2,156,817 | 171,963 | 2,531,989 |

Shares and IoU are over the pixels the v3-based label defines (48.6 million of 54.1 million).
Of the 5.5 million masked pixels, 46% are v4.0 mangrove. The chips are centred on mangrove and on
random coastal pixels, so these shares describe the benchmark, not the regions.

## LORO logistic regression, mangrove IoU (`results/tables.md`, `results/loro_detail.csv`)

Mean over the 11 held-out regions, ± sd over seeds 0-2. Columns are training label → test label.

**WP1's pools (same pixels in every cell):**

| features | v3 → v3 | v4 → v3 | v4n → v3 | v3 → v4 | v4 → v4 | v4n → v4 |
|---|---|---|---|---|---|---|
| AlphaEarth (64) | 0.850 ± 0.002 | 0.847 ± 0.001 | 0.829 ± 0.000 | 0.821 ± 0.002 | 0.861 ± 0.001 | 0.878 ± 0.001 |
| S2 + S1 composite (14) | 0.826 ± 0.002 | 0.821 ± 0.001 | 0.813 ± 0.001 | 0.818 ± 0.003 | 0.855 ± 0.001 | 0.862 ± 0.001 |
| gap | 0.025 | 0.026 | 0.017 | 0.002 | 0.006 | 0.016 |
| regions where AlphaEarth leads | 10 | 9 | 7 | 5 | 6 | 7 |

**Redrawn pools:**

| features | v3 → v3 | v4 → v3 | v3 → v4 | v4 → v4 |
|---|---|---|---|---|
| AlphaEarth (64) | 0.903 ± 0.003 | 0.896 ± 0.002 | 0.902 ± 0.002 | 0.901 ± 0.002 |
| S2 + S1 composite (14) | 0.883 ± 0.002 | 0.883 ± 0.001 | 0.883 ± 0.002 | 0.886 ± 0.001 |
| gap | 0.020 | 0.013 | 0.019 | 0.014 |
| regions where AlphaEarth leads | 8 | 6 | 8 | 6 |

**Jamaica and Papua held out (mean over seeds; every region is in `results/tables.md`):**

| region | features | pools | v3 → v3 | v3 → v4 | v4 → v4 | v4n → v4 | precision / recall, v3 → v3 | precision / recall, v4n → v4 |
|---|---|---|---|---|---|---|---|---|
| jamaica | AlphaEarth | WP1's | 0.832 | 0.776 | 0.855 | 0.890 | 0.90 / 0.92 | 0.93 / 0.95 |
| jamaica | S2 + S1 | WP1's | 0.799 | 0.824 | 0.889 | 0.893 | 0.91 / 0.87 | 0.92 / 0.97 |
| jamaica | AlphaEarth | redrawn | 0.936 | 0.943 | 0.933 | | 0.95 / 0.99 | |
| jamaica | S2 + S1 | redrawn | 0.936 | 0.936 | 0.934 | | 0.96 / 0.98 | |
| papua | AlphaEarth | WP1's | 0.501 | 0.490 | 0.495 | 0.496 | 0.50 / 1.00 | 0.50 / 1.00 |
| papua | S2 + S1 | WP1's | 0.575 | 0.564 | 0.557 | 0.548 | 0.58 / 1.00 | 0.55 / 1.00 |
| papua | AlphaEarth | redrawn | 0.498 | 0.524 | 0.523 | | 0.50 / 1.00 | |
| papua | S2 + S1 | redrawn | 0.565 | 0.591 | 0.577 | | 0.57 / 1.00 | |

- Under v4.0 labels on WP1's pools the hard regions are Papua (0.50), then Mekong (0.80
  AlphaEarth, 0.79 composite) and, for the composite only, Mahakam (0.75). Mekong has the lowest
  v3.0-v4.0 agreement (0.74); a v3-trained model scored against v4.0 falls to 0.61 there.
- Training on v4.0 labels costs 0.00-0.02 against v3 labels (`v4 → v3` 0.847 and `v4n → v3`
  0.829, against 0.850), while training on v3 costs 0.04-0.06 against v4.0 (0.821 against 0.861
  and 0.878).
- The Jamaica numbers on redrawn pools (0.93-0.94 in every cell) show that what made Jamaica
  hard was the 190,000 v3-only pixels, which those pools do not contain.

## Limits

- The v4.0 label is not a rebuild from source layers. The ten other classes and the mask come
  from the v3-based label; only the mangrove class moves. A full rebuild (Earth Engine) would
  also re-decide which pixels are "ambiguous".
- "Hard because of the labels" means v3.0 and v4.0 disagree there. Nothing here says which is
  right on the ground outside the three drone sites, where v4.0 is the one that follows canopy.
- Logistic regression only; the MLP and FCN were not rerun. kNN, where Jamaica fails for
  AlphaEarth (0.43 in WP1), was not rerun either.
- Seeds vary the pixel draw and the validation blocks, as in WP1.
- Reads WP1's pools, features and Sentinel rasters from WP1's worktree; nothing there was
  changed. Without that folder only `fetch`, `agree` and AlphaEarth on redrawn pools can run.

## Reproduce

From `wp/3_drone`, with `PYTHONPATH=<repo>/src`:

```bash
python -m leads.label_product.lp fetch                           # GMW v4.0 on the chips -> data/label_product/ (gitignored)
python -m leads.label_product.lp agree                           # results/agreement.csv, v4_only_by_class.csv, shift_check.csv
python -m leads.label_product.lp loro --wandb                    # WP1's pools, train v3 and v4
python -m leads.label_product.lp loro --variants v4n --wandb     # WP1's pools, train v4n
python -m leads.label_product.lp loro --native --wandb           # redrawn pools, train v3 and v4
python -m leads.label_product.lp loro --native --variants v4n --wandb
python -m leads.label_product.lp report > leads/label_product/results/tables.md
pytest wp/3_drone/leads/label_product                            # from the repo root; synthetic data only
```

W&B: project `alphaearth-mangrove-paper`, group `wp3`, one run per feature set, seed, pixel set
and training label (36 runs, 11 held-out fits each), named `wp3/label_product/...`.

| file | content |
|---|---|
| `results/agreement.csv` | pixel counts, shares and IoU of v3.0 and v4.0 per region |
| `results/v4_only_by_class.csv` | which v3-label class the v4.0-only mangrove pixels had |
| `results/shift_check.csv` | alignment check |
| `results/tiles.csv` | GMW v4.0 tiles needed and present per region |
| `results/runs/*.csv`, `results/loro_detail.csv` | every fold: region, seed, features, pools, training and test label, IoU, precision, recall, balanced accuracy |
| `results/summary.csv` | the same in the team's `summary.csv` columns |
| `results/tables.md` | generated tables, every region |
