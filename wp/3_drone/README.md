# WP3: drone-label validation

**Question:** do the maps agree with independent hand labels?

## Answer

**Partly. The maps find almost all of the drone-labelled mangrove (recall 0.95-1.00) but map
far more mangrove than the drone labels show, so IoU against the drone labels is 0.43 in Jamaica
and 0.61-0.70 in Baja California Sur, against 0.83-0.87 when the same models are scored on the
2020 training labels. The 2020 training labels have the same error and the maps reproduce it.**

All numbers below are measured, by `python -m drone_val.score` (commit dfe9bec,
2026-12-16), with the drone fraction threshold at 0.5, the argmax map, the flight-year
embedding and seeds 0-2 (mean ± sd). Full tables: `results/tables.md`.

### Mangrove (pixels the reference map calls unchanged; `mask = stable`)

| site | map | IoU | precision | recall | scored pixels |
|---|---|---|---|---|---|
| Jamaica | logreg, `jamaica` held out | 0.425 ± 0.001 | 0.43 | 0.98 | 19,137 |
| Jamaica | MLP, `jamaica` held out | 0.437 ± 0.022 | | | 19,137 |
| Jamaica | logreg, pooled | 0.428 ± 0.001 | 0.43 | 0.98 | 19,137 |
| Jamaica | **2020 training label** | 0.411 | | | 15,171 |
| La Paz | logreg, `mexico_pacific` held out | 0.674 ± 0.013 | 0.68 | 1.00 | 3,450 |
| La Paz | MLP, `mexico_pacific` held out | 0.639 ± 0.053 | | | 3,450 |
| La Paz | logreg, pooled | 0.614 ± 0.006 | 0.61 | 1.00 | 3,450 |
| La Paz | **2020 training label** | 0.616 | | | 2,906 |

Supplementary site, Puerto San Carlos. Its flight year (May 2018) is read from the names of
E4E's original mask files and is not confirmed, so it is kept out of the table above. Mangrove
IoU by embedding year (logreg, `stable` mask):

| map | 2017 | 2018 | 2019 | 2020 |
|---|---|---|---|---|
| logreg, `mexico_pacific` held out | 0.716 | 0.694 ± 0.011 | 0.709 | 0.721 |
| logreg, pooled | 0.663 | 0.660 ± 0.001 | 0.661 | 0.669 |
| 2020 training label | | | | 0.689 |

The result does not depend on the year: 0.69-0.72 held out, 0.66-0.67 pooled (precision 0.72,
recall 0.95 for 2018 held out; 5,943 pixels).

- Without the `stable` mask the IoUs are 0.02-0.07 lower (Jamaica held-out logreg 0.404, La Paz
  0.629, Puerto San Carlos 0.676); the mask keeps 89-95% of pixels.
- The validation-tuned threshold instead of argmax adds 0.01-0.03.
- kNN scores within 0.03 of logreg at every site on the drone labels (Jamaica 0.413 held out),
  although it is far behind on the 2020 labels there (0.43 against 0.83).
- Pooled training does not help: at every site the pooled logreg is level with or below the
  held-out one. Having the region in training makes the map follow the region's labels more
  closely, including where they are wrong.

### Label error vs model error (the lead)

On pixels where the 2020 label is defined, threshold 0.5, logreg with the region held out
(`results/attribution.csv`):

| site | pixels | label says mangrove, drone does not | drone says mangrove, label does not | map IoU vs drone | label IoU vs drone | map IoU vs label |
|---|---|---|---|---|---|---|
| Jamaica | 16,042 | 5,783 | 137 | 0.370 | 0.401 | 0.830 |
| La Paz | 3,320 | 960 | 1 | 0.634 | 0.572 | 0.751 |
| Puerto San Carlos | 5,639 | 845 | 29 | 0.707 | 0.665 | 0.825 |

- **The disagreement is one-sided and the maps inherit it.** In Jamaica the label calls 5,783
  pixels mangrove that have under 50% drone mangrove cover and misses 137. A model that never saw
  Jamaica repeats 5,393 of those 5,920 label errors.
- **It is not the drone labels.** `drone_val/greenness.py` measures green vegetation on the
  drone image with neither label. Jamaica pixels where label and drone agree on mangrove are 90%
  green; the 4,884 label-mangrove pixels with under 10% drone mangrove are 12% green, and the
  drone labellers called them 67% bare soil / mud and 27% water (La Paz: 730 pixels, 10% green;
  Puerto San Carlos: 582 pixels, 44% green). The drone mangrove mask is E4E's original
  hand-drawn mask, so it does not depend on the November 2026 relabelling.
- **It is not change between 2020 and the flight.** Applied to the 2020 embeddings the Jamaica
  maps score 0.438 (held out) and 0.445 (pooled), within 0.02 of the 2022 scores.
- **What it probably is:** GMW v3 maps mangrove *extent* at about 25 m and includes mud flats,
  channels and gaps inside and beside stands; the drone labels measure *canopy cover*. The
  embeddings separate canopy from mud at 10 m (the held-out models correct 9% of the label
  errors in Jamaica, 43% in La Paz and 37% in Puerto San Carlos), but a model trained on extent
  labels learns extent.
- The label also masks many true mangrove pixels as "ambiguous": 1,994 of the 4,207 masked
  Jamaica pixels have at least 50% drone mangrove cover.
- Jamaica is uneven: per chunk, label IoU runs from 0.05 to 0.84 (`results/per_chunk.csv`). One
  chunk that the label calls 81% mangrove has 6% drone mangrove cover.

### Water, buildings, roads

| site | class | logreg, held out | logreg, pooled | 2020 label | drone positives |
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
  same over-mapping of mangrove seen from the water side. The exclusion matters: with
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
San Carlos). Nearly all mangrove error is over-mapping: in Jamaica the map's mangrove area is
more than twice the drone's (0.72 of pixels against a mean cover of 0.31).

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
  threshold (the maps over-map, so a stricter truth leaves more false positives) and water IoU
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
- **Puerto San Carlos' year is unconfirmed** (see above); rows for it in the tables below are
  supplementary.
- **One annotator, few sites.** 13 chunks at three sites; the La Paz result rests on one chunk.
- **Canopy vs extent.** The drone labels measure canopy cover at flight time; a map of mangrove
  extent is expected to exceed it somewhat. The size of the gap in Jamaica (map area twice the
  canopy area, missed pixels 12% green) is more than that definition accounts for.
- Models scored are the per-pixel ones (logreg, MLP, kNN). FCN and SegFormer were not run.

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
| Puerto San Carlos (supplementary) | 2 | May 2018 | 2018 | `mexico_pacific` | 6,305 |

- No relabelled chunk is on the duplicates list in `_info.txt`.
- La Paz lies about 3 km south of the `mexico_pacific` box (south edge 24.2° N), so no training
  chip covers it under either split; "pooled" there means the region is in training, not the lagoon.
- Puerto San Carlos is in Magdalena Bay, inside the `mexico_pacific` box. Three relabelled chunk
  folders are georeferenced there; two hold labels and are scored, one holds only an empty
  (0-byte) relabel file. The spec names only Jamaica and La Paz, so it is reported as a
  supplementary site. Its year, 2018, comes from the names of E4E's original mask files (May 2018) and is
  unconfirmed; 2017 and 2019 embeddings are scored too (`extra_years` in `config.yaml`).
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

**The training labels themselves** are scored the same way (`model = labels_2020`, and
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
| `results/attribution.csv` | mangrove: model error vs label error |
| `results/confusion.csv` | drone dominant class vs label class and vs predicted class |
| `results/per_chunk.csv` | mangrove IoU per chunk |
| `results/shift_check.csv` | registration check |
| `results/scored_pixels.csv`, `results/aggregation.csv` | pixel counts per mask and per chunk |
| `results/label_inventory.csv` | value counts and key check per label file |
| `results/train_metrics.csv` | each fitted model's score on the 2020 labels |
| `results/lead_label_disagreement.csv` | lead: label vs drone disagreement checked on the drone image |

Nothing derived from the drone data is committed except these aggregate tables. The 10 m
fraction rasters, embeddings and models stay in the gitignored `data/`.
