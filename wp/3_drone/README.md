# WP3: drone-label validation

**Question:** do the maps agree with independent hand labels?

RESULTS_PLACEHOLDER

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
| Jamaica | 10 | March 2022 | 2022 | `jamaica` | N_JAM |
| La Paz | 1 | July 2018 | 2018 | `mexico_pacific` | N_LAP |
| Puerto San Carlos (supplementary) | 2 | May 2018 | 2018 | `mexico_pacific` | N_PSC |

- No relabelled chunk is on the duplicates list in `_info.txt`.
- La Paz lies about 3 km south of the `mexico_pacific` box (south edge 24.2° N), so no training
  chip covers it under either split; "pooled" there means the region is in training, not the lagoon.
- Puerto San Carlos is in Magdalena Bay, inside the `mexico_pacific` box. Three relabelled chunk
  folders are georeferenced there; two hold labels and are scored, one holds only an empty
  (0-byte) relabel file. The spec names only Jamaica and La Paz, so it is reported as a
  supplementary site. Its year, 2018, comes from the names of E4E's original mask files (May 2018).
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
128-64 MLP and kNN (k = 5), seeds 0-2, trained on the shared **2020** chips (2020 embeddings,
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

From the repo root, on the machine that holds the drone data (commit COMMIT_PLACEHOLDER, 2026-12-16):

```bash
export PYTHONPATH="$PWD/src"        # the package is not installed
cd wp/3_drone
python -m drone_val.inventory       # results/label_inventory.csv
python -m drone_val.aggregate       # data/agg/ (private), results/aggregation.csv
python -m drone_val.fetch_ee        # data/ee/ (embeddings 2017-2023 and label-source layers per chunk)
python -m drone_val.train_models    # data/models/, results/train_metrics.csv, W&B group wp3
python -m drone_val.score           # every other table in results/
python -m drone_val.greenness       # results/lead_label_disagreement.csv
pytest wp/3_drone                   # from the repo root; synthetic rasters only
```

Paths are in `config.yaml` (`labels_dir`, `label_key`, `shared_data_dir`) and can be overridden
with `--labels-dir`, `--label-key`, `--chips-dir`, `--data-dir`. `run_all.sh` runs the six steps.

## Files

| file | content |
|---|---|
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
