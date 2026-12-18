# Lead: GMW v4.0 (10 m) and a 30 m canopy-cover product on the drone cells

Opened and closed 2026-12-18. No training, so no W&B run.

## Why

The literature audit (`papers/LIT_AUDIT.md`, item a2) found that the draft about "10 m satellite
products" had scored only GMW v3.0, a 25 m product, and that a 10 m GMW (v4.0, Bunting et al.
2024) and an annual 30 m canopy-cover product (Zhang et al. 2026) are public. Every "GMW" number
in this package and in WP8 is GMW v3.0, 2020 epoch, 0.000222° (about 25 m), from the Earth Engine
community copy `projects/sat-io/open-datasets/GMW/extent/GMW_V3`.

## What was run

`drone_val/products.py`: both products read from Zenodo (CC BY 4.0, HTTP range requests, only the
1° tiles over the sites), put on the drone cells by nearest neighbour (the product pixel under
each cell centre) and scored with `common.binary_metrics` against drone canopy ≥ 0.5, on the same
cells as GMW v3.0, the embedding maps and WP8's NDVI rule.

- GMW v4.0: doi:10.5281/zenodo.12756047, version 4.0.19, 2020, Sentinel-2, 0.0001° pixels.
- Canopy cover: doi:10.5281/zenodo.18732598 (CGMD-AFCC30, 2012-2023 part), Landsat, 30 m,
  flight year and 2020.

## Result (all fully covered cells, mangrove IoU; `results/products/tables.md`)

| map | Jamaica | La Paz | Puerto San Carlos |
|---|---|---|---|
| GMW v3.0 2020, 25 m | 0.334 | 0.504 | 0.607 |
| GMW v4.0 2020, 10 m | 0.701 | 0.810 | 0.778 |
| AlphaEarth logreg, region held out | 0.404 | 0.629 | 0.676 |
| Sentinel-2 NDVI rule alone | 0.708 | 0.647 | 0.857 |
| GMW v4.0 and NDVI rule | 0.773 | 0.647 | 0.846 |
| AlphaEarth logreg held out and NDVI rule | 0.770 | 0.646 | 0.828 |
| Canopy cover ≥ 50%, flight year | 0.621 | 0.599 | 0.715 |

- GMW v4.0 gains 0.17 to 0.37 IoU over v3.0 and beats the embedding maps at every site.
- The two GMW versions agree with each other at only 0.40 (Jamaica), 0.59 (La Paz) and 0.71
  (Puerto San Carlos) IoU. v4.0 marks 1,593 / 300 / 421 cells with under half canopy, where v3.0
  marks 5,783 / 960 / 845.
- The canopy-cover product is above v3.0 and below v4.0 and the NDVI rule at every site.

## What it changes

- Paper B (products for Baja California Sur): Table 1 gains the two rows the audit asked for, and
  the statement that GMW overstates canopy applies to v3.0 much more than to v4.0.
- This package's reading of the mangrove gap. The README calls it a difference of target (extent
  labels against canopy labels). A second extent product that scores 0.70 to 0.81 against the same
  canopy labels shows much of the gap is GMW v3.0 itself, and the embedding maps inherit it through
  their labels. The earlier lead (`2026-12-16-canopy-supported-labels.md`) repaired the labels
  with NDVI; labels built from v4.0 are the direct test and were not run.

## Not checked

- GMW v4.0 is a 2020 map against flights of 2018 and 2022.
- Whether E4E labels reached GMW v4.0's reference samples.
- The canopy-cover product was not masked with its authors' own annual extent (a 0.5 GB global
  shapefile per year); GMW v4.0 was used as the mask.
- Three sites, 13 chunks, La Paz one chunk.

## Next run (not started; needs Gage's go-ahead and Earth Engine out of restricted mode, or v4.0 tiles for all 11 regions from Zenodo)

Rebuild the 2020 training label with GMW v4.0 in place of v3.0, refit logreg and the pixel MLP
with the region held out, and score against canopy and against both extents.
