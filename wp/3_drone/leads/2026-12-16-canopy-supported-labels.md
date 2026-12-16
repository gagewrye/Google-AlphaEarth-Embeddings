# Lead: train on mangrove labels that a canopy signal supports

Opened 2026-12-16 (WP3), approved by the coordinator. Status: **open** (see Result).

## Finding
The 2020 training labels over-map mangrove against the drone labels and the maps inherit it
(`2026-12-16-training-labels-overmap-mangrove.md`).

## Evidence
`results/attribution.csv`: in Jamaica a held-out logreg repeats 5,393 of the label's 5,920
mangrove errors; map-vs-label IoU 0.83, map-vs-drone IoU 0.37.

## Next run
1. Report every model against two targets side by side: "extent" (the 2020 global-product
   label) and "canopy" (drone mangrove fraction >= 0.5).
2. Retrain logreg and a regularized pixel MLP (128-64, BatchNorm, dropout 0.1) on all 11 regions
   with mangrove labels kept only where 2020 Sentinel-2 annual-median NDVI (WP1's composites on
   the shared chip grids) passes a threshold. The threshold is fixed from training-region labels
   only, before anything is scored against drone labels, and written to
   `results/canopy/threshold.json`. Failing pixels: variant A masked, variant B relabelled
   (water if MNDWI > 0, else tidal flat). Sensitivity to the threshold is a separate table.
3. Score held-out and pooled models against the drone canopy target and the original extent labels.

Budget: under 1 GPU hour, 3 CPU cores, 8 GB.

## Paper section affected
Labels (Section 1) and how accuracy is reported (2.1 to 2.3). Whether reporting changes is
decided after the result.

## Result
RESULT_PLACEHOLDER
