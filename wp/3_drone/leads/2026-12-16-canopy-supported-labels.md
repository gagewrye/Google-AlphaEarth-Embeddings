# Lead: train on mangrove labels that a canopy signal supports

Opened 2026-12-16 (WP3), approved by the coordinator. Status: **closed, positive result** (see Result).

## Finding
The 2020 training labels measure mangrove extent, the drone labels measure canopy, and the maps
follow the extent labels
(`2026-12-16-training-labels-overmap-mangrove.md`).

## Evidence
`results/attribution.csv`: in Jamaica a held-out logreg sides with the extent label on 5,393 of 5,920
disputed pixels; map-vs-extent IoU 0.83, map-vs-canopy IoU 0.37.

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
Closed 2026-12-16. Numbers in the "Lead: canopy-supported training labels" section of
`../README.md` and in `../results/canopy/tables.md`.

- Threshold fixed in advance at NDVI 0.2 (commit f1f2d9e), from training-region labels only.
- Held-out logreg, canopy IoU original / mask / relabel: Jamaica 0.424 / 0.460 / 0.658, La Paz
  0.655 / 0.754 / 0.745, Puerto San Carlos 0.680 / 0.743 / 0.735.
- Cost against the extent labels on the held-out region's chips: at most 0.02 IoU.
- Higher thresholds gain more against canopy (Jamaica 0.659 at 0.5) but were not chosen in advance.
- The per-pixel FCN was not run.

Open: whether the paper reports against extent, canopy or both (Gage decides).
