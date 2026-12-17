# Lead 1: does the change report's patch rule keep "loss" off no-canopy cells?

Opened 2026-12-16 (WP8), approved by the coordinator. Status: **closed** (see Result).

## Finding so far
Pixel-level map "loss" at the drone sites sits in mapped-mangrove cells with no canopy
(`2026-12-16-map-loss-in-no-canopy-cells.md`). That used this package's logistic regression
and no patch rule, so it does not yet say anything about the change report's numbers.

## Next run
Apply the change report's own rule and model on a window around each drone site:
`models/change_logreg_k2.pt` classifier, argmax class per year, mangrove in both 2017 and 2018,
not mangrove in both 2024 and 2025, confirmed = 8-connected patch of at least 50 pixels
(`mangrove_embed.report.change_maps`, called unchanged). Windows are padded by 640 m so patches
are not cut at chunk edges. Split confirmed and edge loss by drone canopy cover at the flight
date, and by Sentinel-2 NDVI in 2017-18 (to cover the gap between endpoint and flight date).
`python -m risk.lead_patch`.

## Budget
A few minutes of Earth Engine, CPU only.

## Paper section affected
Change detection (README 2.4-2.5, `results/change_report`).

## Result
**Closed 2026-12-16.** `results/leads/confirmed_loss_by_canopy.csv`, README section 6.1.
Confirmed loss on drone cells: La Paz 55 cells in one patch, all on cells with under 5% canopy
(bare soil in the drone labels, NDVI -0.02 in 2017-18); Puerto San Carlos none; Jamaica 117
cells in one patch, 13% on no-canopy cells and 73% on cells with at least 50% canopy, NDVI
0.77 falling to 0.59. Edge loss is 100%, 57% and 90% on no-canopy cells. The patch rule
removes most of the problem in Jamaica and passes one false loss on a flat at La Paz. Two
patches only; canopy is known at the flight date, and the Sentinel-2 2017-18 split covers the
gap for loss but not for gain.
