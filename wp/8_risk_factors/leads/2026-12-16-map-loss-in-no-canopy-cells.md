# Lead: year-to-year "mangrove loss" in the embedding maps sits in extent cells with no canopy

Opened 2026-12-16 (WP8). Status: **closed for WP8, proposed to WP6 and the change report**.

## Finding
At the three E4E drone sites, cells that the map calls mangrove but that had under 5% drone
canopy flip to not-mangrove two years later far more often than cells with over 90% canopy,
in storm years and storm-free years alike.

## Evidence
`results/drone_groups.csv`, rows "embedding map: mangrove in Y, not in Y+2 (%)", pooled logreg:

| site | canopy < 5% | canopy > 90% |
|---|---|---|
| La Paz | 2.5 to 19.4 | 0.0 to 0.1 |
| Puerto San Carlos | 4.8 to 20.2 | 0.0 to 2.0 |
| Jamaica | 0.6 to 55.7 | 0.0 to 1.2 |

Jamaica 2018 to 2020 (no storm at 50 kt within 100 km): 44.7% of no-canopy cells flip, 0.3% of
closed-canopy cells. After Hurricane Beryl (2023 to 2025): 55.7% and 1.2%, while Sentinel-2 shows
the canopy drop the other way round (2.6% of no-canopy cells, 39.3% of closed-canopy cells).

## What it means
Pixel-level loss from the annual maps, without the change report's 0.5 ha patch rule, is mostly
class instability on mud and water inside the mapped extent, not canopy loss. Canopy cover is
known only at the flight date, and the sites are 13 chunks at three places.

## Next run (not done here)
Recompute the change report's confirmed-loss patches on the drone chunks and split them by
canopy cover; add drone canopy cover as a covariate in WP6's change sample.

## Paper section affected
Change detection and forecasting (README 2.4-2.5).
