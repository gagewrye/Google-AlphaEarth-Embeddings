# Lead: tide-stage covariate for the forecast. Closed: no gain.

Date: 2026-12-16. Status: closed (negative result).

Per-block, per-year summaries of modelled tide height (GOT5.5) at every Sentinel-2, Landsat and Sentinel-1 acquisition, given to the forecaster as extra inputs, lower change AP on held-out blocks (0.444 all-acquisition, 0.437 clear-sky-weighted, vs 0.474 without; 9 runs each), while the same covariates with the years shuffled leave it unchanged (0.477). The block-level change rate does not follow the year-to-year shift in tide mix (Spearman 0.01 within region). The mix itself barely moves between years (median step 0.06 tidal standard deviations), and the tide model agrees only weakly with water extent seen in the imagery (median rank correlation 0.15). Evidence: `results/tide_forecast/`, `results/tide/`.

Reading: the tide artefact in map change is real (21% of detected change by the blind labels) but it is not captured by a year-level tide-mix summary from a global tide model. A per-pixel inundation frequency from the imagery would be the next thing to try; not done.
