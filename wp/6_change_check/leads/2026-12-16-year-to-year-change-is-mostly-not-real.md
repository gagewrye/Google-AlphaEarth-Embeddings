# Lead: single-year pixel change in the maps is mostly not real; raw embedding distance ranks real change better

Date: 2026-12-16. Status: followed as far as the WP6 sample allows; the next run needs Gage's go-ahead (it bears on the paper's forecasting claim, README 2.4).

## Finding
Against blind labels from Sentinel-2 (440 pixels, held-out blocks, 2024 -> 2025):
- 2.8% of detected change (logreg map 2024 != map 2025) is a lasting change of cover (95% CI 1.3-4.6%; 17 of 242 sampled pixels, 7% unweighted). 21% is tide stage or water level, 37% greenness / haze / registration, 36% nothing visible.
- The forecaster's AP against real change is 0.034 vs 0.026 for persistence (base rate 0.021). Its AP of 0.47-0.50 is against the map-change target, which is itself about 97% not real.
- 1 - cosine(E_2024, E_2025) ranks real change at AP 0.12 (CI 0.06-0.36), 4x the class-based scores. It reads the after year, so it is a detector, not a forecast.
- Real change that was labelled: clearing / conversion (14), erosion (8), accretion (2), storm damage (1). 25 pixels in all, so nothing per type is a claim yet.

## Evidence
`results/labels/pr.csv`, `detected_change_mix.csv`, `ap.csv`, `by_cause.csv`.

## What it affects
README 2.4 ("Embeddings forecast where change happens, modestly"): the result holds for map change, not for real change. README 2.5's "confirmed" loss (patches >= 0.5 ha, stable two years before and after) was not tested here and is the natural thing to test next.

## Next run (proposed, not done)
1. Blind-label a sample of the report's confirmed loss / gain patches (2017-18 vs 2024-25) the same way: is the multi-year, patch-filtered change real? About 200 pixels, one more labelling round.
2. Train the forecaster on a target with less flicker (durable change, or embedding-distance-gated change) and score it on these labels.
Both fit the lead budget in GPU time; the cost is labelling-agent budget.
