# Lead: is the change report's confirmed multi-year mangrove loss real?

Date: 2026-12-16. Status: open, approved by the coordinator for Gage (own PR, branch `wp/6_confirmed_loss`).

## Finding that prompts it
The first blind round found that about 3% of single-year, per-pixel map change is lasting change. The change report's headline losses use a stricter rule (patch >= 0.5 ha, mangrove in 2017 and 2018, not mangrove in 2024 and 2025). That rule was not tested. Separately, the first round's labellers never answered `unclear` and worked fast, so their sensitivity to real change is untested.

## Evidence so far
`results/labels/pr.csv`, `mangrove.csv` (round 1). WP8 reports the Jamaica confirmed patch is real by NDVI and the La Paz one sits on bare soil.

## Next run
`lead_confirmed/`: sample confirmed-loss, edge-loss and stable-mangrove pixels per region (Baja included) from the shipped model's maps, plus positive controls defined only by a large sustained Sentinel-2 NDVI drop; render 2017-18 vs 2024-25 chips; blind labels by fresh agents; report precision with intervals by region and by starting greenness, with labeller sensitivity (positive controls) and specificity (stable controls), and what the sensitivity implies for the round-1 precision.

## Paper section affected
README 2.5 (observed change, confirmed loss) and the Baja statements in the partner report.

## Proposed, not approved now
Retrain the forecaster on a target with less flicker (durable change, or map change gated by embedding distance) and score it against the round-1 labels.
