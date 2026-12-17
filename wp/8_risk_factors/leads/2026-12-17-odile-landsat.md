# Lead 2: a positive storm test in Baja with Landsat (Hurricane Odile, September 2014)

Opened 2026-12-16 (WP8), approved by the coordinator. Status: **open** (see Result).

## Finding so far
No storm since 2017 left a detectable canopy drop in Baja mangroves (Sentinel-2). Odile, a major
hurricane at landfall in Baja California Sur in September 2014, predates Sentinel-2.

## Next run
Same placebo design with Landsat 8 and 9 surface-reflectance NDVI (Collection 2 Level 2, 30 m,
cloud and shadow masked with QA_PIXEL), monthly medians from April 2013 to November 2026, at the
same sampled pixels: La Paz, Puerto San Carlos, the Magdalena-to-La-Paz box, a Los Cabos box and,
as the positive control for the Landsat version of the method, Black River in Jamaica.
Report clear looks per window first; if the pre-storm record (17 months) or the looks are too
thin, say so and stop. `python -m risk.lead_pull landsat`, `python -m risk.lead_analysis landsat`.

## Budget
About 200 Earth Engine requests, CPU only.

## Paper section affected
The storm result in WP8's README; no main-paper claim.

## Result
RESULT_2
