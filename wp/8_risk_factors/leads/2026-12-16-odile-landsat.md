# Lead 2: a positive storm test in Baja with Landsat (Hurricane Odile, September 2014)

Opened 2026-12-16 (WP8), approved by the coordinator. Status: **closed** (see Result).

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
**Closed 2026-12-16.** `results/leads/landsat_storms.csv`, README section 6.2.
Detectable and modest at La Paz: 13.5% [8.9, 18.5] of pixels dropped after Odile against at
most 6.9% in six storm-free years (dense canopy 12.2% against 2.6%), back to 3.3% a year later.
Marginal in Magdalena Bay (4.4% against 3.1%, Norbert and Odile in the same month). Los Cabos
not testable: no GMW mangrove in the box. Landsat reproduces Melissa at Black River (93.7%;
Sentinel-2 93.1%). Four clear looks before and after; 17 months of record before the storm.
