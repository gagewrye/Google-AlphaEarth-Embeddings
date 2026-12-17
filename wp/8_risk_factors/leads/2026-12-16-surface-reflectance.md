# Lead 3: are the Sentinel-2 results robust to atmospheric correction?

Opened 2026-12-16 (WP8), approved by the coordinator. Status: **closed** (see Result).

## Finding so far
Every Sentinel-2 number in WP8 uses top-of-atmosphere reflectance.

## Next run
Pull the same monthly indices from `COPERNICUS/S2_SR_HARMONIZED` (surface reflectance, same
Cloud Score+ mask) for 2019 to 2026 at the same pixels, and recompute, for both products over
the same months: the Beryl and Melissa dropped shares in the three Jamaica areas, and the Baja
rain association. `python -m risk.lead_pull sr`, `python -m risk.lead_analysis sr`.

## Budget
About 170 Earth Engine requests, CPU only.

## Paper section affected
WP8 README sections 3 and 4.

## Result
**Closed 2026-12-16.** `results/leads/sr_vs_toa.csv`, README section 6.3.
Storm shares unchanged where there is damage (Melissa 93.6% against 93.2%, Beryl at Black River
31.1% against 30.6%, pixel-level correlation 0.94 to 0.99). The east-coast control after Beryl
moves from 5% to 10%. The rain association holds at La Paz and in the north and weakens around
Magdalena Bay (Puerto San Carlos 6-month r 0.44 to 0.18, p 0.38).
