# Storm damage in Sentinel-2 NDVI and the AlphaEarth embeddings (cut from WP8)

**Question:** after a dated tropical cyclone, what share of mangrove pixels lost greenness, is
that more than in storm-free years, and does the AlphaEarth embedding map or the embedding
itself register it?

This is the storm part of the WP8 risk-factor package (branch `wp/8_leads`, commit edfce2a),
cut down to what the storm tables and figure need. Every number below is in a CSV under
`results/` written by the two scripts in `storms/` from the cached inputs in `inputs/`. Intervals
in brackets are 95% intervals from resampling 1 km spatial blocks. Nothing here establishes a
cause.

## What was measured

- **Sentinel-2, January 2017 to November 2026**, seven areas (four in Baja California Sur,
  three in Jamaica), 1,500 random pixels per area inside the Global Mangrove Watch v3.0 2020
  mangrove extent.
- **Landsat 8 and 9, April 2013 to November 2026**, at the same pixels for three Baja areas and
  Black River, Jamaica, to reach Hurricane Odile (September 2014).
- **AlphaEarth annual embeddings, 2017 to 2025**, at the same pixels: the share mapped as lost by
  an embedding class map, the embedding's cosine distance before and after, and how much of
  the NDVI change the embedding change explains.

## Method

Per pixel, NDVI minus that pixel's month-of-year median (the storm year left out), mean of
months 1 to 4 after the storm minus mean of the 3 months before. A pixel "dropped" when that
change is below -0.1. The same calculation in the same calendar months of storm-free years is
the placebo. Baja storms are taken from IBTrACS (within 100 km at 50 kt or more at closest
approach); Beryl and Melissa are entered by hand because the Earth Engine copy of IBTrACS ends
in May 2024. Beryl's centre passed 15 to 20 nautical miles south of Jamaica's south coast on
3 July 2024 without landfall, at 120 kt in the best track [4]; Melissa made landfall near New
Hope, Westmoreland, at about 1725 UTC on 28 October 2025 at 160 kt [5]. Both are final National
Hurricane Center values.

The embedding map is a per-pixel logistic regression on the 64 embedding bands (11 classes),
applied to each year; a pixel is "mapped as lost" when it is mangrove in the year before the
storm and not mangrove in the year after. Sentinel-2 is the harmonized top-of-atmosphere
collection with Cloud Score+ masking, monthly medians; Landsat is Collection 2 Level 2 surface
reflectance with the QA cloud and shadow mask, monthly medians at 30 m.

## Sentinel-2 and the embeddings, 2017 to 2025

Source: `results/storm_table.csv` (long form with every interval: `results/storm_rows.csv`).

| Area | Storm | Pixels dropped, Sentinel-2 | Most in any storm-free year | Mapped as lost, embeddings |
|---|---|---|---|---|
| La Paz | Lidia, Sep 2017 (55 kt, 42 km) | 1.2% [0.1, 2.7] | 4.0% | no earlier map |
| La Paz | Lorena, Sep 2019 (70 kt, 5 km) | 0.5% [0.0, 1.1] | 4.0% | 3.3% |
| La Paz | Olaf, Sep 2021 (75 kt, 44 km) | 1.7% [0.5, 3.5] | 4.0% | 3.1% |
| La Paz | Norma, Oct 2023 (60 kt, 46 km) | 1.8% [0.6, 3.3] | 2.5% | 1.8% |
| Puerto San Carlos | Lidia, Sep 2017 (50 kt, 39 km) | 0.1% [0.0, 0.4] | 1.6% | no earlier map |
| Puerto San Carlos | Olaf, Sep 2021 (52 kt, 17 km) | 0.1% [0.0, 0.2] | 1.6% | 3.1% |
| Jamaica, Black River | Beryl, Jul 2024 (Cat 4 offshore) | 32% [22, 42] | 2.3% | 26% (2023 to 2025, includes Melissa) |
| Jamaica, Black River | Melissa, Oct 2025 (Cat 5 landfall) | 93% [90, 96] | 2.3% | 23% [16, 32] (2024 to 2025) |
| Jamaica, Portland Bight | Beryl, Jul 2024 | 13.5% [9.8, 17.8] | 11.5% | 9.8% |
| Jamaica, east coast (control) | Melissa, Oct 2025 | 1.5% [0.8, 2.5] | 2.4% | 0.4% |

![Which data source sees a storm](results/figures/storms.png)

- **Baja.** No tropical cyclone from 2017 to 2023 left a detectable canopy drop. No storm stands
  out from storm-free years, in the wider boxes either (Magdalena Bay to La Paz and Baja north,
  with Sergio 2018, Genevieve 2020 and Kay 2022: all 0 to 2%). Median NDVI change after the
  storms is -0.02 to +0.02. Wind speeds are at the track's closest approach to the box, not
  measured at the mangrove.
- **Jamaica, Melissa.** The same method finds Melissa in 93% of Black River pixels against at
  most 2.3% in storm-free years, so the null in Baja is not a blind method. 73% of pixels are
  still more than 0.1 below their norm 10 to 13 months later, and 94% [91, 96] of dropped
  pixels have not returned to within 0.05 of their pre-storm NDVI in the 13 months of record.
  The Jamaican environment agency reported about 90% defoliation in the Black River Lower
  Morass [2]. The repo's earlier check (`results/change_report/storm_check.csv`: 91% damaged,
  12% mapped lost) agrees on damage; the mapped-lost share here is higher (23%) because this
  model and pixel sample differ, and it has no patch-size rule.
- **Storm damage is in the embeddings but not in the map made from them.** For Melissa and
  Beryl at Black River the embedding moved 0.121 and 0.147 in cosine distance against 0.020 to
  0.028 for storm-free year pairs, and the embedding change explains 77% and 66% of the
  variation in NDVI drop (ridge regression, cross-validated by 1 km block). So the annual
  embeddings register damage; the mangrove / not-mangrove map does not report it, because
  damaged forest is still mangrove. A damage read-out from the embeddings would need its own
  model and labels. The 2025 embedding holds only two months after Melissa; the 2026 embedding
  is not released.
- **Does not mean.** An NDVI drop mixes defoliation, standing water and debris [1]. "Not
  recovered" after 13 months is not mortality.

## Hurricane Odile, September 2014, with Landsat

Odile made landfall just east of Cabo San Lucas at 0445 UTC on 15 September 2014 at 110 kt
(category 3) and moved up the peninsula: 90 kt at 1200 UTC about 60 km west of La Paz, 75 kt
at 1800 UTC near Ciudad Constitución, a tropical storm by 0600 UTC on the 16th [3]. The
distances to towns are estimated from the report's best-track points, not stated in it. The
report says nothing about mangroves.

Same placebo design as above, with Landsat 8 and 9 surface-reflectance NDVI (30 m, monthly
medians, April 2013 to November 2026) at the same sampled pixels. Hurricane Norbert passed
offshore nine days earlier, so the Magdalena Bay rows cover both storms.
Source: `results/landsat/landsat_storms.csv`.

| Area | Storm | Pixels dropped | Most in a storm-free year (years) | Dense canopy only | Most in a storm-free year | Dropped 10-13 months later | Clear looks before, after |
|---|---|---|---|---|---|---|---|
| La Paz | Odile 2014 | 13.5% [8.9, 18.5] | 6.9% (6) | 12.2% [7.7, 19.0] | 2.6% | 3.3% | 4, 4 |
| La Paz | Newton 2016 (75 kt) | 4.5% [1.4, 8.5] | 6.9% (6) | 2.6% | 2.6% | 5.0% | 4, 5 |
| Puerto San Carlos | Norbert and Odile 2014 | 4.4% [3.0, 6.0] | 3.1% (8) | 3.6% [2.3, 5.2] | 1.6% | 3.1% | 5, 4 |
| Magdalena Bay to La Paz | Norbert and Odile 2014 | 4.7% [3.7, 6.0] | 3.3% (4) | 2.9% [1.8, 3.9] | 1.1% | 3.3% | 5, 5 |
| Jamaica, Black River | Melissa 2025 (control) | 93.7% [90.3, 96.3] | 3.6% (10) | 94.9% | 2.8% | 72.1% | 16, 24 |

- **Detectable at La Paz, and modest.** About one mangrove pixel in eight lost more than 0.1
  NDVI after Odile, twice the worst storm-free year and nearly five times it in dense canopy
  (pixels whose median NDVI over the record is 0.4 or more). The median change was -0.05. A
  year later the share was back to 3.3%, so this was damage with recovery, not loss.
- **Marginal in Magdalena Bay**: 4.4% against 3.1%, with intervals that reach the placebo range.
- **Los Cabos is not testable**: Global Mangrove Watch 2020 has no mangrove in the box from
  Cabo San Lucas to the East Cape (22.85 to 23.80 N), where Odile was strongest.
- **The Landsat version of the method works**: it gives 93.7% for Melissa at Black River, where
  Sentinel-2 gives 93.1%. No other Baja storm from 2013 to 2023 exceeds its placebo range in
  dense canopy at La Paz.
- **Limits.** Four clear looks before and four after, from one satellite on a 16-day cycle.
  Only 17 months of record precede the storm, so each pixel's seasonal norm comes almost
  entirely from later years. "Dense canopy" is defined from the Landsat record itself, not
  from labels. No field or drone record of mangrove damage from Odile was found; a Landsat
  study of the San José del Cabo estuary reports vegetation loss after Odile but concerns
  riparian vegetation and was read only as a search summary [6].

## Limits

- **Points are sampled inside the Global Mangrove Watch v3.0 2020 extent**, so mangrove gained
  outside it is not seen, and every share inherits GMW's errors. A later check in this project
  found the v3.0 extent to be much looser than v4.0 at the drone sites; this analysis was not
  repeated with v4.0.
- **Top-of-atmosphere reflectance** with Cloud Score+ masking, monthly medians, for Sentinel-2.
  Haze, sun angle and tide stage add noise; subtracting each pixel's seasonal norm removes the
  repeatable part. A surface-reflectance comparison was made in WP8 and is not part of this
  package.
- **The embedding map** is the repo's logistic regression fitted on the shared 2020 labelled
  points of all 11 regions, so `mexico_pacific` and `jamaica` are in its training data. Its
  coefficients are checked in (`inputs/embedding_logreg.csv`); the labelled points it was
  fitted on are not, so the fit itself cannot be rerun from this folder.
- **Storm-free years are few in Baja** (three to seven per storm month with Sentinel-2, column
  `placebo_years`), and most years have a storm somewhere on the coast, so embedding distances
  there mostly lack a storm-free baseline.
- **Baja has one dated disturbance with a detectable signal, Odile 2014, and it is modest.**
  Every other Baja storm result is a null. The Jamaica hurricanes carry the proof that the
  method detects heavy damage.

## Sources

Verification: [V] paper or publisher page opened and read; [S] search-result abstract only.
The literature and the hurricane reports were read by search subagents, not by the author of
the analysis. Storm facts for Odile, Beryl and Melissa are from the National Hurricane Center's
final Tropical Cyclone Reports [3-5]; none is preliminary. Baja storms other than Odile are
taken from IBTrACS as distributed in Earth Engine. (Numbers differ from the WP8 README, where
these were [5], [13] and [22-25].)

1. Taillie P.J. et al. 2020. Environmental Research Letters 15:064010. doi:10.1088/1748-9326/ab82cf [V]
2. Jamaica Gleaner, 2 Feb 2026. https://jamaica-gleaner.com/article/news/20260202/over-2000-hectares-mangrove-forests-impacted-hurricane-melissa [V]
3. Cangialosi J.P., Kimberlain T.B. Hurricane Odile (EP152014). National Hurricane Center Tropical Cyclone Report, 19 Dec 2014, revised 4 Mar 2015. https://www.nhc.noaa.gov/data/tcr/EP152014_Odile.pdf [V]
4. Beven J.L., Fritz C., Alaka L. Hurricane Beryl (AL022024). NHC Tropical Cyclone Report, 23 Jan 2025, revised 1 May 2025. https://www.nhc.noaa.gov/data/tcr/AL022024_Beryl.pdf [V]. Its narrative gives 90 to 95 kt near Jamaica while its best-track table gives 120 kt at 1800 UTC 3 July; the table agrees with the operational advisories and is used here.
5. Kelly L., Álamo N., Mahoney A. Hurricane Melissa (AL132025). NHC Tropical Cyclone Report, 25 Feb 2026, revised 19 May 2026. https://www.nhc.noaa.gov/data/tcr/AL132025_Melissa.pdf [V]
6. Shiba-Reyes M. et al. 2020. Revista Chapingo Serie Ciencias Forestales y del Ambiente. doi:10.5154/r.rchscfa.2020.03.011 [S; DOI inferred from the URL]

Data: Sentinel-2 harmonized TOA and Cloud Score+ (Copernicus, Google); Landsat 8 and 9
Collection 2 Level 2 (USGS); AlphaEarth annual embeddings (Google); Global Mangrove Watch v3.0
(2020); IBTrACS v4, all read through Earth Engine.

## How to re-run

From this folder, with the repo's Python environment (numpy, pandas, pyarrow, pyyaml,
scikit-learn, matplotlib). No Earth Engine access is needed; each script takes a few seconds.

```bash
cd wp/8_storms
python -m storms.sentinel2     # results/storm_rows.csv, events.csv, storm_table.csv, figures/storms.png
python -m storms.landsat       # results/landsat/landsat_storms.csv
pytest .                       # synthetic tests and a check that the cached inputs are complete
```

Re-run on 2026-12-18 from the checked-in inputs: every number in `storm_table.csv`,
`events.csv` and `landsat_storms.csv` equals the WP8 originals, and `storms.png` is
byte-identical. The only difference is the `note` text of three Jamaica events (Beryl at both
south-coast areas, Melissa at Black River): the WP8 config was updated to the National Hurricane
Center wording after those tables were written, and this folder uses the updated wording.

## Files

| File | Content |
|---|---|
| `results/storm_table.csv`, `results/events.csv` | one row per area and storm; the dated events used |
| `results/storm_rows.csv` | every storm quantity per area with its interval and pixel count |
| `results/landsat/landsat_storms.csv` | the Landsat version, with dense-canopy shares and clear-look counts |
| `results/figures/storms.png` | the figure above |
| `storms/` | `sentinel2` and `landsat` (the two scripts), `core` and `analysis` (the tested maths), `data` (reading the inputs), `figures` |
| `inputs/<area>/` | `points.parquet` (sampled pixel coordinates), `s2_<year>.npz`, `ls_<year>.npz` (monthly NDVI, NDMI, MNDWI and clear-look counts), `emb_<year>.npz` (embeddings), `storms.csv`, `storms_2013.csv` (IBTrACS tracks near the box) |
| `inputs/embedding_logreg.csv` | intercept and coefficients of the embedding map, one row per class |

The inputs were pulled from Earth Engine by the WP8 scripts (`wp/8_risk_factors/risk/pull.py`,
`lead_pull.py` and `ee_pull.py` at commit edfce2a). Those scripts are not copied here.
