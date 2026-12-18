# WP8: mangrove risk factors from Sentinel-2 and the AlphaEarth embeddings

**Question:** which risk factors for mangroves can be seen in free satellite data, which data
source sees which, and what can a mangrove ecologist working in Baja California Sur take away
and rerun?

Priority, confirmed by Gage on Dec 16: Baja California Sur first (La Paz and Puerto San Carlos
in Magdalena Bay are the drone-checked sites, then the wider coast). Jamaica is used where it
supplies a check Baja cannot: dated hurricane damage.

Sections 1 to 5 are the package result; section 6 holds four follow-ups approved by the
coordinator (the patch rule, Hurricane Odile with Landsat, surface reflectance, sourcing).

All numbers below are measured by the scripts in this folder (commit af231c2, 2026-12-16),
from Sentinel-2 monthly series for January 2017 to November 2026 and the AlphaEarth annual
embeddings for 2017 to 2025. Intervals in brackets are 95% intervals from resampling 1 km
spatial blocks. Nothing here establishes a cause; the rainfall result is an association.

## Answer

1. **In Baja California Sur the mapped mangrove "extent" is partly not canopy, and a Sentinel-2
   greenness test finds the canopy.** Against E4E drone canopy labels, the embedding-based map
   scores IoU 0.62 (La Paz) and 0.67 (Puerto San Carlos); adding "flight-year mean NDVI above a
   threshold" raises that to 0.84 and 0.83 with a threshold fitted at the site, and to 0.65 and
   0.83 with a threshold fitted at the other sites. The threshold does not transfer to La Paz
   (0.25 fits there, against 0.37 at Puerto San Carlos and 0.46 in Jamaica): its canopy is
   sparser. In Jamaica the same test, with a threshold from the two Baja sites, lifts IoU
   from 0.48 to 0.78.
2. **No tropical cyclone from 2017 to 2023 left a detectable canopy drop in Baja mangroves.**
   Four storms passed within 100 km of La Paz or Puerto San Carlos at 50 to 75 kt (Lidia 2017,
   Lorena 2019, Olaf 2021, Norma 2023), and three more reached the wider coast (Sergio 2018,
   Genevieve 2020, Kay 2022). After each, 0 to 2% of
   mangrove pixels lost more than 0.1 NDVI, the same as in storm-free years (0 to 4%). The same
   method finds Hurricane Melissa in southwest Jamaica in 93% [90, 96] of pixels against at
   most 2% in storm-free years, so the null in Baja is not a blind method. Going back to
   Landsat, Hurricane Odile (September 2014, 90 kt as it passed La Paz) does show: 13.5%
   [8.9, 18.5] of La Paz mangrove pixels dropped, against at most 6.9% in six storm-free
   years, and they were back within a year (section 6.2).
3. **Storm damage is in the embeddings but not in the map made from them.** After Melissa the
   embedding map calls 23% [16, 32] of southwest Jamaica mangrove pixels lost, while Sentinel-2
   shows a drop in 93%. The embeddings themselves moved six times further than in storm-free
   years (cosine distance 0.121 against 0.020), and a linear map of the embedding change
   explains 77% of the pixel-to-pixel variation in the NDVI drop (cross-validated by 1 km
   block). Thirteen months on, 94% [91, 96] of dropped pixels are not back to their pre-storm
   NDVI.
4. **Baja mangrove greenness follows rainfall.** The monthly NDVI anomaly correlates with rain
   over the previous 3 to 12 months at every Baja area (Spearman r 0.33 to 0.52), including in
   drone-confirmed closed canopy (r 0.30 to 0.40). The three Jamaica areas show no such
   positive relation. This is an association in a ten-year record.
5. **Pixel-level "loss" in the annual maps is mostly not canopy loss.** At the drone sites,
   mapped-mangrove cells with under 5% canopy flip to not-mangrove two years later in 2.5 to
   56% of cases, cells with over 90% canopy in 0 to 2%, storm or no storm
   (`leads/2026-12-16-map-loss-in-no-canopy-cells.md`). The change report's 0.5 ha patch rule
   removes most of this in Jamaica (13% of confirmed-loss cells have no canopy, against 90% of
   edge-loss cells) but not at La Paz, where the one confirmed-loss patch on the drone chunk
   is bare ground that never had canopy (section 6.1).

![Which data source sees a storm](results/figures/storms.png)

## 1. Scoping: risk factors and what free satellite data carries

Weighted toward an arid coast near the northern range limit. "Now" means demonstrated in this
package or the repo; "caveats" means a signal exists but is partial or unverified here; "no"
means this data cannot show it. Reference numbers are listed under Sources, each with how far
it was verified.

| Risk factor | Why it matters in Baja California Sur | Observable signal (resolution, time scale) | How to check it | Status |
|---|---|---|---|---|
| Sparse and dwarf canopy mis-mapped as forest (a measurement risk for every other row) | Trees 1 to 7 m in fragmented patches; GMW overestimates area by about 30% at these two sites [2] | Sentinel-2 NDVI inside the mapped extent (10 m, any year) | Drone canopy labels | **Now** (section 2) |
| Hurricanes and tropical storms: canopy damage and failed recovery | BCS is hit most years by weakening storms; no hurricane landfall in 2024 to 2026 was found | NDVI and NDMI drop against the pixel's seasonal norm, 1 to 4 months after; recovery time (10 m, monthly) | Dated storms, storm-free years as placebo, an untouched coast as control | **Now** for strong storms (section 3). In Baja nothing to detect so far |
| Drought and freshwater supply, hypersalinity | Under 200 mm of rain a year; rain pulses and sea level set salinity. El Niño raises sea level here, so the stress window may be La Niña and low sea level (our inference from [11, 19]) | NDVI and NDMI anomaly against rainfall or sea level (10 m, monthly to yearly) | Rain record (CHIRPS), tide gauges, field salinity | **Caveats**: association with rain shown (section 4); sea level and salinity not tested |
| Urban, tourism and road encroachment | The main documented pressure in La Paz: 10 of 17 sites lost cover from 1974 to 2018 [1]; lots, housing and vehicles at El Comitán [12] | Built-up class appearing next to mangrove; canopy loss at edges (10 m, yearly) | Drone road and building labels, dated developments | **Caveats**: WP3 found built-up IoU under 0.25 and most roads under 10 m wide missed; patches under a hectare are below what 10 m pixels resolve |
| Hydrological alteration: roads and causeways cutting tidal flow | Named driver at Pichilingue-Brujas and Enfermería, La Paz [1]; a cut-off basin goes hypersaline | Slow canopy decline and standing water behind a barrier (10 m, years) | Road and culvert layer, site history | **Caveats**: the decline and open-water indicators exist (section 5) but were not tested on a known case; the open-water rule misses 21 to 69% of drone-labelled water |
| Aquaculture and salt-pan conversion | Minor in BCS so far; shrimp ponds grew from about 6,700 to 103,000 ha in Sonora and Sinaloa, mostly on salt flat [3] | Mangrove replaced by water or bare ground in annual maps (10 m, yearly) | Documented ponds | **Now** elsewhere (repo change report: Mekong, Mahakam); not demonstrated in Baja, where there is little to find |
| Erosion, sediment and sandbar change | Seaward fringe retreat in Magdalena Bay [11]; net erosion and shallowing reported for La Paz bay in a preprint [4] | Edge retreat of 1 to 3 pixels, pixels turning to open water (10 m, years) | Higher-resolution imagery, repeat drone flights | **Caveats**: 0.2 to 1.0% of Baja mangrove pixels turned to open water over the record; edge shifts of one pixel are within map noise |
| Freeze at the range limit | Not supported: Pacific range limits are stable and weakly tied to climate [10]; damage starts near -4 to -6 C [9] | Greenness drop after a dated freeze (10 m, weeks) | Temperature record | **No exposure found**: the coldest month in ERA5-Land since 2017 had a minimum of 6 to 10 C over the Baja boxes. The storm method would apply unchanged to a freeze |
| Sea-level rise, tidal-frame change, coastal squeeze | Baja mangroves kept pace with slow rise by building peat [15]; landward expansion onto salt flats was seen in El Niño decades [11]; squeeze where roads and lots occupy the flat | Landward gain and seaward loss over decades | Elevation surveys, tide gauges, Landsat back to 1984 | **No** from this data: a ten-year, 10 m record cannot separate it from noise, and elevation is not observed |
| Wood cutting, grazing, off-road vehicles, waste | Reported around La Paz [1, 12] | Sub-pixel | Field survey, drone | **No** |

## 2. Canopy against extent, checked with the drone labels

Truth: E4E hand labels at 0.1 m, aggregated by WP3 to class fractions per 10 m cell; a cell is
canopy when mangrove covers at least half of it. Sites: La Paz (flown July 2018, 3,880 cells),
Puerto San Carlos (May 2018, 6,305), Jamaica (March 2022, 20,249).
Source: `results/drone_canopy_agreement.csv`.

| IoU against drone canopy | La Paz | Puerto San Carlos | Jamaica |
|---|---|---|---|
| Global Mangrove Watch 2020 extent | 0.50 | 0.61 | 0.33 |
| Embedding map (pooled logistic regression, flight year) | 0.62 | 0.67 | 0.48 |
| Embedding map and NDVI above a threshold from the other sites | 0.65 | 0.83 | 0.78 |
| Embedding map and NDVI above the site's own best threshold (optimistic) | 0.84 | 0.83 | 0.80 |
| Precision of the embedding map alone | 0.62 | 0.70 | 0.49 |
| Precision with the transferred NDVI threshold | 0.98 | 0.92 | 0.81 |

![Canopy agreement](results/figures/canopy_agreement.png)

- **What it means.** Where a map says mangrove, 30 to 50% of cells have no closed canopy. A
  greenness test removes most of them. For Baja, the share of GMW extent with NDVI under 0.32
  (the threshold fitted on both Baja drone sites) is 43% [37, 51] around La Paz, 16% [13, 18]
  at Puerto San Carlos, 18% [16, 20] from Magdalena Bay to La Paz and 27% [24, 31] in the
  north. Hsu et al. [2] reported the same direction from their own drone surveys.
- **What it does not mean.** NDVI cannot tell mangrove from other green vegetation, so it is
  used only inside a mangrove map. A cell without canopy is not degraded mangrove: mud, channels
  and salt flat inside a stand are part of the habitat.
- **The threshold is local.** Best thresholds are 0.25 (La Paz), 0.37 (Puerto San Carlos) and
  0.46 (Jamaica). With a borrowed threshold La Paz gains only 0.03 IoU because recall falls to
  0.66. A new site needs a few labelled cells or a look at its own NDVI histogram. Rescaling
  NDVI by its 5th to 95th percentile range inside the site's extent, which needs no labels,
  gives 0.75 at La Paz (`results/drone_threshold_sensitivity.csv`). That variant, and the
  choice of the flight-year mean over the flight-month value (0.59, 0.78, 0.76 transferred),
  were made after seeing the results and are exploratory.
- **Canopy fraction.** Spearman correlation of NDVI with drone canopy fraction is 0.81 to 0.88.
  A ridge regression on the 64 embedding bands predicts canopy fraction with R2 0.83 to 0.88
  inside a site (200 m blocks held out) and Sentinel-2 indices give 0.80 to 0.86; both together
  0.87 to 0.91. Fitted on the other sites, the embeddings give 0.77 at both Baja sites and
  -0.05 in Jamaica; Sentinel-2 gives 0.60, 0.75 and 0.57. The embeddings hold the canopy
  signal but need labels from the same region to read it
  (`results/drone_canopy_fraction.csv`).

## 3. Storm damage and recovery

Method: per pixel, NDVI minus that pixel's month-of-year median (the storm year left out), mean
of months 1 to 4 after the storm minus mean of the 3 months before. A pixel "dropped" when that
change is below -0.1. The same calculation in the same calendar months of storm-free years is
the placebo. Baja storms are taken from IBTrACS (within 100 km at 50 kt or more at closest
approach); Beryl and Melissa are entered by hand because the Earth Engine copy of IBTrACS ends
in May 2024. Source: `results/storm_table.csv`.
Beryl's centre passed 15 to 20 nautical miles south of Jamaica's south coast on 3 July 2024
without landfall, at 120 kt in the best track [23]; Melissa made landfall near New Hope,
Westmoreland, at about 1725 UTC on 28 October 2025 at 160 kt [24]. Both are final National
Hurricane Center values.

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

- **Baja.** No storm stands out from storm-free years, in the wider boxes either (all 0 to 2%).
  Median NDVI change after the storms is -0.02 to +0.02. Wind speeds are at the track's closest
  approach to the box, not measured at the mangrove.
- **Jamaica, Melissa.** 73% of pixels are still more than 0.1 below their norm 10 to 13 months
  later, and 94% [91, 96] of dropped pixels have not returned to within 0.05 of their
  pre-storm NDVI in the 13 months of record. The Jamaican environment agency reported about
  90% defoliation in the Black River Lower Morass [13]. The repo's earlier check
  (`results/change_report/storm_check.csv`: 91% damaged, 12% mapped lost) agrees on damage; the
  mapped-lost share here is higher (23%) because this model and pixel sample differ, and it has
  no patch-size rule.
- **Drone cross-check at Portland Bight (Beryl).** The share of cells that dropped rises with
  the canopy they had in 2022: 2.6% with under 5% canopy, 22% at 5 to 50%, 33% at 50 to 90%,
  39% above 90% (`results/drone_groups.csv`). Sampling the mapped extent gives 13.5%, barely
  above the worst storm-free year, because a quarter or more of that extent has no canopy to lose.
  Restricting to canopy is what makes moderate damage detectable.
- **What the embeddings carry.** For Melissa and Beryl at Black River the embedding moved 0.121
  and 0.147 in cosine distance against 0.020 to 0.028 for storm-free year pairs, and the
  embedding change explains 77% and 66% of the variation in NDVI drop. So the annual
  embeddings register damage; the mangrove / not-mangrove map does not report it, because
  damaged forest is still mangrove. A damage read-out from the embeddings would need its own
  model and labels. The 2025 embedding holds only two months after Melissa; the 2026 embedding
  is not released.
- **Does not mean.** An NDVI drop mixes defoliation, standing water and debris [5]. "Not
  recovered" after 13 months is not mortality.

![Jamaica series](results/figures/series_jamaica.png)

## 4. Rainfall and greenness in Baja (association)

Monthly area-median NDVI anomaly against CHIRPS rainfall summed over the previous 3, 6 and 12
months (as an anomaly from the month-of-year mean). The p value comes from circularly shifting
the rain series by a year or more, which keeps its autocorrelation.

| Area | r, 3 months | r, 6 months | r, 12 months | p (3, 6, 12) |
|---|---|---|---|---|
| La Paz | 0.42 | 0.43 | 0.37 | <0.001, <0.001, <0.001 |
| Puerto San Carlos | 0.34 | 0.33 | 0.35 | <0.001, 0.010, 0.021 |
| Magdalena Bay to La Paz | 0.38 | 0.37 | 0.39 | 0.026, 0.025, 0.053 |
| Baja north | 0.50 | 0.52 | 0.46 | <0.001, <0.001, <0.001 |
| Jamaica (3 areas) | -0.15 to -0.01 | -0.20 to 0.01 | -0.22 to 0.16 | no significant positive value |

- In drone-confirmed closed canopy (over 90% of the cell) the 12-month correlation is 0.31 at
  La Paz and 0.40 at Puerto San Carlos, so it is not only desert plants greening between the
  trees.
- NDVI rose slowly over the record everywhere in Baja except La Paz: by +0.014 to +0.042 per
  decade, La Paz -0.003 [-0.008, +0.002]. NDMI rose in all four Baja areas (+0.017 to +0.044). A greening of mangroves on these coasts
  was reported from MODIS for 2001 to 2015 [21].
- **Does not mean** that rain drives canopy condition: wet years also differ in cloud, haze,
  sea level and temperature, the rain grid is 5 km, the reflectance is top-of-atmosphere, and
  ten years hold few independent wet and dry spells.

![Baja series](results/figures/series_baja.png)

## 5. Per-site risk indicators

From `results/indicators.csv` (every row has value, interval, pixel count, unit, source and a
note). 1,500 random pixels inside the GMW 2020 extent per area.

| Indicator | La Paz | Puerto San Carlos | Magdalena to La Paz | Baja north | Jamaica, Black River |
|---|---|---|---|---|---|
| GMW 2020 extent in the box (ha) | 347 | 8,804 | 21,500 | 8,290 | 874 |
| NDVI, last 36 months (median) | 0.38 [0.32, 0.40] | 0.59 [0.59, 0.60] | 0.57 [0.56, 0.58] | 0.49 [0.47, 0.51] | 0.52 [0.50, 0.53] |
| Extent without closed canopy (NDVI < 0.32) | 43% [37, 51] | 16% [13, 18] | 18% [16, 20] | 27% [24, 31] | 8% [4, 13] |
| NDVI trend per decade (median) | -0.003 [-0.008, 0.002] | +0.042 [0.039, 0.044] | +0.034 [0.030, 0.037] | +0.014 [0.010, 0.018] | -0.083 [-0.099, -0.070] |
| Pixels falling faster than 0.1 NDVI per decade | 4.1% [2.2, 6.3] | 0.7% [0.3, 1.1] | 1.0% [0.5, 1.6] | 2.0% [1.3, 2.8] | 39% [31, 49] |
| Pixels rising faster than 0.1 per decade | 4.7% [2.4, 8.0] | 4.5% [3.4, 5.6] | 4.2% [3.2, 5.2] | 4.2% [3.2, 5.3] | 1.7% [0.9, 2.5] |
| Pixels over 0.1 NDVI below their norm, last 12 months | 2.3% [1.2, 3.6] | 0.3% [0.1, 0.7] | 0.5% [0.2, 0.9] | 1.7% [0.8, 2.8] | 84% [79, 89] |
| Canopy pixels of 2017-18 now below the threshold | 5.8% [3.8, 8.3] | 0.8% [0.3, 1.5] | 0.5% [0.2, 0.9] | 2.1% [1.2, 3.0] | 4.6% [2.0, 7.4] |
| Below-threshold pixels of 2017-18 now above it | 7.1% [3.1, 11.3] | 16% [12, 21] | 16% [11, 19] | 7.5% [5.3, 10.3] | 7.5% [2.6, 14.6] |
| Turned to open water over the record | 1.0% [0.6, 1.5] | 0.2% [0.0, 0.4] | 0.2% [0.0, 0.5] | 0.4% [0.1, 0.7] | 0.3% [0.1, 0.6] |
| Embedding map: mangrove 2017-18, not 2024-25 | 1.9% [0.7, 3.7] | 0.4% [0.1, 0.8] | 0.2% [0.0, 0.5] | 0.4% [0.1, 0.7] | 6.7% [3.8, 9.8] |
| Coldest monthly minimum temperature, ERA5-Land | 10.2 C | 9.2 C | 8.5 C | 6.4 C | 17.6 C |

How to read it:

- **Baja mangroves are stable or slowly greening over 2017 to 2026 in this data.** No Baja area
  shows a current canopy deficit or a net decline.
- **La Paz differs from the rest of Baja**: the least canopy inside its mapped extent, a flat
  trend where the others rise, and the most pixels moving in both directions. Losses and gains
  across the canopy threshold are about equal there (5.8% down, 7.1% up), so this is turnover
  and noise near a threshold, not a measured net loss. It is the area the literature flags for
  urban pressure [1, 12]; this data neither confirms nor rules out that link.
- **Black River, Jamaica** is what a damaged site looks like in the same table.
- **Threshold-crossing rows** are sensitive to the threshold, which is local (section 2).
- **Open water** uses MNDWI > 0.2 and NDVI < 0.1 in most clear months. Against drone water
  labels its precision is 0.91 to 1.00 and its recall 0.31 to 0.79: what it flags is water,
  but it misses shallow and turbid water.
- **The two sources rarely flag the same pixels as lost** (0 to 20% overlap of pixels flagged
  by either), so neither pixel-level loss figure should be read as a loss map.
- The embedding change explains 53 to 60% of the pixel-level NDVI change in Baja and 79 to 89%
  in Jamaica, so the annual embeddings do track canopy change.

## 6. Follow-ups

Lead notes with the question and result of each are in `leads/`. Tables: `results/leads/`.

### 6.1 The change report's confirmed loss at the drone sites, by canopy

The change report's classifier (`models/change_logreg_k2.pt`) and rule, called unchanged
(`mangrove_embed.report.change_maps`): mangrove in both 2017 and 2018, not mangrove in both
2024 and 2025, confirmed when the lost pixels form a patch of at least 0.5 ha. Run on a window
around each site's drone chunks, padded by 640 m so patches are not cut.
Source: `results/leads/confirmed_loss_by_canopy.csv`, `confirmed_loss_patches.csv`.

| Drone cells | La Paz | Puerto San Carlos | Jamaica |
|---|---|---|---|
| Mapped mangrove in 2017 and 2018 | 2,799 | 2,815 | 12,995 |
| ... of which drone canopy under 5% | 28% | 19% | 41% |
| Confirmed loss (cells; patches) | 55; 1 | 0 | 117; 1 |
| ... on cells with canopy under 5% | 55 of 55 | none | 15 of 117 (13%) |
| ... on cells with canopy of 50% or more | 0 | none | 85 of 117 (73%) |
| Edge loss (cells) | 43 | 46 | 105 |
| ... on cells with canopy under 5% | 43 of 43 | 26 of 46 (57%) | 95 of 105 (90%) |

- **Share of confirmed-loss area on no-canopy cells:** all of it at La Paz, 13% in Jamaica,
  and there is no confirmed loss on the Puerto San Carlos chunks. Pooled, 70 of 172 cells
  (41%), but that pools two patches and should not be quoted as a rate.
- **Jamaica: the patch rule works.** The confirmed patch (3.3 ha in the window) lies mostly on
  closed canopy, and Sentinel-2 agrees that it changed: median NDVI 0.77 in 2017-18 and 0.59
  in the last 24 months. Edge loss is the part that sits on no-canopy cells.
- **La Paz: it does not.** The one confirmed patch (0.58 ha) is entirely on cells the drone
  labellers called bare soil or mud in July 2018, with NDVI of -0.02 in 2017-18 and -0.06 now.
  Nothing was lost there; the map changed its mind about a flat. The change report counts 11 ha
  of confirmed loss across its Baja sample, so a case like this is not negligible at that scale.
- **The report's rule is far more conservative than a year-pair comparison.** Its pixel-level
  loss rate on these cells is 1.6 to 3.5%, against the 2.5 to 56% two-year flips of answer 5,
  because both end years must agree and the model differs.
- **Canopy-date limitation.** Canopy is known only at the flight (July and May 2018 in Baja,
  at the start of the period; March 2022 in Jamaica, in the middle). A Jamaican cell with no
  canopy in 2022 could have lost it between 2018 and 2022; the Sentinel-2 split covers that
  gap, and it puts all 117 confirmed-loss cells among those that were green in 2017-18.
  Confirmed gain in Jamaica (484 cells) cannot be judged, because the gain years come after
  the flight.
- This is two patches at two sites. It shows that the patch rule can pass a false loss on a
  tidal flat and can pass a real one; it does not give the false share of the report's total.

### 6.2 Hurricane Odile, September 2014, with Landsat

Odile made landfall just east of Cabo San Lucas at 0445 UTC on 15 September 2014 at 110 kt
(category 3) and moved up the peninsula: 90 kt at 1200 UTC about 60 km west of La Paz, 75 kt
at 1800 UTC near Ciudad Constitución, a tropical storm by 0600 UTC on the 16th [22]. The
distances to towns are estimated from the report's best-track points, not stated in it. The
report says nothing about mangroves.

Same placebo design as section 3, with Landsat 8 and 9 surface-reflectance NDVI (30 m, monthly
medians, April 2013 to November 2026) at the same sampled pixels. Hurricane Norbert passed
offshore nine days earlier, so the Magdalena Bay rows cover both storms.
Source: `results/leads/landsat_storms.csv`.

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
  riparian vegetation and was read only as a search summary [25].

### 6.3 Surface reflectance beside top-of-atmosphere

Sentinel-2 surface reflectance (`COPERNICUS/S2_SR_HARMONIZED`) with the same cloud mask, same
pixels, both products over January 2019 to November 2026. Source: `results/leads/sr_vs_toa.csv`.

| Pixels with NDVI drop > 0.1, 1-4 months after | Top-of-atmosphere | Surface reflectance | Pixel-level correlation of the change |
|---|---|---|---|
| Melissa, Black River | 93.6% [90.3, 96.0] | 93.2% [90.0, 95.7] | 0.99 |
| Beryl, Black River | 31.1% [20.9, 41.3] | 30.6% [21.5, 40.7] | 0.98 |
| Beryl, Portland Bight | 13.6% [9.9, 17.9] | 13.9% [10.3, 18.7] | 0.96 |
| Melissa, Portland Bight | 7.5% [5.7, 9.5] | 6.8% [5.0, 9.0] | 0.94 |
| Beryl, east coast (control) | 5.1% [1.7, 12.2] | 10.3% [5.5, 17.9] | 0.91 |
| Melissa, east coast (control) | 1.8% [1.0, 2.8] | 1.2% [0.4, 2.3] | 0.87 |

| Rain association, Spearman r (3, 6, 12 months) | Top-of-atmosphere | Surface reflectance | p, surface reflectance |
|---|---|---|---|
| La Paz | 0.42, 0.41, 0.34 | 0.45, 0.46, 0.44 | all < 0.001 |
| Puerto San Carlos | 0.47, 0.44, 0.44 | 0.27, 0.18, 0.28 | 0.034, 0.376, < 0.001 |
| Magdalena Bay to La Paz | 0.55, 0.51, 0.57 | 0.38, 0.30, 0.41 | all < 0.001 |
| Baja north | 0.57, 0.56, 0.49 | 0.57, 0.59, 0.57 | all < 0.001 |

- **Storm damage shares do not depend on atmospheric correction** where there is damage: they
  move by under one point and the same pixels drop. The east-coast control after Beryl doubles
  (5% to 10%), above its storm-free range of up to 7.5% under surface reflectance, so small
  shares near the placebo range are not robust to the product.
- **The rain association survives at La Paz and in the north and weakens around Magdalena
  Bay.** At Puerto San Carlos the 6-month correlation falls to 0.18 and is not distinguishable
  from chance. Part of the top-of-atmosphere association there comes from the atmosphere, not
  the canopy. The association is positive in every Baja area under both products, and the
  Jamaica correlations stay at or below 0.14 under both.
- Surface-reflectance NDVI is about 0.14 to 0.16 higher than top-of-atmosphere, so thresholds
  (section 2) must be refitted if the product changes.

### 6.4 Sourcing

Beryl, Melissa and Odile facts now come from the National Hurricane Center's final Tropical
Cyclone Reports [22-24]; none is preliminary. The Beryl report disagrees with itself on
intensity near Jamaica (see [23]).

## Recompute for a new area

Needs the repo's Python environment and Earth Engine access. About 2 to 10 minutes per box.

```bash
export PYTHONPATH="$PWD/wp/8_risk_factors:$PWD/src"     # ";" instead of ":" in Windows Git Bash
cd wp/8_risk_factors
python -m risk.pull --bbox -109.75 23.0 -109.65 23.1 --name san_jose_estuary   # west south east north
python -m risk.indicators --areas san_jose_estuary --event "Norma:2023-10-21"
```

This samples 1,500 pixels inside the GMW 2020 extent of the box, caches Sentinel-2 monthly
indices, embeddings, rainfall, temperature and IBTrACS storms under `data/san_jose_estuary/`,
and adds the area's rows to `results/indicators.csv`, `results/events.csv` and
`results/series/`. Storms after May 2024 must be given with `--event`. The canopy threshold is
read from `results/drone_threshold.json` (0.32, fitted on the two Baja drone sites); replace it
for other coasts.

Everything, from the repo root (about 40 minutes of Earth Engine requests, cached):

```bash
bash wp/8_risk_factors/run_all.sh
pytest wp/8_risk_factors        # synthetic data only, no Earth Engine

# follow-ups of section 6, from wp/8_risk_factors (about 30 more minutes of Earth Engine requests)
python -m risk.lead_pull all && python -m risk.lead_patch
python -m risk.lead_analysis landsat && python -m risk.lead_analysis sr
```

## Files

| File | Content |
|---|---|
| `results/indicators.csv` | every indicator per area with interval, n, unit, source, note |
| `results/storm_table.csv`, `results/events.csv` | one row per area and storm; the dated events used |
| `results/series/<area>.csv` | area-median monthly NDVI, NDMI, MNDWI, anomalies, rain, temperature |
| `results/drone_canopy_agreement.csv` | IoU, precision, recall of candidate canopy maps and of the open-water rule |
| `results/drone_canopy_fraction.csv` | error of canopy-fraction estimates, inside a site and across sites |
| `results/drone_threshold.json`, `results/drone_threshold_sensitivity.csv` | NDVI canopy thresholds and variants |
| `results/drone_groups.csv`, `results/drone_series.csv`, `results/drone_correlation.csv` | indicators and monthly NDVI by drone canopy cover; rank correlations |
| `results/summary.csv` | team format |
| `results/classifier_check.csv` | the comparison model's check on the shared labelled points |
| `risk/` | `pull`, `classifier`, `drone_check`, `indicators`, `figures`; `core` and `analysis` hold the tested maths |

Nothing derived from the drone data is committed except aggregate tables (group medians and
scores). The 10 m rasters and per-pixel tables stay in the gitignored `data/`.

## Limits

- **Three drone sites, 13 chunks, one flight each.** La Paz rests on one chunk. Canopy cover is
  known only at the flight date (2018 in Baja), so later splits by canopy assume it held.
- **Points are sampled inside the GMW 2020 extent**, so mangrove gained outside it is not seen,
  and every "extent" share inherits GMW's errors.
- **Top-of-atmosphere reflectance** with Cloud Score+ masking, monthly medians. Haze, sun angle
  and tide stage add noise; subtracting each pixel's seasonal norm removes the repeatable part.
  With surface reflectance the storm shares are unchanged and the rain association weakens in
  Magdalena Bay (section 6.3).
- **The embedding map** is the repo's logistic regression fitted on the shared 2020 labelled
  points of all 11 regions, so `mexico_pacific` and `jamaica` are in its training data. Its
  leave-one-region-out IoU on those balanced labelled points is 0.67, which is not the chip
  metric of the main README and should not be compared with it.
- **Storm-free years are few in Baja** (five to seven per storm month), and most years have a
  storm somewhere on the coast, so embedding distances there mostly lack a storm-free baseline.
- **Baja has one dated disturbance with a detectable signal, Odile 2014, and it is modest**
  (section 6.2). Every other Baja result is a null (storms since 2017), a cross-section
  checked by drone (canopy) or an association (rain). The Jamaica hurricanes carry the proof
  that the method detects heavy damage.
- Encroachment, hydrological alteration, erosion and sea-level effects were scoped but not
  demonstrated.

## Sources

Verification: [V] paper or publisher page opened and read; [M] bibliographic record only, the
finding comes from a search snippet; [S] search-result abstract only. The literature and the
hurricane reports were read by search subagents, not by the author of the analysis. Storm
facts for Odile, Beryl and Melissa are from the National Hurricane Center's final Tropical
Cyclone Reports [22-24]; none is preliminary. Baja storms other than Odile are taken from
IBTrACS as distributed in Earth Engine.

1. Ávila-Flores G. et al. 2020. Sustainability 12:858. doi:10.3390/su12030858 [V]
2. Hsu A.J. et al. 2020. Remote Sensing 12:3986. doi:10.3390/rs12233986 [V]
3. González-Rivas D.A. et al. 2025. Diversity 17:99. doi:10.3390/d17020099 [V]
4. Morales Viscaya J.A., Tenorio-Fernández L. 2026. EGUsphere preprint. doi:10.5194/egusphere-2026-983 [V, abstract]
5. Taillie P.J. et al. 2020. Environmental Research Letters 15:064010. doi:10.1088/1748-9326/ab82cf [V]
6. Turner H.C. et al. 2023. Remote Sensing 15:2495. doi:10.3390/rs15102495 [V]
7. Routhier M.R. et al. 2025. Remote Sensing 17:2485. doi:10.3390/rs17142485 [V]
9. Martinez M., Osland M.J. et al. 2024. Ecosystems. doi:10.1007/s10021-023-00871-z [M]
10. Cavanaugh K.C. et al. 2018. Global Ecology and Biogeography. doi:10.1111/geb.12751 [M]
11. López-Medellín X. et al. 2011. Journal of Vegetation Science 22:143-151. doi:10.1111/j.1654-1103.2010.01232.x [M]
12. Mongabay Latam, 6 Nov 2024, on the La Paz mangrove threat index. https://es.mongabay.com/2024/11/mexico-herramienta-cientifica-preve-perdidas-de-manglar-e-impulsa-defensa-comunitaria/ [V]
13. Jamaica Gleaner, 2 Feb 2026. https://jamaica-gleaner.com/article/news/20260202/over-2000-hectares-mangrove-forests-impacted-hurricane-melissa [V]
15. Ezcurra E. et al. 2016. PNAS 113:4404 [S]
19. Lovelock C.E. et al. 2017. Scientific Reports. doi:10.1038/s41598-017-01927-6 [S]
21. Vázquez-Lule A. et al. 2019. Environmental Research Letters; data doi:10.3334/ORNLDAAC/1853 [S]
22. Cangialosi J.P., Kimberlain T.B. Hurricane Odile (EP152014). National Hurricane Center Tropical Cyclone Report, 19 Dec 2014, revised 4 Mar 2015. https://www.nhc.noaa.gov/data/tcr/EP152014_Odile.pdf [V]
23. Beven J.L., Fritz C., Alaka L. Hurricane Beryl (AL022024). NHC Tropical Cyclone Report, 23 Jan 2025, revised 1 May 2025. https://www.nhc.noaa.gov/data/tcr/AL022024_Beryl.pdf [V]. Its narrative gives 90 to 95 kt near Jamaica while its best-track table gives 120 kt at 1800 UTC 3 July; the table agrees with the operational advisories and is used here.
24. Kelly L., Álamo N., Mahoney A. Hurricane Melissa (AL132025). NHC Tropical Cyclone Report, 25 Feb 2026, revised 19 May 2026. https://www.nhc.noaa.gov/data/tcr/AL132025_Melissa.pdf [V]
25. Shiba-Reyes M. et al. 2020. Revista Chapingo Serie Ciencias Forestales y del Ambiente. doi:10.5154/r.rchscfa.2020.03.011 [S; DOI inferred from the URL]

Data: Landsat 8 and 9 Collection 2 Level 2 (USGS); Sentinel-2 surface reflectance (Copernicus);
Sentinel-2 harmonized TOA and Cloud Score+ (Copernicus, Google); AlphaEarth annual
embeddings (Google); Global Mangrove Watch v3 (2020); ESA WorldCover v200; JRC Global Surface
Water; CHIRPS daily; ERA5-Land monthly; IBTrACS v4, all read through Earth Engine.
