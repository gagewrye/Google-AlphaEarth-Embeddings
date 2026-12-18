# WP10: public aerial and drone datasets for the AlphaEarth fusion test

**Question:** on which public, non-coastal sub-0.3 m segmentation datasets can WP9's test be repeated:
does adding the AlphaEarth annual embedding (and Sentinel-2) to high-resolution imagery improve
land-cover segmentation on held-out sites? This package is a survey, a feasibility check and data
preparation. Nothing was trained and no GPU was used.

Branch `wp/10_public_drone`, work of 2026-12-18. Every number below comes from a script in
`pubdrone/` and a table in `results/` (commands at the end). The search is logged query by query in
`SEARCH_LOG.md`.

## Answer

1. **One dataset passes every requirement: FLAIR-HUB (IGN France).** It has 0.2 m aerial
   orthophotos with 15 land-cover classes in 70 departements, flown 2017-2022 (mostly 2019-2021), as Lambert-93
   GeoTIFFs under the Etalab open licence. It is prepared here in WP9's tile format: 214 ROIs in 69
   departements (72 domains), 18,605 tiles of 512 px, with AlphaEarth (every year 2017-2025) and
   Sentinel-2 rasters per ROI. 26 GB on disk.
2. **Nothing at 0.1 m or finer passes.**
   - DroneDeploy's download is dead and it has no licence.
   - The Serbia UAV set (0.04 m, 27 sites) has sparse segment labels and no licence on its
     processed record.
   - Most drone benchmarks ship no coordinates.
   - The only 0.1 m route found is to build labels from national vector data (SWISSIMAGE 10 cm +
     swissTLM3D, or the Dutch 7.5 cm orthophoto + BGT).
3. **Earth Engine works within the restricted quota.** 3,193 requests (422 at the flight year,
   2,771 for the date controls) all succeeded. The full pull for 214 ROIs took 28 minutes of wall
   time with 3 workers: 0.95 s per embedding request, 2.1 s per Sentinel-2 composite (median).
4. **Georeferencing is good.** All 18,675 patches read match their metadata grid. The aerial
   imagery sits a median of 4 m (Sentinel-2) or 3 m (embedding) from where the 10 m data says it
   should; 97-99% of ROIs are within 10 m.
5. **FLAIR is not new ground.** PinMix (8 Dec 2026) fused AlphaEarth with FLAIR aerial imagery on
   held-out domains (+0.1 to +1.5 mIoU). FLAIR #2 / FLAIR-HUB fused Sentinel-2 (+0.2 to +2.9). A
   FLAIR run would test whether WP9's large held-out-site gain survives when training already spans
   about 50 departements. The published numbers suggest it will be much smaller.
6. **Estimated cost of the WP9 arm set:** 105 ResNet18 runs (7 splits x 15) in about 9 GPU-hours.
   Allow 13 with a 1.5x margin. The official split alone is 15 runs, about 1.3 hours.

## Ranked datasets

Requirements: pixel labels with several classes, georeferencing good enough for a 10 m grid,
capture year in or near 2017-2025, GSD 0.3 m or finer, several separate sites, free download with
a licence that allows research and publication. "V" = verified by this package (file read or
official page opened, see `SEARCH_LOG.md`); everything else comes from the official pages as
logged and was not checked against the data.

| rank | dataset | classes | GSD | sites | years | georeferencing | size | licence | verdict |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **FLAIR-HUB** (IGN), [HF IGNF/FLAIR-HUB](https://huggingface.co/datasets/IGNF/FLAIR-HUB) | 19 COSIA codes, 15 in the official benchmark (V, labels read) | 0.2 m (V) | 74 domains = 70 departements, 4 flown twice; 2,822 ROIs (dataset card); 241,100 patches (V, metadata) | aerial 2017 (100 patches), 2018-2022 (V, metadata dates) | GeoTIFF, EPSG:2154, every patch checked against the metadata bounds (V) | 726 GB total; RGBI 241 GB; labels 1.8 GB (V) | Licence Ouverte / Etalab 2.0, [text](https://github.com/etalab/licence-ouverte/blob/master/open-licence.md) | **usable, prepared** |
| 2 | FLAIR #1/#2, [HF IGNF/FLAIR-1-2](https://huggingface.co/datasets/IGNF/FLAIR-1-2) | same labels | 0.2 m | 55 domains, subset of FLAIR-HUB | 2018-2021 (V, metadata JSON) | EPSG:2154 centroids in metadata (V) | 121 GB (V) | Etalab 2.0 | usable, but contained in FLAIR-HUB; not prepared separately |
| 3 | Serbia UAV land cover, [Zenodo 14062530](https://zenodo.org/records/14062530) | 9 | 0.043 m (V, one site) | 27 sites, ~7 ha each (V: Zlot 326 x 217 m) | 2017-2018 | GeoTIFF, UTM 34N (V, .prj and one orthomosaic) | 9.2 GB (V) | **none stated** on the processed record (V, Zenodo API); the raw-image record 14169485 is CC BY 4.0 | marginal: labels are sparse OBIA segments, median 0.30 ha per site for training (V, `results/serbia_labels.csv`); a site is ~700 Sentinel-2 pixels; licence unresolved |
| 4 | LandCover.ai | 4 + background | 0.25 / 0.5 m | 41 orthophotos, Poland | 2015-2018 | GeoTIFF EPSG:2180 | not checked | CC BY-NC-SA 4.0 | marginal: 4 classes, mostly before the embedding's 2017 start |
| 5 | OpenEarthMap | 8 | 0.25-0.5 m | 97 regions, 44 countries | mixed, not stated | not stated | 9.1 GB | CC BY 4.0 + per-source NC terms | marginal: most of it coarser than 0.3 m, georeferencing unverified |
| 6 | OAM-TCD (Restor) | tree / canopy | 0.1 m | global, 5,072 tiles | per tile via OAM metadata | GeoTIFF EPSG:3395 | 3.6 GB | CC BY 4.0 (+ NC subsets) | marginal: two classes only; good for a 0.1 m tree-cover follow-up |
| 7 | NYC land cover 2017 / 2021 | 8 | 0.15 m | one city | 2016-2022 | COG | 4.9 GB | 2021: CC BY-NC-SA | out: one site, labels are a LiDAR/OBIA product |
| - | DroneDeploy Segmentation Benchmark | 6 | 0.1 m | ~55 scenes, US (not stated officially) | not stated | **unknown** | 9 GB | **none** | **out: download dead** (Dropbox "File Deleted" / error, V), no licence, no mirror on Hugging Face (V) |
| - | build your own: SWISSIMAGE 10 cm + swissTLM3D land cover | from vectors | 0.1 m | all Switzerland | 2017-2025 | COG EPSG:2056 | 2.4 TB national | swisstopo OGD (free, attribution) | possible 0.1 m route; labels would be rasterised topographic polygons, not photo-interpretation |
| - | build your own: Netherlands 7.5 cm orthophoto + BGT | from vectors | 0.075 m | whole country | 2021- | yes | large | CC BY 4.0 + CC0 | as above |

**Out, no georeferencing shipped** (do not re-check): FloodNet, RescueNet, UAVid, VDD, UDD, Semantic
Drone Dataset (TU Graz), Agriculture-Vision (field-relative positions only), LoveDA, Hi-UCD, DLR
SkyScapes (GPS on request), MESSI (per-image poses, not orthomosaics).
**Out for other reasons:** ISPRS Potsdam and Vaihingen (one city each, capture year not stated;
Vaihingen is usually given as 2008), Open Cities AI and Inria (buildings only), DFC2018 Houston
(one site), GeoNRW (1 m), WeedMap (crop/weed, two fields), NEON tree crowns, ReforesTree,
MillionTrees (boxes or one class), TreeSatAI (patch classification), Quebec trees (one forest),
CRASAR-U-DROIDs (buildings), Urban Garden (one city, garden-scale classes).
**Not checked:** Danish and Estonian national orthophotos, OpenEarth-OVS44, SemanticSeg4EO,
MDAS, DLRSD, andrematte/dam-segmentation, Zenodo 20332029.

**Nothing found at 0.1 m or finer passes all six requirements.** The finest usable dataset is
FLAIR-HUB at 0.2 m.

## Prior work on these datasets (read before writing the paper)

A sub-agent searched arXiv, OpenAlex (711 works citing the AlphaEarth paper, keyword-filtered),
Semantic Scholar (partly rate-limited), GitHub and the web (log in `SEARCH_LOG.md`). It read the
papers marked "full" through a fetch tool, often only the first 100,000 characters; "abstract" means
abstract only. I did not reread them. **FLAIR is not virgin ground for this question:**

- **PinMix** (Jia, Marsocci, Vergauwen, Nascetti, arXiv 2612.13028, 8 Dec 2026; full). Fuses
  AlphaEarth with frozen DINOv3 features of the image, including **m-FLAIR-2 (0.2 m aerial, official
  held-out domains)**. On m-FLAIR-2 its table gives AlphaEarth alone 32.7 mIoU, DINOv3 alone 53.4,
  concatenation 53.4 to 54.9, so +0.1 to +1.5 from AlphaEarth. No PinMix number on m-FLAIR-2. This is
  the closest predecessor: same embedding, same dataset, held-out domains. It differs from WP9 in
  using a frozen foundation backbone and a coordinate read-out instead of a trained U-Net with
  bottleneck injection, and in having no drone data.
- **FLAIR #2 / U-T&T** (Garioud et al., arXiv 2305.14467 and NeurIPS 2023 D&B 2310.13336; full).
  Sentinel-2 time series injected at every encoder stage of an aerial U-Net, 10 held-out
  departements: +0.2 to +2.9 mIoU over aerial only (54.7 to 56.9 at best, like-for-like about
  +1.7). Largest class gains: bare soil, vineyard, coniferous, impervious, building. The 2023
  challenge winner (Straka & Gruber, WACVW 2024) built on U-T&T and reached 0.641; no clean
  aerial-only ablation.
- **FLAIR-HUB paper** (arXiv 2506.07080; full; also printed on the dataset card). Held-out
  departements: aerial only 64.1 mIoU, aerial + Sentinel-2 64.7, aerial + S1 + S2 64.9, Sentinel-2
  alone 34.2.
- **LF-DLM** (Dimitrovski et al., arXiv 2410.00469; full): late fusion with Sentinel-2 on FLAIR #2,
  62.81 to 63.10 (+0.3).
- **Robinson et al., CVPR 2019** (full): Landsat concatenated to 1 m NAIP in a U-Net, tested on
  held-out regions, +9.5 to +25.0 Jaccard. The conceptual predecessor of "coarse satellite context
  helps a sub-metre model in a new region".
- **Zhou et al., arXiv 2611.08095** (Nov 2026; full): 0.1 m Swiss aerial + AlphaEarth (late fusion)
  for tree-species share regression at 30 m, spatial block CV: AlphaEarth worth about +0.02 R2.
- **Ma et al., "Earth Embeddings in Environmental Remote Sensing", arXiv 2611.13612** (Nov 2026; the
  relevant section read in full): AlphaEarth concatenated to 0.6 m NAIP in a U-Net for tree crowns
  **did not help** (F1 0.74 to 0.72); split not geographic. A negative result to cite.
- AlphaEarth with 2-4 m satellite imagery: SSDM (arXiv 2604.19591; +10.9 to +12.7 mIoU, not
  geographic splits) and SAGE-Net (Remote Sensing 18:3540; random and blocked splits). Sentinel-2
  with 0.9 m Jilin-1 for burn severity (Fire 9:570; abstract): gains mainly across fires. Sentinel-2
  with UAV at one mining site, UAV degraded to 2 m (Appl. Sci. 16:12018). OmniSat, AnySat
  (FLAIR as a benchmark) and LandCover.ai + Sentinel-2 in DeepLabV3+ (arXiv 2503.22909) are background.
- The AlphaEarth paper (arXiv 2507.22291) evaluates only sparse point labels; no dense segmentation
  and no aerial or drone imagery.

**Not found:** AlphaEarth (or any 10 m embedding) fused with drone imagery; injection at a U-Net's
stride-32 map compared with other injection points; a within-site against held-out-site comparison
at drone resolution. On FLAIR, the published gains from Sentinel-2 or AlphaEarth on held-out
departements are small (+0.1 to +2.9 mIoU). A FLAIR experiment would therefore test whether WP9's
held-out-site gain (+0.06 to +0.20 IoU at 0.1 m) survives in a setting where the training set already
spans about 50 departements. It is not a first.

## FLAIR-HUB: what was prepared

**How (no full download).** FLAIR-HUB stores each departement's aerial imagery as one 2-14 GB zip.
`pubdrone/hf.py` reads single members out of those zips with HTTP range requests, so only the
patches needed are transferred: 18.5 GB for 18,675 patches, in 30 minutes with 6 threads.
Metadata (patch geometry, ROI, flight date, label counts, official split) came the same way, as
27 MB out of a 2.1 GB archive. Label zips (20-60 MB per departement) were downloaded whole. No
archive was extracted to its own paths, and no code from the dataset was run.

**What was drawn** (`flair_index.py`, seed 0): 3 ROIs per domain among ROIs of at least 50
patches, and at most 100 patches per ROI. One ROI is a contiguous block of about 1 km² and is one
WP9 "chunk"; the domain (departement + flight year) is the WP9 "site". Two domains have no ROI of
50 patches and are missing: D033-2018 (D033 is still covered by its 2021 flight) and D054057-2018
(Meurthe-et-Moselle / Moselle, 123 small ROIs). Lowering `min_roi_patches` would bring it in.

**Result** (`results/flair_prepared.csv`, `results/disk.csv`):

| | |
|---|---|
| domains / departements / ROIs (chunks) | 72 / 69 / 214 |
| tiles (512 px at 0.2 m, 102 m) | 18,605; 70 patches dropped as under 10% labelled |
| official split of the ROIs (FLAIR-HUB) | 122 train, 44 validation, 48 test (`selection.json`) |
| flight years of the prepared domains | 2017: 1 (D080-2017, one ROI), 2018: 3, 2019: 16, 2020: 25, 2021: 25, 2022: 2 |
| class shares of labelled pixels | deciduous 18.3%, herbaceous 16.6%, agricultural 14.6%, impervious 9.8%, building 6.6%, water 6.0%, brushwood 5.8%, pervious 5.6%, coniferous 5.5%, bare soil 4.2%, vineyard 3.2%, plowed 2.7%, snow 0.9%, greenhouse 0.17%, pool 0.03% |
| disk | tiles 24.4 GB, 10 m rasters 1.5 GB, 1.6 m aggregates 0.5 GB, raw metadata and label zips 2.1 GB, Serbia label shapefiles 0.4 GB; 28.9 GB in all |

**Files, per chunk, under `data_dir`** (format of WP9 `fusion/tiles.py --hand`, read by WP9's
`data.py` unchanged; a copy is in `pubdrone/wp9_data.py`):
`tiles8/<chunk>/images.npy` (uint8 [N,3,512,512] RGB), `labels.npy` (class 0-14, 255 ignored),
`cls.npy` (raw COSIA code), `pos.npy`, `meta.json` (site, crs, res 0.2, ROI corner, `tile_class_px`);
`ee/<chunk>_ae<year>.npz` for 2017-2025 and `ee/<chunk>_s2_<tag>.npz` for the flight year ±1, ±2
(within 2017-2025) and `off`; `chunks8.json`, `sites.json`, `splits.json`. The NIR band and the
elevation model are not used, so the aerial input is RGB, as in WP9. NIR is kept only in the
1.6 m aggregates.

**At 0.2 m, a WP9 stride-32 cell is 6.4 m**, so a 448 px training crop covers 90 m and its satellite
map 14 x 14 cells over about 9 x 9 Sentinel-2 pixels. In WP9 at 0.1 m that was 3.2 m and about
5 x 5 pixels. The code needs no change (`cell_index` uses the chunk's resolution). The test
`test_wp9_dataset_reads_prepared_tiles` checks the geometry on synthetic data.

## Proposed splits and class lists

`python -m pubdrone.splits` writes `splits.json` (WP9's `splits8` form: chunk names) and
`results/flair_splits.csv`. A departement flown in two years is always held out whole.

| split | what is held out | test chunks / tiles | train chunks / tiles | test departements |
|---|---|---|---|---|
| `official` | FLAIR-HUB's 16 benchmark test departements; comparable to the dataset paper's LC-A / LC-D rows | 48 / 4,323 | 166 / 14,282 | 16 |
| `region0`..`region4` | one of five geographic regions (k-means on departement centroids, seed 0; `results/flair_regions.csv`), so no neighbouring departement of the region trains | 24-57 / 2,148-4,925 | 157-190 / 13,680-16,457 | 7-18 |
| `within` | one ROI per domain, the domain's other ROIs train (WP9's "chunks held out within site") | 71 / 6,257 | 143 / 12,348 | 69 (shared with training) |

In `within`, every test ROI is at least 512 m from the nearest training ROI of its domain (median
28.7 km). WP9 required 100 m.

**Recommendation:** run `official` first. It is the one with published baselines. Then run the five
region folds as the main held-out-site result, and `within` as the within-site contrast. That
mirrors WP9's site-held-out against chunks-held-out comparison.

**Classes.** `labels.npy` holds the official FLAIR-HUB benchmark list, 15 classes (`config.yaml`
`classes`): building, greenhouse, swimming pool, impervious surface, pervious surface, bare soil,
water, snow, herbaceous vegetation, agricultural land, plowed land, vineyard, deciduous, coniferous,
brushwood. COSIA 15-18 (clear cut, ligneous, mixed, undefined) are ignored (255), as in the
benchmark. `cls.npy` keeps the raw code. `train_lc.py --classes coarse` maps these on the fly to 11
classes: greenhouse and pool into building, plowed into agricultural, snow ignored. Use coarse for
the paper's main table: snow, greenhouse and pool are under 0.2% of pixels (see "What was
prepared"), and the official list for comparison with published numbers.

## Earth Engine

Project `intricate-web-334523`. The client warns on every call that the project "has exceeded its
noncommercial compute quota and is now in restricted mode". Every request still succeeded: no
retry was needed and no quota error was raised (`results/ee_fetch.csv`, from the per-request log).

| input | requests | median s | p90 s | MB written | wall time |
|---|---|---|---|---|---|
| AlphaEarth, 2017-2025, 214 ROIs | 1,926 | 0.95 | 1.72 | 1,303 | in the runs below |
| Sentinel-2 L1C composite (flight window in 5 years, plus off-season) | 1,273 | 2.14 | 4.73 | 181 | in the runs below |

- Flight year only (one AlphaEarth and one Sentinel-2 raster per ROI, what a run without date
  controls needs): 422 requests in 302 s with 3 workers. Plus 6 from the first feasibility test.
- Everything (date controls included): 2,771 more requests in 1,664 s. The full pull is 28 minutes.
- One ROI (~1.2 km² with the 60 m margin) is ~13,000 10 m pixels: about 0.7 MB of embedding
  (float16, compressed) per year.
- Sentinel-2 settings are WP9's: `COPERNICUS/S2_HARMONIZED` top-of-atmosphere, Cloud Score+
  `cs_cdf >= 0.6`, median over the flight month ±1. The flight month is the departement's most
  common aerial date from the FLAIR-HUB metadata (`sites.json`). Surface reflectance
  (`S2_SR_HARMONIZED`) covers France from 2018 at least; L1C was kept only so that the inputs
  match WP9.
- FLAIR-HUB ships its own Sentinel-2 time series (38.6 GB), not used here. Our composite matches
  WP9; theirs would allow a time-series branch like U-T&T.

## Registration

**Per patch (`flair_tiles.py`):** every one of the 18,675 patches read had CRS EPSG:2154, 0.2 m
pixels, no rotation, an origin equal to the dataset's metadata bounds, and a label grid equal to
the image grid. No patch was dropped for a georeferencing reason; 70 were dropped as under 10%
labelled.

**Against the satellite grids (`align.py`, `results/flair_registration.csv`)**, one ROI per
domain, 72 ROIs. The aerial NDVI was moved on a 2 m grid within ±20 m and averaged into native UTM
10 m pixels. It was compared with Sentinel-2 NDVI (R² of a line) and with the embedding (R² of a
64-band least-squares fit). + = the aerial image fits best moved east / north.

| input | median best offset | quartiles | share within 10 m | mean (dx, dy) | median R² at best | median R² lost 10 m away |
|---|---|---|---|---|---|---|
| Sentinel-2 NDVI | 4.0 m | 2.0-4.5 m | 97% (70 of 72) | (+3.2, -1.2) m | 0.79 | 0.099 |
| AlphaEarth | 2.8 m | 2.0-2.8 m | 99% (71 of 72) | (+1.6, -0.8) m | 0.81 | 0.021 |

- The two estimates agree to within a pixel. The aerial patches sit on the satellite grids to
  within about half a pixel, better than WP9's drone chunks (Jamaica about 2 m; La Paz half a pixel;
  Puerto San Carlos one pixel).
- The exceptions are poorly determined, not misplaced. D018-2020_AA-S1-5 has a Sentinel-2 fit of
  R² 0.06 (flat NDVI), so its (20, 16) m is meaningless; the embedding puts it at (4, -20) m.
  D085 and D005 have Sentinel-2 R² of 0.45-0.52.
- As in WP9, the embedding's fit is flat near its peak (0.02 R² lost 10 m away). Its offsets
  resolve a few metres at best.
- **Grid placement on our side** (`fetch_ee.py`). The 10 m rasters are on Lambert-93 grids with a
  node on the native UTM node at each ROI centre. EE resamples by nearest neighbour. In UTM 31 (45 of
  70 departements, around 3°E) the two grids are nearly parallel, and the requested cell centres lie
  under 1 m from the native pixel centres. In UTM 30 and 32 they rotate apart: 3.9 m mean, 7.1 m
  maximum (`results/ee_fetch.csv`). That is under the one-pixel shift that cost WP9's models less
  than 0.01 IoU.
- **Visual check:** `python -m pubdrone.overlay` draws the aerial mosaic with the 10 m grid beside
  the Sentinel-2 composite and the embedding's first three principal components. I looked at four
  ROIs (D004, D029, D061, D091). Roads, a running track and the coastline line up. These figures
  are imagery and are not committed.

## GPU estimate for the WP9 arm set

`results/gpu_estimate.csv` (`pubdrone/gpu_estimate.py`). Per split: 4 arms (aerial only,
+ Sentinel-2, + AlphaEarth, + both) x 3 seeds, plus "both, shuffled in training" x 3 seeds = 15
runs. The missing-input (`mean`), shuffled-input, shift and date controls are evaluation variants
of those runs (32 variants for the "both" arm), as in WP9's `train8.py`.

| split | test tiles | minutes per run | GPU-hours (15 runs) |
|---|---|---|---|
| official | 4,323 | 5.1 | 1.3 |
| region0-4 | 2,148-4,925 | 3.9-5.4 | 1.0-1.4 each, 6.0 together |
| within | 6,257 | 6.1 | 1.5 |
| **all 7 splits** | | | **8.8 (105 runs)** |

- Basis: training = the median of WP9's 36 8-class runs (143 s for 5 x 6,000 crops; same model,
  crop, batch, loader). Evaluation = 14 ms per test item to build the tile and all 32 satellite
  maps, measured here on CPU over 60 prepared tiles, divided by 4 loader workers, plus WP9's
  measured forward times. Start-up = 24 s to load all rasters (measured).
- This assumes the WP9 machine (RTX 5090) and that loading 0.2 m tiles costs what 0.1 m tiles did
  (same pixel count). Allow 1.5x for queueing and W&B: about **13 GPU-hours for everything** or
  **2 hours for the official split alone**.
- Not included: SegFormer runs, the FiLM / early designs, and longer schedules. With 14,000-16,000
  training tiles in 50+ departements, 5 x 6,000 crops is under two passes over the data. WP9's
  schedule check found 5 epochs enough at 0.1 m, but that was not tested here.

## Needs the coordinator's decision

1. **Whether FLAIR is worth GPU time given PinMix and FLAIR #2.** It is the only dataset that
   qualifies, and it fits the paper's "broader than mangroves" aim. But the gain from Sentinel-2 or
   AlphaEarth on FLAIR's held-out departements is already published as small. Our contribution would
   be the WP9 design (stride-32 injection, controls, within- against held-out-site) on 69
   departements. A small or null gain is a likely and still reportable outcome. Suggested: run the
   official split first (2 GPU-hours) and decide on the region folds from that.
2. **The resolution caveat.** FLAIR is 0.2 m aerial, not drone and not 0.1 m. The paper title says
   "drone imagery". Either broaden it to "aerial and drone" or treat FLAIR as a robustness check.
3. **A 0.1 m second dataset needs a build, not a download.** Candidates: SWISSIMAGE 10 cm with
   swissTLM3D land cover (2017-2025, open, all of Switzerland), or Dutch 7.5 cm with BGT. Either is
   a new work package: vector-to-raster labels, much larger downloads, label quality not checked.
4. **Serbia UAV (0.04 m, 27 sites).** Usable only for a sparse-label test, and its processed record
   carries no licence. Contacting the authors is not allowed here, so it stays out unless the
   coordinator accepts the raw record's CC BY 4.0 as covering it.
5. **Class list.** Proposed: coarse 11 classes for the main table, official 15 for comparison with
   the dataset paper.
6. **Sentinel-2 product.** WP9's L1C composite was kept for comparability. L2A, or FLAIR-HUB's own
   time series, is the natural choice for a France-only study.

## What was searched and what was not

- **Searched** (all in `SEARCH_LOG.md`): every dataset named in the brief; TorchGeo's dataset list
  (first part of the page only); Hugging Face, Zenodo and web searches for UAV/aerial orthomosaic
  segmentation datasets with georeferencing; national open orthophoto + vector sources (Switzerland,
  Netherlands; Bavaria and NRW from search snippets only); prior fusion work through 24 web
  searches, 16 arXiv API queries, OpenAlex (citations of the AlphaEarth paper, six topic searches),
  Semantic Scholar (partly blocked by rate limits) and GitHub repository search.
- **Verified against the data itself:** FLAIR-HUB (metadata for all 241,100 patches; every prepared
  patch's CRS, pixel size and origin; label and image grids), the FLAIR-1-2 metadata JSON, the
  DroneDeploy download links, and the Serbia record (zip listing, all label shapefiles, one
  orthomosaic header). Everything else in the dataset table rests on official pages as logged.
- **Not searched or not opened:** Danish and Estonian national orthophotos, OpenEarth-OVS44,
  SemanticSeg4EO, MDAS, DLRSD, andrematte/dam-segmentation, Zenodo 20332029, the Open Cities
  documentation PDF, papers behind publisher log-ins (Taylor & Francis, Nature full text,
  Preprints.org), the second half of the TorchGeo list, and venues OpenAlex does not index.
  Chinese-language literature was not searched.
- The first agent on this package logged five failed web-tool calls (usage limit) before switching
  to direct fetches; those searches were redone by the sub-agents, not skipped.

## Reproduce

```
cd wp/10_public_drone            # interpreter A:\anaconda3\envs\gee\python.exe; data outside the repo (config.yaml)
python -m pubdrone.flair_index --fetch   # metadata by range requests; selection.json, sites.json, flair_hub_domains.csv
python -m pubdrone.flair_tiles           # 214 ROIs -> tiles8/, agg/, chunks8.json (range reads, ~35 min, ~20 GB)
python -m pubdrone.splits                # splits.json, flair_splits.csv, flair_regions.csv
python -m pubdrone.fetch_ee              # flight-year AlphaEarth + Sentinel-2 per chunk
python -m pubdrone.fetch_ee --controls   # AlphaEarth 2017-2025, Sentinel-2 +-1, +-2 years and off-season
python -m pubdrone.align                 # flair_registration.csv
python -m pubdrone.serbia_check --fetch --ortho Zlot   # serbia_labels.csv, serbia_ortho.csv
python -m pubdrone.summary               # flair_prepared.csv, ee_fetch.csv, disk.csv
python -m pubdrone.gpu_estimate          # gpu_estimate.csv
pytest wp/10_public_drone/tests          # synthetic data only
# training (not run here):  python -m pubdrone.train_lc --split official --arm drone_ae --seed 0
```
