# WP10: public aerial and drone datasets for the AlphaEarth fusion test

**Question:** on which public, non-coastal sub-0.3 m segmentation datasets can WP9's test be repeated:
does adding the AlphaEarth annual embedding (and Sentinel-2) to high-resolution imagery improve
land-cover segmentation on held-out sites? This package is a survey, a feasibility check and data
preparation. Nothing was trained and no GPU was used.

Branch `wp/10_public_drone`, work of 2026-12-18. Every number below comes from a script in
`pubdrone/` and a table in `results/` (commands at the end). The search is logged query by query in
`SEARCH_LOG.md`.

## Answer

@@ANSWER@@

## Ranked datasets

Requirements: pixel labels with several classes, georeferencing good enough for a 10 m grid,
capture year in or near 2017-2025, GSD 0.3 m or finer, several separate sites, free download with
a licence that allows research and publication. "V" = verified by this package (file read or
official page opened, see `SEARCH_LOG.md`); everything else comes from the official pages as
logged and was not checked against the data.

| rank | dataset | classes | GSD | sites | years | georeferencing | size | licence | verdict |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **FLAIR-HUB** (IGN), [HF IGNF/FLAIR-HUB](https://huggingface.co/datasets/IGNF/FLAIR-HUB) | 19 COSIA codes, 15 in the official benchmark (V, labels read) | 0.2 m (V) | 74 domains = 70 departements, 4 flown twice; 1,212 ROI names; 241,100 patches (V, metadata) | aerial 2017 (100 patches), 2018-2022 (V, metadata dates) | GeoTIFF, EPSG:2154, every patch checked against the metadata bounds (V) | 726 GB total; RGBI 241 GB; labels 1.8 GB (V) | Licence Ouverte / Etalab 2.0, [text](https://github.com/etalab/licence-ouverte/blob/master/open-licence.md) | **usable, prepared** |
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

@@PREP@@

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

@@EE@@

## Registration

@@REG@@

## GPU estimate for the WP9 arm set

@@GPU@@

## Needs the coordinator's decision

@@DECIDE@@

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
