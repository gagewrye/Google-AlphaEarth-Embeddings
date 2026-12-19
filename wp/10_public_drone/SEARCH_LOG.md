# WP10 search log

Every query and page opened for the dataset survey, in order, with what came back. All entries
are from 2026-12-18 (Pacific time) unless a line says otherwise. "curl" = fetched directly;
"WebSearch" / "WebFetch" = the agent's web tools.

## 09:20-09:25  Web tools unavailable

| # | tool | query or URL | result |
|---|---|---|---|
| 1 | WebSearch | DroneDeploy segmentation dataset orthomosaic GeoTIFF georeferenced license capture locations | **failed**: usage limit, tool unavailable until 10:20 |
| 2 | WebSearch | UAV orthomosaic semantic segmentation dataset land cover georeferenced GeoTIFF multiple sites open access | **failed**: same |
| 3 | WebSearch | AlphaEarth embeddings fusion high-resolution aerial imagery semantic segmentation FLAIR OpenEarthMap | **failed**: same |
| 4 | WebSearch | drone UAV imagery fused with Sentinel-2 or satellite embeddings semantic segmentation held-out site generalization | **failed**: same |
| 5 | WebFetch | https://github.com/dronedeploy/dd-ml-segmentation-benchmark | **failed**: same |

Until the tools came back, pages and public search APIs (arXiv, OpenAlex, Zenodo, GitHub,
Hugging Face) were queried with curl.

## Direct fetches and API queries

| # | tool | query or URL | result |
|---|---|---|---|
| 6 | curl | https://raw.githubusercontent.com/dronedeploy/dd-ml-segmentation-benchmark/master/README.md | opened. 10 cm per pixel, RGB TIFF + elevation TIFF + label PNG per scene, 6 classes + ignore (building, clutter, vegetation, water, ground, car). No statement of location, date or licence. |
| 7 | curl | .../master/libs/datasets.py | opened. Two Dropbox URLs: dataset-sample (0.5 GB), dataset-medium (9.0 GB). |
| 8 | curl | .../master/LICENSE and LICENSE.md | 404, no licence file |
| 9 | curl | https://api.github.com/repos/dronedeploy/dd-ml-segmentation-benchmark | `"license": null`; created 2019-09-19, last push 2022-08-23 |

## 10:20-10:35  Direct fetches by the continuing agent (curl / python requests)

| # | tool | query or URL | result |
|---|---|---|---|
| 10 | curl | https://huggingface.co/api/datasets/IGNF/FLAIR/tree/main?recursive=true | 307 redirect to IGNF/FLAIR-1-2 |
| 11 | curl | https://huggingface.co/api/datasets?search=FLAIR&author=IGNF | IGNF datasets: FLAIR_1_osm_clip, FLAIR-1-2, FLAIR-HUB, TreeSatAI-Time-Series, PureForest, PASTIS-HD, FRACTAL(-IRGB) |
| 12 | curl | https://huggingface.co/api/datasets/IGNF/FLAIR-1-2/tree/main?recursive=true | 72 files, 121.4 GB; one zip per domain (55 domains), 0.6-3.1 GB each |
| 13 | curl | https://huggingface.co/api/datasets/IGNF/FLAIR-HUB/tree/main?recursive=true | 893 files, 726 GB; per domain and modality zips; AERIAL_RGBI 241 GB over 70 departement zips, AERIAL_LABEL-COSIA 1.8 GB, SENTINEL2_TS 38.6 GB, DEM 383 GB |
| 14 | curl | https://huggingface.co/datasets/IGNF/FLAIR-HUB/raw/main/README.md | opened: 74 departements, 241,100 patches, 0.2 m, etalab-2.0, official split, benchmark table (LC-A aerial only 64.1 mIoU, LC-D aerial + S2 64.7, LC-G S2 only 34.2) |
| 15 | curl | https://api.github.com/repos/IGNF/FLAIR-HUB/git/trees/main?recursive=1 ; .../configs/train/config_supervision.yaml ; .../README.md | opened: COSIA class codes 0-18 with names; 15-18 weighted 0 in the benchmark; code Apache 2.0, data Licence Ouverte 2.0 |
| 16 | python (range requests) | data/GLOBAL_ALL_MTD.zip on IGNF/FLAIR-HUB | listing read (21 GeoPackages); four pulled (geometry/ROI, aerial dates, COSIA class counts, splits), 27 MB of the 2.1 GB archive |
| 17 | curl | https://dl.dropboxusercontent.com/s/h8a8kev0rktf4kq/dataset-sample.tar.gz?dl=0 (DroneDeploy sample) | **failed**: HTTP 403 page |
| 18 | curl | https://dl.dropboxusercontent.com/s/r0dj9mhyv4bgbme/dataset-medium.tar.gz?dl=0 (DroneDeploy medium) | **failed**: HTTP 404 |
| 19 | curl | https://www.dropbox.com/s/h8a8kev0rktf4kq/dataset-sample.tar.gz?dl=1 | **failed**: 200 but an HTML page titled "Dropbox - Error" |
| 20 | curl | https://www.dropbox.com/s/r0dj9mhyv4bgbme/dataset-medium.tar.gz?dl=1 | **failed**: redirect to scl/fi/... page titled "Dropbox - File Deleted" |
| 21 | curl | https://huggingface.co/api/datasets?search=dronedeploy / dd-ml-segmentation / drone%20deploy | no results: no Hugging Face mirror of DroneDeploy |
| 22 | curl | https://raw.githubusercontent.com/dronedeploy/dd-ml-segmentation-benchmark/master/libs/datasets.py | opened again for the URLs above |

## 10:25-10:37  Dataset survey (sub-agent, WebSearch / WebFetch), verbatim log

Queries (WebSearch; "extended" = extended mode):

1. "FLAIR-HUB arXiv 2025 large-scale multimodal dataset land cover crop mapping years acquisition": FLAIR-HUB arXiv 2506.07080, HF, ignf.github.io; 74 domains, 2,528 km², 19 LC / 23 crop classes.
2. "OpenEarthMap dataset GeoTIFF georeferenced coordinates tiles CRS issue": nothing OEM-specific.
3. "dronedeploy segmentation dataset "dataset-medium" scenes georeferenced location": arXiv 2012.02024 snippet (55 images, US, 35/8/12), DD blog; nothing on georeferencing.
4. (extended) "DroneDeploy segmentation benchmark dataset GeoTIFF georeferenced scenes "dataset-medium" 55 scenes United States": 55 images 9.1 GB (arXiv snippet); "51 areas of interest all over the US" (Medium snippet); no georeferencing info.
5. "Open Cities AI Challenge dataset Radiant MLHub GSD georeferenced license building segmentation Africa": Source Cooperative, ODbL-1.0, 2-42 cm, 10 cities.
6. "TU Graz Semantic Drone Dataset Institute of Computer Graphics and Vision 20 classes license download": ivc.tugraz.at, application form mention, SkyScapes, MESSI.
7. "WeedMap dataset Sa et al 2018 Remote Sensing orthomosaic GeoTIFF sugar beet Rheinbach Eschikon download": ETH page, 5.36 GB, DOI 10.3929/ethz-c-000788571.
8. "NEON tree crowns dataset Weinstein Zenodo 0.1 m RGB orthophoto sites license": Zenodo 3765872, CC BY, 37 sites.
9. "Cloutier Quebec UAV tree species semantic segmentation dataset Zenodo orthomosaic 2021 license": Zenodo 8148479.
10. "ReforesTree dataset Ecuador drone RGB tree crown annotations GSD license download": arXiv 2201.11192, Zenodo 6813783.
11. "MillionTrees benchmark weecology tree detection segmentation dataset license georeferenced": PyPI, readthedocs.
12. "TreeSatAI benchmark archive aerial 0.2 m Lower Saxony tree species multi-label Zenodo license": Zenodo 6780578.
13. "2018 IEEE GRSS Data Fusion Contest Houston dataset 20 urban land cover classes ground truth 0.5 m RGB 5 cm acquired February 2017": IEEE DataPort; 16 Feb 2017.
14. "Hi-UCD dataset Tallinn 0.1 m semantic change detection 9 classes years download license": arXiv 2011.03247, rsidea page, academic only.
15. "PDOK Luchtfoto Beeldmateriaal 7.5 cm HR orthophoto open data licentie CC BY 4.0 download": data.overheid.nl 2022-2026, GEE catalogue, CC BY 4.0.
16. "SWISSIMAGE 10 cm free open government data swisstopo licence swissTLM3D free download": swisstopo, opendata.swiss.
17. "BGT Basisregistratie Grootschalige Topografie PDOK download licentie CC0 objecttypen": data.overheid.nl (CC-BY) against api.pdok.nl (CC0).
18. (extended) "UAV orthomosaic semantic segmentation dataset georeferenced GeoTIFF multiple sites land cover 2024": Urban Garden (Zenodo 15496503), CRASAR-U-DROIDs.
19. (extended) "aerial land cover dataset 0.2 m georeferenced semantic segmentation open license 2025 arXiv": FLAIR 2310.13336, FLAIR-HUB, OpenEarthMap-SAR, MESSI.
20. "FLAIR IGN dataset patches IMG tif georeferenced EPSG:2154 "flair_aerial_metadata.json" centroid": HF FLAIR files; patch_centroid_x/y, EPSG 2154.
21. "DLR SkyScapes dataset 13 cm Munich classes license georeferenced download": non-commercial, registration, GPS on request.
22. (extended) "drone orthomosaic land cover semantic segmentation benchmark multiple countries georeferenced 2025 dataset paper": Urban Garden, FLAIR, MESSI, CRASAR, OpenEarth-OVS44 (arXiv 2610.29642, not opened).
23. "Hugging Face dataset UAV orthomosaic semantic segmentation GeoTIFF labels land cover classes": andrematte/dam-segmentation (not opened), Serbia UAV, UAVid-2020 mirror.
24. "Zenodo UAV orthomosaic semantic segmentation annotated land cover GeoTIFF multiple sites CC BY": SemanticSeg4EO (Zenodo 18784043), Serbia, maize (Zenodo 20332029), Garrulus Field-D (not opened).
25. ""Comprehensive dataset from high resolution UAV land cover mapping of diverse natural environments in Serbia" data repository": Sci Data 2025, DOI 10.1038/s41597-025-04437-7.
26. "high resolution land cover 6 inch raster open data city 2017 classes NYC land cover 2017 6in": data.gov NYC 2017, Zenodo 14053441 (2021).
27. "Bayern Digitales Orthophoto 20 cm open data kostenlos ATKIS Basis-DLM open data Lizenz CC BY 4.0": DOP20 CC BY 4.0 (snippets).
28. "NRW DOP10 open data 10 cm orthophoto dl-de/zero-2-0 ALKIS Tatsächliche Nutzung download": dl-de/zero-2-0 (snippets).
29. "Open Cities AI Challenge dataset documentation cities Accra Kampala Zanzibar Dar es Salaam GSD cm COG years imagery": README, report; 10 against 12 cities.
30. "swisstopo free geodata terms of use OGD 2021 swissTLM3D free of charge commercial use attribution": OGD since 1 March 2021.

Pages opened (WebFetch), one line each:
github.com/dronedeploy/dd-ml-segmentation-benchmark (10 cm, 7 labels, no licence, no georeferencing mentioned);
huggingface.co/datasets/IGNF/FLAIR-HUB (twice); huggingface.co/datasets/IGNF/FLAIR; github.com/IGNF/FLAIR-1;
arxiv.org/html/2506.07080v2 (EPSG:2154, 102.4 m patches, 19 classes, 74 domains, 2,822 ROIs); arxiv.org/abs/2211.12979;
ignf.github.io/FLAIR/FLAIR-HUB/flairhub; arxiv.org/html/2211.12979v5; open-earth-map.org; zenodo.org/records/7223446 (OEM 9.1 GB,
CC BY 4.0 plus per-source CC BY-NC-SA, xBD excluded, 0.25-0.5 m); arxiv.org/abs/2210.10732; docs.torchgeo.org/en/stable/api/datasets.html
(first part only); landcover.ai.linuxpolska.com (4 classes, 25/50 cm, EPSG:2180, CC BY-NC-SA 4.0); arxiv.org/abs/2005.02264;
isprs.org Potsdam page (5 cm, UTM + TFW, no year); isprs.org Vaihingen page (9 cm, no CRS/year); github.com/Junjue-Wang/LoveDA;
project.inria.fr/aerialimagelabeling; ieee-dataport.org/open-access/geonrw (1 m); DroneDeploy README, tree, libs/datasets.py;
dronedeploy.com/blog/dronedeploy-segmentation-benchmark-challenge (no location, date, licence); arxiv.org/abs/2012.02024;
DroneDeploy issues (0 open, 0 closed, archived 2022-11-09); forge.coreweave.com W&B report on DroneDeploy (no location/licence);
github.com/ArneSchulzTUBS/orthophoto-segmentation-benchmark-toolkit; github.com/BinaLab/FloodNet-Supervised_v1.0;
github.com/BinaLab/RescueNet-...; data.source.coop/open-cities/ai-challenge/README.md; uavid.nl; arxiv.org/html/2305.13608v4 (VDD, UDD);
github.com/MarcWong/UDD; github.com/RussRobin/VDD; agriculture-vision.com (landing, 2021 dataset, 2020 dataset);
projects.asl.ethz.ch weedmap (moved notice, then weedmap-2018 page); ivc.tugraz.at semantic drone dataset; huggingface.co/datasets/restor/tcd
(OAM-TCD: tree/canopy, 10 cm, EPSG:3395, CC BY 4.0); zenodo 3765872, 8148479, 6813783, 6780578, 5706578, 15496503, 14062530, 14053441;
weecology-milliontrees.readthedocs.io datasets page; rsidea.whu.edu.cn/Hi-UCD_dataset.htm; IEEE DataPort DFC2018 page; api.pdok.nl/lv/bgt/ogc/v1
(CC0); swisstopo SWISSIMAGE 10 cm and swissTLM3D pages; GEE catalogue Netherlands_Beeldmateriaal_LUCHTFOTO_RGB; arxiv.org/html/2310.13336v1;
HF FLAIR-HUB tree and data listing; HF FLAIR tree; open-earth-map.org/overview_oem.html; github.com/bao18/open_earth_map;
pmc.ncbi.nlm.nih.gov search and PMC11733027 (Serbia UAV: 27 sites, 2017-2018, 3-4 cm, 9 classes); catalog.data.gov NYC 2017 6 in;
arxiv.org/abs/2407.17673 (CRASAR-U-DROIDs); arxiv.org/html/2505.08589v1 (MESSI); ar5iv.labs.arxiv.org/html/2005.02264 (LandCover.ai 2015-2018).

URLs that did not open:
- https://torchgeo.readthedocs.io/en/stable/api/datasets.html: 302 to docs.torchgeo.org (opened there)
- https://hyperspectral.ee.uh.edu/?page_id=1075: getaddrinfo ENOTFOUND
- https://github.com/dronedeploy/dd-ml-segmentation-benchmark/blob/master/scripts/dataset.py: 404
- https://arxiv.org/pdf/2012.02024: response over the 10 MB limit
- https://wandb.ai/wandb_fc/articles/reports/Harness-the-Sky-...: 301 to forge.coreweave.com (opened there)
- https://astro.paperswithcode.com/dataset/dronedeploy: 301 to huggingface.co (Papers with Code gone)
- https://chrieke.medium.com/tutorial-uav-land-cover-classification-with-fastai-ac0b0f744e71: 403
- https://www.tugraz.at/index.php?id=22387: 404
- https://github.com/inkyusa/weedmap: 404
- https://arxiv.org/pdf/2210.10732: response over the size limit
- https://data.overheid.nl/en/dataset/47935-luchtfoto-beeldmateriaal-2022-7-5cm-rgb-open-data: 404
- https://data.overheid.nl/en/dataset/56588-luchtfoto-beeldmateriaal-2024-7-5cm-rgb-open-data: 404
- https://www.nature.com/articles/s41597-026-07152-z: 303 to a login page (not followed)
- https://www.ncbi.nlm.nih.gov/pmc/?term=10.1038%2Fs41597-025-04437-7: 301 to pmc.ncbi.nlm.nih.gov (opened there)
- https://library.kab.ac.ug/Record/doaj-art-945a7a652d154b0cb3de7c5714105f44/Description: 404
- https://doi.org/10.1038/s41597-025-04437-7: 302 to nature.com (not followed; PMC copy used)
- https://ckan.open.nrw.de/dataset/56fb584b-10cf-4009-a405-0bef06bb3e00: ECONNREFUSED

Not covered by the survey: Danish and Estonian national orthophotos, andrematte/dam-segmentation, OpenEarth-OVS44,
maize Zenodo 20332029, SemanticSeg4EO, MDAS and DLRSD details, the Open Cities documentation PDF.

## 10:25-10:39  Prior-work search (sub-agent), verbatim queries and URLs

Recorded deviations: two queries contained paper-author surnames ("Robinson" in WebSearch 11,
"Ahlswede" in 12; authors of public papers, not project people). Two PDFs went briefly to the session
scratchpad for pdftotext and were deleted; WebFetch auto-saved two PDFs in the session's tool-results folder.

WebSearch:
1. (extended) "AlphaEarth embeddings fused with drone imagery segmentation": SAGE-Net (MDPI rs18-3540), PinMix 2612.13028, 2606.29134, Biomazon 2606.05368, wetland preprint, IEEE water paper; no drone paper.
2. "FLAIR #2 challenge aerial Sentinel-2 U-T&T baseline results winners mIoU": IGNF/FLAIR-2 repo, Straka WACVW 2024, 2305.14467, leaderboard snippet, 2410.00469.
3. "satellite embeddings Google AlphaEarth "high-resolution" aerial imagery fusion U-Net 2025": 2602.17250, 2509.07852, AlphaEarth paper; no aerial fusion.
4. "OmniSat self-supervised multimodal aerial Sentinel-2 TreeSatAI-TS PASTIS-HD FLAIR results aerial only vs multimodal": OmniSat pages.
5. (extended) "UAV drone imagery Sentinel-2 fusion deep learning semantic segmentation multi-resolution": LF-DLM, crop super-resolution; no UAV+S2 segmentation.
6. (extended) "SatCLIP OR GeoCLIP location embeddings combined with aerial image segmentation prior": Pan-Arctic 2506.02868, SatCLIP.
7. "FLAIR-HUB multimodal dataset aerial Sentinel-2 land cover arXiv 2025 results modality combinations": 2506.07080, MAESTRO 2508.10894.
8. ""Modernized Training of U-Net for Aerial Semantic Segmentation" Sentinel-2": CVF PDF/HTML, ZCU dspace.
9. ""drone" OR "UAV" "AlphaEarth" embeddings segmentation": nothing fused.
10. "AnySat any resolution any scale Earth observation model aerial Sentinel-2 TreeSatAI FLAIR PASTIS-HD results": AnySat 2412.14123.
11. "Robinson "Large Scale High-Resolution Land Cover Mapping with Multi-Resolution Data" NAIP Landsat U-Net generalization states": MSR, Stony Brook PDF, CVF.
12. "TreeSatAI benchmark archive Ahlswede aerial Sentinel-2 multi-sensor fusion results aerial only vs combined": ESSD 15:681.
13. "mangrove drone UAV Sentinel-2 fusion deep learning segmentation": UrmsNet, MangroveNet, MANGO 2601.17039; none fuse.
14. (extended) "aerial image semantic segmentation Sentinel-2 auxiliary input domain generalization unseen regions": FLAIR, CrossEarth 2410.22629.
15. "TESSERA embeddings fused with very high resolution aerial imagery segmentation": TESSERA 2506.20380; nothing fused.
16. (extended) ""satellite embeddings" "drone" OR "UAV" fusion classification 2026 arXiv": irrelevant.
17. "location encoder geographic prior aerial image semantic segmentation fusion bottleneck held-out region": 2507.13385, 1808.07675, 2503.08290, RS 13:2723.
18. "EnviroAtlas NAIP segmentation auxiliary inputs Landsat DEM out-of-distribution cities fusion": 2507.13385, ML4RS paper.
19. (extended) "UAV orthomosaic and Sentinel-2 combined input CNN classification improvement "Sentinel-2" "UAV" fusion U-Net wetland OR forest OR crop": GG-PMSFNet (Appl. Sci. 16:12018), IJIDF 2026, Drones 10:852.
20. "OpenEarthMap OR LoveDA OR "LandCover.ai" Sentinel-2 fusion very high resolution segmentation improvement": 2503.22909.
21. "geospatial foundation model embeddings as auxiliary input to high-resolution segmentation network Galileo OR Prithvi OR Clay OR Presto aerial imagery fusion": SSDM 2604.19591, 2602.18765.
22. (extended) "AlphaEarth embeddings NAIP OR orthophoto OR "aerial imagery" deep learning fusion segmentation 2026": nothing with aerial imagery.
23. (extended) ""Earth embeddings" OR "geospatial embeddings" "very high resolution" imagery fusion segmentation arXiv 2026": 2611.13612, 2608.03410, PinMix, SSDM, SAGE-Net.
24. "OAM-TCD OR DroneDeploy OR GeoNRW OR MiniFrance dataset Sentinel-2 co-registered auxiliary satellite input segmentation": none.

Opened (WebFetch): arxiv.org/abs/2612.13028; arxiv.org/html/2612.13028 (both halves); mdpi.com/2072-4292/18/20/3540; arxiv.org/abs/2606.05368;
arxiv.org/abs/2507.22291; arxiv.org/html/2507.22291v2; github.com/IGNF/FLAIR-2; arxiv.org/abs/2305.14467; arxiv.org/pdf/2305.14467 (binary, unread);
ar5iv.labs.arxiv.org/html/2305.14467; arxiv.org/html/2506.07080v2; arxiv.org/abs/2310.13336; arxiv.org/html/2310.13336; arxiv.org/abs/2410.00469;
arxiv.org/html/2410.00469; github.com/strakaj/U-Net-for-remote-sensing; arxiv.org/abs/2506.02868; arxiv.org/html/2404.08351v3; arxiv.org/html/2611.08095;
arxiv.org/abs/2607.08945; arxiv.org/html/2412.14123; mdpi.com/2072-4292/13/14/2723; arxiv.org/abs/2507.13385; arxiv.org/html/2604.19591;
arxiv.org/abs/2602.18765; arxiv.org/html/2503.22909v1; arxiv.org/abs/2611.13612; arxiv.org/pdf/2611.13612 (pdftotext); arxiv.org/abs/2608.03410;
arxiv.org/html/2608.03410v1; arxiv.org/abs/2612.12318; arxiv.org/abs/2609.03480; mdpi.com/2076-3417/16/23/12018; ignf.github.io/FLAIR/FLAIR2/flair_2.html.
curl + pdftotext: openaccess.thecvf.com Straka WACVW 2024 PDF; www3.cs.stonybrook.edu Robinson_CVPR19.pdf.

Did not open: openaccess.thecvf.com Straka PDF via WebFetch (403; curl worked); science.ecosyste.ms/projects/22540 (403);
CVF Straka HTML (403); dspace.zcu.cz/items/41600a22-... (503); CVF Robinson 2019 HTML (403); arxiv.org/html/2507.13385 (404);
arxiv.org/html/2611.13612 (404); tandfonline.com/doi/full/10.1080/19479832.2026.2701715 (403); preprints.org/manuscript/202610.0964 (bot wall).

Semantic Scholar API: paper/arXiv:2507.22291 (429); .../citations limit=1000 (391 citing papers, print crashed on Unicode
after ~12 titles, twice); third call 429.
OpenAlex API: works?search=AlphaEarth Foundations embedding field model; works?filter=title.search:AlphaEarth (191);
works/doi:10.48550/arxiv.2507.22291 (W6948349386, 721 citations); works?filter=cites:W6948349386 pages 1-4 (711, keyword-filtered);
abstract lookups for 30 DOIs (listed in the sub-agent report kept in the README's prior-work section); free-text searches
"UAV Sentinel-2 fusion semantic segmentation deep learning", "drone imagery satellite embeddings fusion", "UAV AlphaEarth",
"drone AlphaEarth", "aerial imagery Sentinel-2 time series fusion land cover segmentation",
"multi-resolution fusion very high resolution Sentinel-2 U-Net geographic generalization".
arXiv API (export.arxiv.org, by submission date): AlphaEarth AND UAV (0); AlphaEarth AND drone (0); AlphaEarth AND aerial (1: 2611.08095);
AlphaEarth AND fusion (7); "satellite embedding" AND aerial (1); TESSERA AND drone (0); "Earth embeddings" AND UAV (0);
Sentinel-2 AND UAV AND segmentation AND fusion (1, irrelevant); "satellite embeddings" AND "high-resolution" AND segmentation (0);
"Google Satellite Embedding" (1); AlphaEarth AND "high-resolution" (7); AlphaEarth AND segmentation (8); AlphaEarth AND VHR (1);
"Earth embeddings" AND aerial (1: 2612.28734); SatCLIP AND segmentation (0); "Sentinel-2" AND aerial AND fusion AND segmentation (3).
GitHub (gh search repos): "alphaearth drone", "alphaearth uav", "alphaearth segmentation", "satellite embedding drone",
"alphaearth aerial", "alphaearth unet", "sentinel-2 drone fusion segmentation": 0 each; "alphaearth": 50 repos, none fuse with aerial/drone.

## 10:38  Serbia UAV land-cover dataset (continuing agent)

| # | tool | query or URL | result |
|---|---|---|---|
| 23 | curl | https://zenodo.org/api/records/14062530 | processed data (orthomosaics + labels), 9.2 GB zip, access open, **licence field empty** |
| 24 | curl | https://zenodo.org/api/records/14169485 | raw images only, 22.8 GB, CC BY 4.0 |
| 25 | python (range requests) | https://zenodo.org/api/records/14062530/files/Data%20all%20study%20sites.zip/content | zip listing: 27 site folders, one 5-band multiband GeoTIFF (RGB, DSM, NDVI rescaled 0-255) per site, 194-333 MB; labels are train/validation polygon shapefiles plus classifier outputs; CRS WGS 84 / UTM 34N (.prj) |

## 2026-12-18, addendum: prior-work numbers re-read by the coordinating agent itself

| # | tool | URL | result |
|---|---|---|---|
| 26 | WebFetch | https://arxiv.org/abs/2612.13028 | PinMix, Jia, Marsocci, Vergauwen, Nascetti, v1 8 Dec 2026 |
| 27 | WebFetch | https://arxiv.org/html/2612.13028v1 (chars 0-100k and 100k-138k) | Table 1, m-FLAIR-2 mIoU (mean ± sd, 3 seeds): AlphaEarth only 32.71, DINOv3 only 53.38, Concat 53.44, Late fusion 53.98, Gated 54.25, GeminiFusion 53.51, CMX 54.92, **PinMix 55.22**. m-FLAIR-2 = the FLAIR-2 subset of GEO-Bench-2, "official domain-based splits", 4,049 / 1,022 / 3,022 tiles, 13 classes; AlphaEarth year for it not stated. **Corrects the survey: there is a PinMix number on m-FLAIR-2 (+1.8 over DINOv3 alone).** |
| 28 | WebFetch | https://arxiv.org/abs/2506.07080 and https://arxiv.org/html/2506.07080v2 (chars 0-100k) | FLAIR-HUB, Garioud et al.; Table X (UPerFuse, Swin-B + UPerNet): aerial only 64.1, + S2 64.7, + S1 + S2 64.9, S2 alone 34.2, best 65.8; test split domain-wise (one landscape cluster held out). Confirms the survey. |
| 29 | WebFetch | https://arxiv.org/abs/2310.13336 and https://arxiv.org/html/2310.13336v1 | FLAIR #2 (NeurIPS 2023 D&B). Table 3, 10 held-out departements, 5 runs: U-Net aerial 54.7, U-T&T 54.9 (+0.2); with augmentation etc. U-Net 55.2, U-T&T 56.9 (+1.7). Table 4 best runs 54.7 vs 58.6: largest class gains bare soil +12.9, coniferous +6.6, pervious +4.7, vineyard +4.5; herbaceous and agricultural +0.7. **Corrects the survey's "+0.2 to +2.9" and class list.** |
| 30 | WebFetch | https://arxiv.org/html/2611.08095v1 (chars 0-100k) | Zhou et al., tree-species shares at 30 m from 0.1 m Swiss aerial, RGB-anchored **gated** fusion (survey said "late"); Table 4: with AlphaEarth R2 0.485 ± 0.038, without 0.464 ± 0.070; authors: smaller than fold-to-fold sd; 10 km spatial blocks, 5 folds. |
| 31 | WebFetch | https://arxiv.org/html/2611.13612v1 | **HTTP 404** (no HTML version) |
| 32 | WebFetch + pdftotext | https://arxiv.org/abs/2611.13612, https://arxiv.org/pdf/2611.13612 | Ma et al., section 4.2: 0.6 m NAIP RGBN, 103 patches of 256 px, U-Net, AlphaEarth resampled to the NAIP grid and concatenated to the input bands; F1 NAIP 0.74 vs NAIP + AEF 0.72; train/test split by crown sets "with similar distributions", not geographic. Confirms the survey. |
