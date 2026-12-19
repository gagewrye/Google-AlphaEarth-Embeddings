# Mapping and forecasting mangroves from AlphaEarth embeddings

## Abstract
We ask what model is needed to map mangroves from Google's AlphaEarth annual embeddings
(`GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL`, 64 bands, 10 m), whether it holds up in regions it was
not trained on, and whether the embeddings can forecast next year's land cover. Across 11 coastal
regions:

- **A per-pixel model is enough.** With one region held out, logistic regression (715 parameters),
  a pixel MLP, a dilated FCN and SegFormer-B0 all score 0.82-0.84 mangrove IoU. That gap is
  smaller than the seed-to-seed spread. kNN, the earlier baseline, scores 0.76.
- **Spatial context adds nothing, since the embeddings already account for it.** Receptive fields
  from 10 m to 1.27 km score the same within noise.
- **Embeddings forecast where change happens, modestly.** From the two prior years, a per-pixel
  MLP ranks next year's class changes at AP 0.46-0.50, against 0.41-0.43 for persistence and 0.05
  for random. For mangrove loss it is no better than today's map, and regional hectare totals are
  off by up to 3×.
- **But much of the change is not land cover.** A fifth of detected change is tidal flat to water,
  caused by tide stage. Global Mangrove Watch's own year-to-year changes are barely visible in the
  embeddings (AP ≤ 0.05).
- **The maps see loss, not damage.** Checked against Sentinel-2, Hurricane Melissa damaged the
  canopy of 91% of southwest Jamaica's mangrove; the annual map flags 12% as lost. Classifier
  confidence does not track damage either.

The classifier and forecaster ship as one model file that maps, forecasts and detects change from
exported GeoTIFFs ([§6](#6-use-the-change-models)). Full results: [`results/README.md`](results/README.md).

![Model comparison, leave-one-region-out](results/model_comparison/model_comparison.png)
*Figure 1. Mangrove IoU on the held-out region (bar = mean, dot = one seed). Jamaica is the
hardest region and the one where logistic regression falls behind.*

## 1. Data and methods
- **Inputs:** AlphaEarth annual embeddings on each region's native UTM 10 m grid.
- **Labels:** 11 exclusive classes, a Python port of the v3 Code Editor script
  (`legacy/mangrove_training_knn.js`), built from existing global products:

  | class | source |
  |---|---|
  | 1 mangrove | Global Mangrove Watch (GMW) v3 extent |
  | 2 salt marsh | GWL_FCS30 wetland map (186) and ESA WorldCover (90) |
  | 3 tidal flat | GWL_FCS30 (187) and WorldCover (60 / 80 / 90) |
  | 4 water, 5 seasonal water | JRC Global Surface Water: ≥ 10 / 1-9 months a year |
  | 6 built-up | WorldCover (50) or GHSL built-up ≥ 50% |
  | 7 barren, 8 coastal forest, 9 cropland | WorldCover (60, 10, 40) |
  | 10 herbaceous wetland, 11 other land | WorldCover (90; 20 / 30 / 70 / 100) |

  Pixels that WorldCover or GWL_FCS30 call mangrove but the label does not are masked as ambiguous. Non-mangrove
  classes are only sampled within 5 km of mangrove.
- **Training labels:** mapping (2.1-2.3) uses these labels for **2020**, the last GMW v3 year.
  Change (2.4-2.5) uses a classifier's maps for 2017-2025 as targets, fit on these labels for
  2017-2020; the shipped model uses logistic regression.
- **Regions:** Sundarbans, Mekong, Mahakam, Matang, Niger Delta, Pará, Papua, Everglades, Rufiji,
  Jamaica, Mexico Pacific (`configs/default.yaml`), plus Baja California north as an unseen test region.
- **Samples:** 128 × 128 px chips (1.28 km), 300 per region, half centred on mangrove.
- **Protocols:**
  - Leave one region out (LORO): Everglades, Jamaica, Mekong or Sundarbans held out.
  - Pooled: all regions, tested on held-out ~5 km blocks.
  - Unseen region: pooled training without Mexico Pacific, tested on Baja north.
- **Metric:** mangrove IoU; average precision (AP) when ranking. Seeds 0-2 unless noted.
- **Change:** matched pixels for 2017-2025 (400 chips per region, 100 centred on GMW change).
  Forecasters see the embeddings of the k prior years and are tested on held-out blocks.

## 2. Results
### 2.1 Model choice
| model | params | LORO IoU | pooled IoU |
|---|---|---|---|
| dilated FCN, 630 m context | 190k | 0.84 | — |
| per-pixel FCN | 185k | 0.83 | 0.91 |
| SegFormer-B0 | — | 0.83 | — |
| logistic regression | 715 | 0.83 | 0.90 |
| pixel MLP 128-64 | 17.5k | 0.82 | 0.90 (with BN + dropout) |
| kNN (k = 5) | — | 0.76 | — |

When a region is in training, logistic regression and the regularized MLP tie in every region
(within 0.02). Logistic regression's weakness in Jamaica (0.58) appears only when Jamaica is unseen.

### 2.2 Spatial context
![Receptive field](results/receptive_field/receptive_field.png)
*Figure 2. Left: Mekong IoU vs FCN receptive field; the curve is flat within one configuration's
seed range (0.73-0.82). Right: 10 m vs 630 m on matched splits, mean difference ≈ 0.*

### 2.3 Unseen region (Baja California north)
| model | IoU | AP |
|---|---|---|
| per-pixel FCN | 0.850 | 0.968 |
| **MLP 128-64 + BatchNorm + dropout 0.1** | **0.849** | 0.969 |
| logistic regression | 0.846 | 0.966 |
| MLP 128-64, no regularization | 0.64-0.75 | 0.946 |

### 2.4 Forecasting change
![Robustness](results/change/robustness_logreg.png)
*Figure 3. Forecasting next year from the two prior years, with logistic-regression maps as targets
(water and tidal flat merged), three seeds × three forecast years. The forecaster (blue) beats
persistence (grey) every year, by more on durable change. The mangrove-specific margins are within
seed spread in some years.*

- **The labels themselves cannot be forecast.** Trained directly on the yearly labels
  (forecasting 2020), every method ranks mangrove change near random (AP ≤ 0.05). About 70% of
  that label change is tidal flat ↔ water flicker in GWL_FCS30, and GMW's yearly mangrove
  changes are barely visible in the embeddings. Hence the classifier maps as targets.
- **Cleaner targets and change-focused losses don't help.** Dropping uncertain or reverting
  training pixels, upweighting change, a Jaccard loss and a separate change head all match or trail
  plain cross-entropy (details in [`results/README.md`](results/README.md)).

![Class transitions](results/change/change_model_k2_s0/transitions.png)
*Figure 4. Regularized-MLP maps as targets. Left: what changing pixels become. Tidal flat → water
alone is 21% of change. Right: forecasting helps most for barren, other land, tidal flat and
mangrove, and not at all for water, salt marsh or cropland.*

### 2.5 Observed change, forecast use, and damage vs loss
These results come from the partner report (`mangrove change-report`, [`results/change_report/`](results/change_report/README.md)),
which runs the shipped model over all 400 temporal chips per region. "Confirmed" loss means a
patch of ≥ 0.5 ha that was mangrove in both 2017 and 2018 and not mangrove in both 2024 and 2025.

![Regions compared](results/change_report/regions_compared.png)
*Figure 5. Confirmed and edge change per region. Rates use the 300 area-representative chips
per region. Baja California Sur (0.1% confirmed loss) is among the most stable regions; Rufiji, Mahakam and
Mekong lose 4-5%.*

![Forecast skill](results/change_report/forecast_skill.png)
*Figure 6. The 2025 forecast on held-out blocks. Left and middle: share of 2025 change caught when
flagging the highest-risk area first, against ranking by today's map's uncertainty. Right:
forecast vs observed hectares per region.*

- **Ranking where change will happen works, a little.** At 10% of area flagged, the forecaster
  catches 75% of change against 71% for today's map, consistent with the AP gain in 2.4.
- **It does not anticipate mangrove loss.** Loss concentrates on pixels the classifier is already
  unsure of (patch edges), and the forecast adds nothing beyond that (85% vs 86%).
- **Hectare totals are a prototype.** Summing probabilities gives 1,720 ha of forecast loss against
  2,111 ha observed across regions, but individual regions are off by 0.2-3.1×.

![Damage vs loss](results/change_report/damage_vs_loss.png)
*Figure 7. An independent check with Sentinel-2 (`scripts/storm_check.py`): 1,500 pixels per
storm that were mapped mangrove beforehand. Damage is NDVI change in cloud-masked
composites (0-4 months and ~1 year after landfall), relative to the same windows one year earlier.
Sundarbans cyclones (Amphan, Remal) are omitted: repeated cyclones and few clear looks make their
baselines unreliable.*

- **Storms damage far more than they remove, and most canopy recovers.** Melissa: 91% damaged,
  32% still damaged after ~1 year. Irma: 59% → 17%. Beryl: 27% → 5%. Controls stay at 1-6%.
- **The annual map captures the lasting part.** It flags 12%, 1% and 3% as lost, below the
  share still damaged a year on. It detects mangrove that is gone or no longer looks like mangrove,
  not damaged standing forest.
- **Classifier confidence is not a health signal.** Among Melissa pixels sampled by pre-storm
  P(mangrove) (`scripts/storm_damage_by_confidence.py`), canopy damage *rose* with confidence
  (median NDVI change −0.18 below 0.80, −0.49 above 0.999), while flips to non-mangrove fell (48% → 0%). Confidence
  measures how separable a pixel is from neighbouring cover, not its condition.
- **So use the two together.** The embedding map identifies *what* is mangrove and *where* it was
  lost or converted, consistently and through clouds. Sentinel-2 indices measure condition and
  timing (every ~5 days) after an event.

## 3. Limitations
- LORO covers 4 regions; SegFormer, logistic regression and kNN in Table 2.1 are single runs.
- Change targets are classifier maps, so some "change" is flicker on borderline pixels.
  Merging water with tidal flat and scoring durable change reduce this but do not remove it;
  dropping uncertain or reverting pixels from training does not improve the forecaster.
- Mangrove thresholds tuned on training regions do not transfer, so we report argmax.
- Annual maps miss sub-annual damage and recovery (2.5), and the 2025 map holds only ~2 months
  after Melissa. Loss and damage are checked against Sentinel-2, not field data.

## 4. Conclusion
Use a regularized per-pixel MLP (or logistic regression) on the raw embeddings. It matches
segmentation models, deploys as a per-pixel operation in Earth Engine, and is the safest choice on
a new coast. The same embeddings carry a usable, though tide-contaminated, signal of next year's
change, but not of mangrove loss specifically. The annual maps are best used to track extent and
find lost or converted mangrove; canopy damage needs sub-annual optical data such as Sentinel-2.

## 5. Reproduce
```bash
pip install -e ".[dev]"            # extras: seg (torch, transformers<5), deploy, track (wandb)
mangrove auth                      # one-time Earth Engine login
mangrove demo                      # check the install on synthetic data, no Earth Engine
```
The Earth Engine project defaults to `intricate-web-334523` (`configs/default.yaml`; override
with `EE_PROJECT`).

| result | commands |
|---|---|
| point diagnostics (`results/point_diagnostics/`) | `mangrove extract`, `mangrove diagnose` |
| 2.1 model comparison | `mangrove chips`, `mangrove train-seg --protocol loro\|pooled [--model fcn\|mlp]`, `mangrove compare-pixel`, `mangrove bench`, `mangrove compare-seg` |
| 2.2 spatial context | `mangrove train-seg --model fcn --fcn-dilations ...`, `python scripts/context_sweep.py` |
| 2.3 unseen region | `mangrove --config configs/baja_test.yaml chips`, `mangrove eval-seg --chips data/test/chips` |
| 2.4 change | `mangrove temporal-chips`, `mangrove change --labels logreg --history 2` |
| 2.4 training variants | `python scripts/change_sweep.py` |
| 2.5 change report for partners (`results/change_report/`) | `mangrove change-report` |
| 2.5 storm damage vs loss (Sentinel-2) | `python scripts/storm_check.py`, `python scripts/storm_damage_by_confidence.py` |
| figures | `mangrove plots` |

Every command has `--help`. Runs resume, and each variant writes its own results folder.
- **Hardware:** CUDA, Apple MPS and CPU are picked automatically (`--device` to force).
- **Tracking:** `--wandb` logs to Weights & Biases (`pip install -e ".[track]"`).

## 6. Use the change models
`models/change_logreg_k2.pt` holds the logistic-regression classifier and the 2-year forecaster
(2025 holdout: change AP 0.49, mangrove IoU 0.95). It refuses to load if the model code no longer
reproduces its stored reference outputs. Install with `pip install -e ".[deploy]"`.

**Inputs:** one 64-band AlphaEarth GeoTIFF per year, all on one grid. Export them from Earth
Engine:
```python
import ee; ee.Initialize(project="<your-project>")
BANDS = [f"A{i:02d}" for i in range(64)]
region = ee.Geometry.Rectangle([lon_min, lat_min, lon_max, lat_max])
col = ee.ImageCollection("GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL").filterBounds(region)
p = col.first().select(0).projection().getInfo()          # native UTM 10 m grid, shared by all years
for y in (2023, 2024, 2025):
    img = col.filterDate(f"{y}-01-01", f"{y + 1}-01-01").mosaic().select(BANDS).toFloat()
    ee.batch.Export.image.toDrive(img, description=f"emb_{y}", region=region, crs=p["crs"],
                                  crsTransform=p["transform"], maxPixels=1e10).start()
```
If the export is split into several files, merge them with `gdalbuildvrt` and pass the VRT.

```bash
# forecast 2026 from 2024-2025
mangrove change-predict --bundle models/change_logreg_k2.pt --inputs emb_2024.tif emb_2025.tif --out out/f2026
# what changed between 2023 and 2025
mangrove change-detect --bundle models/change_logreg_k2.pt --before emb_2023.tif --after emb_2025.tif --out out/d23_25
```
| output | contents |
|---|---|
| `f2026_classes.tif` | current class, forecast class (codes 1-11; 3 = tidal flat + water; 255 = no data) |
| `f2026_probs.tif` | `p_change`, `p_mangrove` next year; `--probs` adds every class |
| `d23_25_classes.tif` | class before, class after |
| `d23_25_probs.tif` | `p_change`, `p_mangrove_gain`, `p_mangrove_loss`, `cosine` (embedding similarity) |
| `d23_25_transitions.csv`, `d23_25_classes.csv` | area (ha) per from → to pair and per class; pixels with `p_change ≥ --min-p` (0.5) |

To rebuild the bundle, run `mangrove change --labels logreg --history 2 --save-bundle
models/change_logreg_k2.pt`. Keep the default `--methods`: this run writes to the benchmark's
results folder.

## Repository
```
configs/          regions, sampling, tiling
src/mangrove_embed/
  extract.py      Earth Engine -> labeled points (parquet)
  chips.py        Earth Engine -> dense chips;  temporal.py: multi-year chips
  diagnostics.py  point diagnostics
  seg/            SegFormer (64-band stem), FCN, MLP; multi-region training
  change.py       change forecasting;  deploy.py: model file, change-predict / change-detect
  plots.py        figures;  cli.py: `mangrove` command
scripts/          sweeps and W&B exports
results/          numbers and figures (index: results/README.md)
models/           shipped change model
legacy/           v3 Code Editor kNN + change baseline (reference)
```

## Changelog

Work merged after the outline above was written. The abstract and sections 1 to 6 have not been
revised to reflect it; each entry says where the work lives and what it found. Unless an entry
says otherwise, models were trained and scored on labels built from Global Mangrove Watch v3.0.

### 2026-12-19: baselines matched to Google's protocol (`wp/1_baselines`, PRs #16 and #18)

AlphaEarth against Sentinel-2 and Sentinel-1 composites, CCDC, MOSAIKS, Clay and Prithvi features
on the 11-region mangrove benchmark, region held out, seeds 0 to 2. With all labels, logistic
regression scores 0.850 mangrove IoU on AlphaEarth and 0.825 on the 14-band composite. With 10
labels per class a regularised linear probe on AlphaEarth leads the best alternative by 0.09. A
dilated FCN reading the raw composite is level with one reading AlphaEarth. PR #18 extends the FCN
comparison to all 11 held-out regions (`leads/`).

### 2026-12-19: leave-one-region-out over all 11 regions, with seeds (`wp/4_loro`, PRs #17 and #20)

Every model family in the repository (kNN, logistic regression, MLPs, FCNs, SegFormer-B0) with each
of the 11 regions held out in turn, seeds 0 to 2, plus the original 4-region protocol as a control.
PR #20 shows that a few local labels repair the Papua fold for logistic regression (`leads/`,
`papua_labels.py`).

### 2026-12-19: tuned linear probe on Google's AlphaEarth evaluation datasets (`wp/2_google_logreg`, PRs #11 and #15)

Google's kNN and least-squares probes rerun on the released annual embeddings for the 15
evaluations of the AlphaEarth Foundations paper, beside a logistic regression tuned inside the
training labels. Six evaluations reproduce the reported numbers within 2 points. The tuned probe
is ahead on 6 of 13 classification evaluations at the largest label count and on 10 of 13 at 10
labels per class. PR #15 follows up the nine evaluations that do not reproduce: three are
explained by a test, five fit documented differences the release cannot test, one is unexplained.

### 2026-12-19: more unseen regions (`wp/5_unseen`, PRs #12 and #14)

Models trained on all 11 regions and scored on three coasts far from training, beside Baja north:
Saloum (Senegal) holds at 0.90 to 0.96 mangrove IoU, Qeshm (Persian Gulf) loses recall (0.72 to
0.81 for the stable models), and temperate mangrove in Northland, New Zealand fails for every
model (0.33 to 0.60). PR #14 adds the learning curve for local labels on the unseen regions
(`fewshot.py`, `leads/`).

### 2026-12-19: spatial leakage check (`wp/7_leakage`, PR #13)

Removing every training chip within 5 km of a test chip lowers pooled mangrove IoU by 0.004 to
0.007 against a control that drops the same number of chips at random, so block size inflates the
pooled scores by less than 0.01. The package also records that the pooled runs used 0.1 degree
blocks, not the 5 km stated in the outline above.

### 2026-12-19: validation against drone labels, and the label product (`wp/3_drone`, PRs #5 and #6)

Maps scored against hand-labelled 0.1 m drone canopy at three sites (Jamaica, La Paz, Puerto San
Carlos), as site-level aggregates only. The maps find almost all labelled canopy but also mark mud,
water and gaps. PR #6 traces most of that gap to the training labels: Global Mangrove Watch v4.0
scores 0.70 to 0.81 IoU against drone canopy where v3.0 scores 0.33 to 0.61, and the same
classifier retrained on labels rebuilt from v4.0 reaches 0.70 to 0.82. On the 11-region benchmark
the lead of AlphaEarth over the Sentinel composite is 0.025 under v3.0 labels and 0.016 under v4.0
(`leads/label_product/`). The v4.0 labels are an approximation in which only the mangrove class
was replaced.

### 2026-12-19: satellite inputs for drone segmentation (`wp/9_drone_fusion`, PR #21)

A ResNet18 U-Net on 0.1 m drone imagery with the 10 m AlphaEarth embedding or a Sentinel-2
composite added as a second input. With a site held out, injecting the embedding at the U-Net
bottleneck raises mangrove IoU from 0.735 / 0.764 / 0.670 to 0.795 / 0.839 / 0.866 (Jamaica / La
Paz / Puerto San Carlos) for 3.5% more multiply-adds; a model trained on shuffled embeddings gains
nothing, and gains within a site are small. The package compares four fusion points, an
implementation of the hybrid design of Hicks et al. (2020), input dropout for when the embedding
is missing, sensitivity to misregistration, season and year (2017 to 2025), and 8-class runs.
SegFormer did not use the embedding in three designs. Drone imagery and labels are not in the
repository.

### 2026-12-19: the same fusion on public aerial imagery (`wp/10_public_drone`, PR #22)

A survey of public drone and aerial segmentation datasets found none at 0.1 m that is
georeferenced, multi-class, multi-site and licensed for this use, so the fusion design was tested
on FLAIR-HUB (IGN France, 0.2 m aerial, 11 coarse land-cover classes) with FLAIR's 16 test
departements held out. Adding the AlphaEarth embedding to an RGB ResNet18 U-Net raises mIoU from
0.542 to 0.587; Sentinel-2 raises it to 0.561; a model trained on shuffled embeddings gains
nothing. With near-infrared in the image the AlphaEarth gain is unchanged overall (+0.043) and
smaller on the forest classes. The gain does not depend on how many training domains are used at
fixed data volume, and the embedding year (2017 to 2025) changes mIoU by at most 0.006, while an
off-season Sentinel-2 composite costs 0.066. The baseline here is weaker than published FLAIR
models, which is the likely reason these gains are larger than published ones.

### 2026-12-19: fusion point on the 8 classes and the deliverable candidate (`wp/9_drone_fusion`, PR #24)

Early, bottleneck, FiLM and late fusion of the AlphaEarth embedding were compared on the 8-class
labels (three splits, five site rows, no input dropout). Mean mIoU gain over drone only: late
+0.054 and FiLM +0.036 (both clear in 5 of 5 rows), bottleneck +0.050 and early +0.035 (3 of 5).
The ordering differs from the binary mangrove task, where late fusion gains least. With the
embedding missing every design loses mIoU (late -0.041, bottleneck -0.087). The candidate for
field use, FiLM with 30% input dropout on one embedding year, was tested on the binary task with
each site held out: it gains +0.035, +0.039 and +0.177 mangrove IoU at the three sites, stays
within 0.033 of drone only when the embedding is missing, and moves at most 0.013 across
embedding years 2017 to 2025. A three-year embedding stack adds nothing clear. The candidate was
not run on the 8 classes. This closes the fusion experiments.

### 2026-12-19: fusion point and input dropout on public aerial imagery (`wp/10_public_drone`, PR #27)

WP9's comparison of fusion points repeated on FLAIR-HUB (RGB, 11 classes, FLAIR's test departements
held out, 3-5 seeds). With the embedding present, bottleneck (+0.051 mIoU) and early (+0.049) fusion
gain most, then late (+0.034) and FiLM (+0.018, not clear). WP9 had late and bottleneck first. With
the embedding missing every design loses 0.11 to 0.19, early most. Whole-input dropout of 0.3 repairs
bottleneck (+0.044 present, -0.006 missing), early and FiLM, as in WP9, but only partly late fusion
(-0.073 missing). Late fusion's collapse on water with the embedding missing is tied to one training
seed. A second data draw (400 training tiles) gives the same ordering.

### 2026-12-19: storm damage in Sentinel-2 and the embeddings (`wp/8_storms`, PR #23)

The storm tables cut from the closed risk-factor package, with the cached open-data samples they
are computed from. After Hurricane Beryl (2024) and Melissa (2025), 32% and 93% of sampled
mangrove pixels at Black River, Jamaica lost greenness in Sentinel-2, against at most 2.3% in any
storm-free year; an AlphaEarth class map marks 23 to 26% as lost. No Baja California Sur storm
since 2017 exceeds its storm-free years in either source. Landsat extends the record to Hurricane
Odile (2014). Nothing here establishes a cause.
