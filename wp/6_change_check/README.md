# WP6 Independent change check

Question: is predicted change real, or tide and noise? Run on 2026-12-16 from branch `wp/6_change_check` (cut from `change-sweep-results` e46d9e5; results produced at dee6a19 and its parents).

## Answer
Mostly noise, about a fifth tide. Against blind labels made from Sentinel-2 for 440 pixels of the held-out blocks (2024 -> 2025):

| quantity | value | 95% interval | source |
|---|---|---|---|
| precision of detected change (logreg map 2024 != map 2025) | 0.028 (17 of 242 sampled, 0.070 unweighted) | 0.013-0.046 | `results/labels/pr.csv` |
| recall of detected change | 0.084 | 0.032-0.310 | `results/labels/pr.csv` |
| precision of forecast change (forecast class != current class) | 0.016 | 0.002-0.034 | `results/labels/pr.csv` |
| recall of forecast change | 0.031 | 0.003-0.139 | `results/labels/pr.csv` |
| share of detected change labelled a tide-stage or water-level artefact | 0.20 | | `results/labels/detected_change_mix.csv` |
| mangrove loss flagged by the map that is lasting woody loss | 4 of 77 (weighted 0.002) | Wilson 0.002-0.070 unweighted | `results/labels/mangrove.csv` |
| real change in the population (labelled) | 2.1% of pixels | | `results/labels/pr.csv` |
| labeller agreement on 88 repeats, changed yes / no | 98.9%, kappa 0.88 | | `results/labels/agreement.csv` |

Precision and recall are design-weighted (each sampled pixel stands for the population pixels of its region x stratum cell); intervals are a stratified bootstrap (2,000 resamples). Recall is wide because most real change lies in the large stable strata, where 8 of 198 sampled pixels were labelled changed.

What detected change turned out to be (weighted share): nothing visible 36%, greenness / haze / registration 37%, tide stage or water level 21%, real change 2.8% (clearing or conversion 2.0%, erosion 0.3%, accretion 0.5%).

Change AP vs persistence, with and without the tide control (targets: logreg maps, water and tidal flat merged; test blocks; seeds 0-2 x forecast years 2023-2025, mean +- sd of 9 runs; `results/tide_forecast/`):

| model | change AP | change AP, intertidal pixels removed |
|---|---|---|
| persistence (this year's map) | 0.419 +- 0.008 | 0.387 +- 0.009 |
| forecaster, no tide input | 0.474 +- 0.038 | 0.427 +- 0.052 |
| forecaster + tide covariates, all acquisitions | 0.444 +- 0.036 | 0.404 +- 0.048 |
| forecaster + tide covariates, clear-sky weighted (hindsight for the target year) | 0.437 +- 0.037 | 0.397 +- 0.052 |
| forecaster + placebo (same covariates, years shuffled within block) | 0.477 +- 0.032 | 0.430 +- 0.042 |
| calibrated persistence (MLP on this year's class probabilities) | 0.432 +- 0.018 | 0.390 +- 0.024 |
| calibrated persistence + tide covariates | 0.358 +- 0.026 | 0.334 +- 0.030 |

The tide covariate does not help: it lowers AP in 8 of 9 (all acquisitions) and 9 of 9 (clear-sky) paired runs, and the placebo matches the baseline. The forecaster's margin over persistence (+0.054) is unchanged by the control and also survives removing intertidal pixels (+0.040).

Change AP against the blind labels (seed 0, forecast 2025, 440 pixels, base rate 0.021; `results/labels/ap.csv`): forecaster 0.034 (CI 0.013-0.077), persistence 0.026 (0.010-0.061), difference +0.008 (0.001 to 0.019); with tide covariates 0.035 / 0.034; embedding distance 1 - cosine(2024, 2025), which reads the after year, 0.120 (0.063-0.356).

Against the README: the baseline reproduces (CLI rerun on this package's own pull, seed 0, 2025: forecaster 0.497, persistence 0.428; README 0.49 vs 0.42). Nothing contradicts a README number. The README's "a fifth of detected change is tidal flat to water" refers to unmerged classes; with the classes merged, as the forecaster is scored, the labels still put 21% of detected change down to tide stage or water level. What is new is that almost all of the rest is not real either.

## What this means for README 2.4
README 2.4 says the embeddings forecast "where change happens, modestly" (AP 0.46-0.50 vs 0.41-0.43 for persistence). That number reproduces here, and it is a statement about next year's *map* change: the positives are pixels whose logistic-regression class differs between two annual maps. By the blind labels about 3% of that single-year map change is a lasting change of cover, and against the labels the forecaster ranks real change at AP 0.034 vs 0.026 for persistence, at a base rate of 0.021. So the claim the data supports is "forecasts next year's map change", with the label result stated beside it; it does not support "forecasts where land cover will change". Decision from the coordinator (for Gage, Dec 16): the paper will word it that way. The repository README is Gage's to change and is not edited by this package.

## Limits
- Labels come from 10 m Sentinel-2 composites read by an AI labeller (Claude agents). They are not field truth. A change smaller than a pixel, under canopy, or between covers that look alike at 10 m (mangrove vs other forest) cannot be seen.
- The labeller's classes are physical cover (woody, herbaceous, water, intertidal, bare, built, pond). A map change between two classes inside one of these (mangrove -> coastal forest, cropland -> other land) is scored as not real. For mangrove <-> other forest within a year that is the right call; for cropland <-> other land some real change may be missed.
- One year pair (2024 -> 2025), one model seed for the sample. 25 pixels were labelled as real change, so per-type numbers are counts, not rates.
- "Changed" required the change to show in the yearly medians. Change late in 2025 (for example Hurricane Melissa, 28 Oct 2025) is under-counted; one Jamaica pixel was labelled storm damage without a class change.
- The labellers called none of the 440 pixels `unclear`, and 38 low-confidence. Dropping low-confidence labels leaves precision at 0.026.
- The population is the held-out test chips (16.1 M pixels), a third of which are centred on mangrove or on GMW change, not a region-wide area sample.
- The sample tests single-year, per-pixel change. The report's "confirmed" loss (patches >= 0.5 ha, stable for two years before and after) was not tested.

## What was done
1. **Own temporal chips.** `plan_chip_index.py` (chip footprints; identical to the shared `mangrove chips` footprints in all 11 regions, checked with `--check`) and `pull_temporal.py` (the files `mangrove temporal-chips` writes, all nine years of a chip in one request, test chips first): 4,395 chips, 2017-2025, in `data/temporal` (not in git).
2. **Model.** The shipped `models/change_logreg_k2.pt` cannot be used as held out on a fresh pull: the original chip footprints of everglades, jamaica, mekong and sundarbans do not come back from the config (note for WP0 in `leads/`). So the same model was retrained on this pull with the CLI and the sample was drawn from its own test blocks.
3. **Sample** (`draw_sample.py`, seed 6). Population: all valid pixels of the 980 test chips. 40 pixels per region, 440 in all, stratified by transition type: mangrove loss 77, mangrove gain 55, intertidal change 55, other change 55 (detected change, 6.4% of the population), tide flip 44 (tidal flat <-> water in the unmerged classes), forecast-flagged 33, embedding moved 33, stable mangrove 44, stable other 44. `results/sample/key.csv` holds the predictions; `sheet.csv` holds only id, coordinates and the two years.
4. **Image chips** (`render_chips.py`, reads only the sheet). Sentinel-2 surface reflectance, Cloud Score+ masked, 1.08 km and 270 m views, both years: yearly median in true colour, false colour, NDVI and MNDWI, plus the clear date with the least and the most water in the window, so tide stage is visible.
5. **Blind labelling** (`label_batches.py`). The sheet and chips were copied in 10 batches of 44 to a folder outside the repository. Each batch went to a separate fresh agent that was given only its folder path and the prompt below; it never saw the key, the predictions, this README or the hypotheses. 88 random ids (20%) were labelled again by two further fresh agents. The instructions were tried once on three development pixels (not in the sample) and clarified before the real run. Labels were joined to the key only afterwards (`analyze_labels.py`). After the join one chip was looked at by the package owner as a sanity check (px0014, labelled stable, agreed).
6. **Tide source** (`tide_covariate.py`). GOT5.5 global ocean tide model (NASA GSFC, R. Ray; 1/8 degree; downloaded from https://earth.gsfc.nasa.gov/sites/default/files/2024-07/GOT5.5.tar%201.gz by `pyTMD.datasets.fetch_gsfc_got`; public NASA release, the archive carries no licence text, its README asks for citation of Ray 2013, JGR 118, 4570-4584) evaluated with pyTMD 3.1.0 (MIT) at the time of every Sentinel-2, Landsat 8/9 and Sentinel-1 acquisition 2017-2025 at 526 block centres (852,568 acquisitions). No time-resolved tide model is in the Earth Engine catalogue.
   - **How it enters a forecast built on annual embeddings.** An annual embedding has no date; what differs between years is the mix of tide stages its looks caught. The covariate is, per 0.1 degree block and year, the mean, 10th and 90th percentile of tide height (in units of the block's tidal standard deviation) over optical and over radar acquisitions, for the two input years and the target year, plus the log tidal standard deviation: 19 numbers appended to the forecaster's input (`tide_forecast.py`). The all-acquisition version is known in advance (tides and orbits are predictable); the clear-sky-weighted version needs the target year's weather and is an upper bound. A tide-aware composite is not possible: the embeddings cannot be recomposed from selected dates.
   - **How good a proxy.** Weak. Across 385 sample windows the rank correlation between modelled tide height and the water extent Sentinel-2 saw on the same dates has median 0.15 (37% of windows above 0.3), and it is no higher where water extent varies most (`results/tide/validation_summary.csv`): a 1/8 degree ocean model does not carry phase and range into lagoons, deltas and creeks, and much of the water-extent variation is rain and river flooding. The year-to-year shift in the tide mix is also small: median 0.06 tidal standard deviations for the clear-sky optical mean, 90th percentile 0.16 (`results/tide/tide_year_to_year.csv`). The block-level rate of detected change does not follow it (Spearman 0.01 within region, `results/tide_forecast/tide_vs_change.csv`).

## Change types (the lead to watch)
`results/labels/by_cause.csv`. Of the 25 pixels labelled as real change: clearing or conversion 14 (9 detected by the map), erosion 8 (6 detected), accretion or colonisation 2 (2 detected), storm damage 1 (0 detected). Weighted detector recall: clearing 0.08 (CI 0.02-0.39), erosion 0.16 (0.03-1.0). Tidal flicker is not a real change type; it is 21% of detected change and 44% of the intertidal-change stratum. The counts are too small for a per-type claim. Region counts of real change among 22 detected pixels each: para 5, mahakam 4, matang 4, four regions 1, four regions 0 (`by_region.csv`).

Lead notes: `leads/`.

## Commands
All from `wp/6_change_check/`, with `PYTHONPATH=<worktree>/src` and `A:\anaconda3\envs\gee\python.exe` unless noted.

```bash
python plan_chip_index.py                      # chip footprints (then: --check A:/Desktop/AlphaEarth/repo/data/chips)
python pull_temporal.py                        # 4,395 temporal chips -> data/temporal
python -m mangrove_embed.cli --config config.yaml change --labels logreg --history 2 --test-year 2025 --seed 0 \
    --methods persistence classify_current next_class --save-bundle results/models/change_logreg_k2.pt
python draw_sample.py                          # results/sample/key.csv, sheet.csv, strata.csv
python render_chips.py                         # data/label_chips/*.png, results/sample/scenes.csv.gz
python label_batches.py make --dest <folder outside the repo>
#   one fresh agent per batch folder (prompt below)
python label_batches.py collect --dest <same folder>
python tide_covariate.py acquisitions          # Earth Engine
.venv/Scripts/python.exe tide_covariate.py heights    # pyTMD venv: uv venv ... --system-site-packages .venv; uv pip install pyTMD h5py netCDF4
python tide_covariate.py features && python tide_covariate.py validate
python tide_forecast.py --key results/sample/key.csv --wandb   # 9 runs x 6 variants, about 2.3 GPU hours
python analyze_labels.py                       # results/labels/*.csv
pytest tests wp/6_change_check/tests           # from the worktree root
```
`results/summary.csv` = `results/labels/summary_rows.csv` + `results/tide_forecast/summary_rows.csv`. W&B: project `alphaearth-mangrove-paper`, group `wp6`, 63 runs. The CLI baseline run is in `results/change/`. Model weights, chips, imagery and the tide model stay out of git (`data/`, `results/**/*.pt`).

## Prompt given to each labelling agent (verbatim, `<batch>` = its folder)
```
You are an image labeller. Your whole task is described in the file INSTRUCTIONS.md in this folder:

<batch>

Read INSTRUCTIONS.md first. Then label every id listed in sheet.csv in that folder from its image in the chips subfolder (open each PNG with the Read tool, one at a time), and write labels.csv into that folder exactly as the instructions specify.

Use only that folder: do not open, list or search anything outside it, and do not run code to analyse the images. Keep your own commentary short; the work product is labels.csv.

When you are done, reply with only the number of ids labelled and the path of labels.csv.
```

## Labelling instructions (verbatim copy of `labelling/INSTRUCTIONS.md`)

````markdown
# Labelling instructions: did the land cover of this pixel change?

You are labelling satellite image chips. Work only from the files in this folder:

- `sheet.csv`: one row per pixel to label: `id`, `lon`, `lat`, `year_before`, `year_after`.
- `chips/<id>.png`: one image per id.
- These instructions.

Rules:

- Use only this folder. Do not open, list or search any other folder, do not look anything up
  about these places, and do not run code to analyse the images. Every judgement must come from
  you looking at the image for that id (open each PNG with the Read tool, one at a time).
- You are not told how these pixels were chosen. Some changed and some did not; do not assume any
  proportion. Judge each pixel on its own image only.
- Label every id in `sheet.csv`. Do not skip any. If you cannot tell, say `unclear`.

## What each image shows

Each image is about one 10 m pixel, in two calendar years. Top half: the BEFORE year. Bottom half:
the AFTER year. In each half the first row is a 1.08 km view and the second row a 270 m zoom of
its centre. The small magenta square in the zoom rows is the 10 m pixel you label; the magenta
square in the wide rows is the extent of the zoom.

Six columns, the same in every row, all from Sentinel-2 (10 m, cloud-masked):

1. true colour, median of all clear looks in that year
2. false colour (SWIR1 / NIR / red), median of the year: vegetation is green, open water black or
   dark blue, wet mud and shallow or turbid water blue to purple, dry bare ground and sand pink to
   white, built-up grey-purple
3. NDVI, median of the year: red-brown = no vegetation, yellow = sparse, dark green = dense canopy
4. MNDWI, median of the year: blue-green = water or wet, brown = dry land or vegetation
5. false colour on the single clear date with the LEAST water in the window that year
6. false colour on the single clear date with the MOST water in the window that year

The yellow header line of each half gives the year, how many images went into the median, and the
dates and water share of the two single dates. Columns 5 and 6 show the range of water level
(tide stage, flooding) that the satellite saw within one year. Grey means no clear look.
Colour stretches are identical in both years, so colours can be compared directly.

## What to decide

For the marked 10 m pixel, compare the BEFORE year with the AFTER year.

**changed** = `yes` when the physical cover of the pixel in the after year is a different class
from the before year and the difference is lasting: it shows in the yearly median views (columns
1-4) and is not explained by water level. `no` when the cover is the same class in both years.
`unclear` when you cannot tell (pixel on a boundary you cannot resolve, no clear looks, etc.).

Not a change:

- **Tide stage or water level.** A surface that is exposed at low water and covered at high
  water is `intertidal` in both years, even if the two yearly medians look different (one year
  wetter or more often flooded than the other). If the low-water and high-water dates of the
  same year differ as much as the two years differ from each other, the difference is water
  level, not change.
- **Greenness, season, haze.** The same cover looking somewhat greener, browner, brighter or
  hazier is not a change of class. (Canopy that is damaged but still standing is recorded
  separately, see `canopy_damage`.)
- **A shift of one pixel.** Images are registered to about one pixel. Judge the marked pixel
  together with its immediate neighbours; a boundary that sits within a pixel of the same place
  in both years has not moved.

Classes (use exactly these words):

| class | meaning |
|---|---|
| `woody` | closed tree or shrub canopy, mangrove included (dark green in true colour, bright green in false colour, high NDVI all year) |
| `herbaceous` | marsh, grass, crops, sparse or low vegetation |
| `water` | open water at both low and high water dates |
| `intertidal` | mud or sand flat, exposed on some dates and under water on others |
| `bare` | dry bare ground, sand, salt pan, cleared land |
| `built` | buildings, roads, paved or constructed surfaces |
| `pond` | aquaculture, salt or other man-made pond (water or drained floor inside straight banks) |
| `unclear` | cannot tell |

Choosing a class:

- **Vegetation that floods.** Marsh, grass or trees standing in water on some dates stay
  `herbaceous` or `woody`. `intertidal` is only for unvegetated mud or sand.
- **Pixel on a boundary.** Label the pixel by the cover that fills most of the square. If the
  boundary is in the same place in both years, `changed` is `no` even when you are unsure which
  of the two classes the pixel is; give your best class, the same in both years, and lower the
  confidence.
- **Water that is never seen exposed.** If the pixel is under water on the least-water date of
  both years, it is `water`.
- Under turbid water the true colour, NDVI and MNDWI panels can be flat; use the false colour
  panels.

## What to record

Write one CSV file named `labels.csv` in this folder, with a header row and exactly these columns:

`id,changed,from_class,to_class,cause,tide_stage_artifact,canopy_damage,confidence,note`

- `id`: as in the sheet.
- `changed`: `yes`, `no` or `unclear`.
- `from_class`, `to_class`: the pixel's class in the before and after year, from the table above.
  They are equal when `changed` is `no`.
- `cause`: your best reading of why the pixel looks different between the two years, whether or
  not you called it a change (a pixel can be `changed = no` with cause `tide_stage`), one of
  - `none`: nothing differs
  - `tide_stage`: the difference is tide stage or water level at image time (a wetter or drier
    year included), the surface is the same
  - `phenology_or_noise`: seasonal greenness, haze, cloud remnants, registration
  - `storm_damage`: canopy browned, thinned or flattened over a broad area without straight edges
  - `clearing_conversion`: vegetation cut, land cleared, pond, field, road or building made (sharp or straight edges)
  - `erosion`: shoreline or bank retreated, land or vegetation became water or flat at the water's edge
  - `accretion_colonisation`: new flat, bar or land, or new vegetation spreading onto flat or bare ground
  - `flooding_drying`: a pond, lake or wetland filled or drained and stayed that way (the class changed)
  - `other`: something else (say what in `note`)
- `tide_stage_artifact`: `yes` if the apparent before / after difference at this pixel looks like
  tide stage or water level rather than a lasting change, else `no`.
- `canopy_damage`: for a pixel that is `woody` or `herbaceous` in the before year: `none`, `partial` (visibly
  browner or thinner in the after year but still vegetated) or `severe` (most of the vegetation gone). `na`
  when the pixel was not vegetation before.
- `confidence`: `high`, `medium` or `low`, for the `changed` call.
- `note`: about 20 words at most on what you saw. No commas (use semicolons).

Finish by replying with the number of ids labelled and the path of `labels.csv`. Do not include
anything else you were not asked for.
````
