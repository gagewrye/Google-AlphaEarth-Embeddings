# Addendum for this round (read first)

In this round BEFORE and AFTER are each a period of two calendar years: BEFORE = 2017-2018 and
AFTER = 2024-2025 (`period_before` and `period_after` in `sheet.csv`). Wherever the instructions
below say "year", read "period". The median views are medians of all clear looks in the two years
of the period, and the least-water and most-water dates are single dates from within the period.
The images are top-of-atmosphere reflectance, so they are slightly hazier than usual. Everything
else below applies unchanged.

# Labelling instructions: did the land cover of this pixel change?

You are labelling satellite image chips. Work only from the files in this folder:

- `sheet.csv`: one row per pixel to label: `id`, `lon`, `lat`, `year_before`, `year_after`
  (in this round: `period_before`, `period_after`).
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
