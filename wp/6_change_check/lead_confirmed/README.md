# WP6 lead: is the change report's confirmed multi-year mangrove loss real?

Run 2026-12-16 on branch `wp/6_confirmed_loss` (off `wp/6_change_check`). Approved by the coordinator for Gage. Lead note: `../leads/2026-12-16-confirmed-loss-blind-check.md`.

## Answer
About half of it. Against blind labels from Sentinel-2, 2017-18 vs 2024-25 (326 pixels, all 11 regions, `results/labels/`):

| | n | lasting change of cover | lasting vegetation loss | lasting woody loss |
|---|---|---|---|---|
| confirmed loss, weighted by each region's confirmed-loss pixels | 176 | 0.55 (0.45-0.65) | 0.47 (0.36-0.57) | 0.38 (0.29-0.47) |
| confirmed loss, unweighted | 176 | 0.61 (0.53-0.68) | 0.50 (0.43-0.57) | 0.40 (0.33-0.48) |
| edge loss, weighted | 55 | 0.29 (0.14-0.45) | 0.28 (0.13-0.44) | 0.19 (0.07-0.33) |
| edge loss, unweighted | 55 | 0.25 (0.16-0.38) | 0.22 (0.13-0.34) | 0.18 (0.10-0.30) |

Intervals: stratified bootstrap (weighted) and Wilson (unweighted), 95%. `precision.csv`.

Labeller controls, mixed blind into the same batches (`controls.csv`):

| control | n | result | 95% |
|---|---|---|---|
| sensitivity: positive controls (NDVI fell from >= 0.5 by >= 0.3, chosen without any map) labelled changed | 40 | 0.83 | 0.68-0.91 |
| the same, positives the map did not also flag | 36 | 0.81 | 0.65-0.90 |
| specificity: stable-mangrove controls labelled not changed | 55 | 0.91 | 0.80-0.96 |
| the same, controls whose NDVI moved by less than 0.1 | 44 | 0.98 | 0.88-1.00 |

So the labellers do call change when the imagery shows it. Applied to round 1: if they miss real change at this rate, the single-year precision of 0.028 becomes 0.034 (0.041 at the lower bound of sensitivity). The round-1 conclusion stands (`round1_bound.csv`). The positive controls are large, coherent NDVI drops, so this bounds conservatism for clear change, not for subtle change.

By starting greenness (`by_green.csv`). NDVI is top-of-atmosphere, 2017-18 median, at the pixel; the stable-mangrove controls have median 0.52 on this scale, so >= 0.5 is a strict test of canopy.

| confirmed loss | n | lasting change | vegetation loss | woody loss |
|---|---|---|---|---|
| NDVI 2017-18 >= 0.5 | 41 | 0.78 | 0.66 | 0.71 |
| NDVI 2017-18 < 0.5 | 135 | 0.56 | 0.45 | 0.31 |
| labeller saw woody cover in 2017-18 | 88 | 0.81 | 0.76 | 0.81 |
| labeller saw no woody cover in 2017-18 | 88 | 0.41 | 0.24 | 0 |

Half of the confirmed-loss pixels (88 of 176) were not woody canopy at the start by the labeller, and three quarters have NDVI below 0.5. Where there was canopy, about 80% of confirmed loss is a real loss of it. With a 0.4 NDVI cut: vegetation loss 0.72 above (n 58), 0.39 below (n 118). For edge loss: 0.50 where the labeller saw woody cover (n 20), 0.06 where not (n 35).

By region, confirmed loss, vegetation loss, n = 16 each (`by_region.csv`, Wilson intervals there): papua 15, matang 11, para 10, mahakam 9, mexico_pacific 9, rufiji 8, sundarbans 8, mekong 7, everglades 6, jamaica 4, niger_delta 1.

**Baja (`mexico_pacific`).** Confirmed loss: 11 of 16 a lasting change, 9 vegetation loss (4 woody -> bare or water, 5 herbaceous -> bare or water), 5 not a change (bare or intertidal in both periods). Only 1 of the 16 had NDVI >= 0.5 in 2017-18. Edge loss: 0 of 5 real (4 bare -> bare, 1 intertidal). The 16 pixels come from 10 chips. This agrees with WP8's finding that Baja's small losses sit largely on sparse or no canopy, and adds that about half of the confirmed-loss pixels did lose vegetation.

What confirmed loss is (`what_loss_is.csv`): woody -> water by erosion 36, woody -> woody 14, herbaceous -> herbaceous 10, intertidal -> water 7, pond -> pond 7, woody -> bare 7, woody -> pond 7, herbaceous -> pond 6, then smaller groups.

## Against the README and report
The report calls confirmed loss "real and large" outside Baja. By these labels the patch rule raises precision from about 3% (single-year pixel change, round 1) and about 25% (edge loss) to 55-61%, so the rule works as a filter, but the confirmed-loss hectares overstate lasting vegetation loss by about a factor of two, and lasting canopy loss by more. Niger Delta stands out (1 of 16). No IoU number is involved.

## Limits
- 10 m Sentinel-2, AI labellers, not field truth. 42 of the 176 confirmed-loss labels are low confidence. No second-labeller repeats in this round (round 1: kappa 0.88).
- Maps are the shipped model on this package's pull. Chip footprints of everglades, jamaica, mekong and sundarbans differ from the report's original pull, so those regions test the rule on a new draw of chips, not the report's own patches.
- All 400 chips per region are used, including the 100 placed on GMW change.
- "Woody" is any closed tree or shrub canopy; the labeller cannot tell mangrove from other trees. Dwarf or sparse mangrove may be labelled herbaceous, which is why vegetation loss is reported beside woody loss.
- Positive controls: 4 per region, none in niger_delta (no pixel met the rule on its 30 sampled chips).
- Sampled pixels in one patch are not independent; 176 pixels come from 108 chips.

## Method
1. `draw_confirmed_sample.py` (seed 66): shipped model over all chips and years, `report.change_maps` (the report's rule); per region 16 confirmed-loss, 5 edge-loss, 5 stable-mangrove pixels and up to 4 positive controls from Sentinel-2 NDVI on 30 random chips. `results/sample/key.csv` (strata), `sheet.csv` (id, coordinates, periods).
2. `../render_chips.py --span 2 --collection COPERNICUS/S2_HARMONIZED`: the round-1 chip layout with two-year periods (top of atmosphere, since surface reflectance does not cover 2017-18 everywhere).
3. `../label_batches.py make ... --allow-inside`: 7 batches in `data/lead_confirmed/batches` (gitignored, kept). One fresh agent per batch, given only its batch folder, with the round-1 prompt and `INSTRUCTIONS_multiyear.md` (the round-1 instructions verbatim plus a seven-line addendum on the two-year periods).
4. `analyze_confirmed.py`: first join of labels and key.

```bash
# from wp/6_change_check, PYTHONPATH=<worktree>/src
python lead_confirmed/draw_confirmed_sample.py
python render_chips.py --sheet lead_confirmed/results/sample/sheet.csv --out data/lead_confirmed/label_chips \
    --scenes lead_confirmed/results/sample/scenes.csv.gz --span 2 --collection COPERNICUS/S2_HARMONIZED
python label_batches.py make --dest data/lead_confirmed/batches --allow-inside --sheet lead_confirmed/results/sample/sheet.csv \
    --chips data/lead_confirmed/label_chips --out lead_confirmed/results/labels --size 47 --dup 0 --seed 66 \
    --instructions lead_confirmed/INSTRUCTIONS_multiyear.md
python label_batches.py collect --dest data/lead_confirmed/batches --allow-inside --out lead_confirmed/results/labels
python lead_confirmed/analyze_confirmed.py
```
No model was trained (nothing for W&B). Rows for the team table: `results/labels/summary_rows.csv`, appended to `../results/summary.csv`.
