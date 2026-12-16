# Lead: the 2020 training labels call bare mud and water "mangrove" at the drone sites

Opened 2026-12-16 (WP3). Status: **followed, confirmed** (see Result).

## Finding
On the 10 m pixels fully covered by hand-labelled drone pixels, the 2020 training label
(GMW v3 extent, class 1) marks far more mangrove than the drone labels do. In Jamaica about half
of the label's mangrove pixels have less than 10% drone mangrove cover.

## Evidence when the note was opened
`results/lead_label_disagreement.csv` (from `python -m drone_val.greenness`), site rows:

| site | label-mangrove pixels | of those, drone mangrove < 0.1 | drone cover of those pixels |
|---|---|---|---|
| Jamaica | 9,743 | 4,884 (50%) | 67% bare soil / mud, 27% water |
| La Paz | 2,243 | 730 (33%) | 78% bare soil / mud, 16% low vegetation |
| Puerto San Carlos | 2,579 | 582 (23%) | 44% bare soil / mud, 24% low vegetation, 22% water |

The mangrove mask in the drone labels is E4E's original hand-drawn mask, burned into every
relabelled chunk, so this is not an artefact of the November 2026 relabelling.

## Next run
1. Check the disagreement on the drone image itself, with neither label: share of green
   vegetation pixels (excess green) per 10 m pixel, by agreement group. `drone_val/greenness.py`.
2. Check whether it is change rather than label error: apply the models to the 2020 embeddings
   as well as the flight-year ones (`score.py`, `emb_year` column) and see whether the map on
   2020 embeddings already disagrees with the 2020 label.
3. Split model error from label error: `results/attribution.csv`.

Budget: CPU only, under an hour.

## Paper section affected
Labels (Section 1) and every IoU measured against them (2.1 to 2.3): those numbers measure
agreement with GMW v3, and at these sites GMW v3 overmaps mangrove.

## Result
Closed 2026-12-16, confirmed. Numbers in the "Label error vs model error" section of `../README.md`.

1. Image check: Jamaica pixels the label calls mangrove with under 10% drone mangrove are 12%
   green, against 90% where label and drone agree. The drone labels are right about those pixels.
2. Not change: on the 2020 embeddings the Jamaica maps score 0.438 / 0.445 IoU against the drone
   labels, against 0.425 / 0.428 on 2022.
3. The maps inherit the error: a logreg that never saw Jamaica repeats 5,393 of the label's 5,920
   mangrove errors there; map-vs-label IoU is 0.83 while map-vs-drone IoU is 0.37.

Proposed follow-up (not run, needs Gage: it changes how the paper reports accuracy): retrain
with mangrove labels restricted to pixels a canopy signal supports, or report canopy-based and
extent-based accuracy separately.
