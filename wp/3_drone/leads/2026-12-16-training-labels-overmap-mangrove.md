# Lead: the 2020 training labels mark mangrove extent where the drone labels show no canopy

Opened 2026-12-16 (WP3). Status: **closed, confirmed as a difference of target** (see Result).
(The file name predates Gage's clarification that the drone labels measure canopy only.)

## Finding
On the 10 m pixels fully covered by hand-labelled drone pixels, the 2020 training label (GMW v3
extent, class 1) marks far more mangrove than the drone labels, which measure canopy. In Jamaica
about half of the label's mangrove pixels have less than 10% drone canopy cover.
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
2. Check whether it is change: apply the models to the 2020 embeddings
   as well as the flight-year ones (`score.py`, `emb_year` column) and see whether the map on
   2020 embeddings already disagrees with the 2020 label.
3. Split the map-vs-canopy gap from the label-vs-canopy gap: `results/attribution.csv`.

Budget: CPU only, under an hour.

## Paper section affected
Labels (Section 1) and every IoU measured against them (2.1 to 2.3): those numbers measure
agreement with GMW v3 extent, which at these sites is much larger than the canopy.

## Result
Closed 2026-12-16. Numbers in the "Extent labels vs canopy labels" section of `../README.md`.

1. Image check: Jamaica pixels the extent label calls mangrove with under 10% canopy are 12%
   green, against 90% where the two agree. The canopy labels describe the image.
2. Not change: on the 2020 embeddings the Jamaica maps score 0.438 / 0.445 IoU against canopy,
   against 0.425 / 0.428 on 2022.
3. The maps follow the extent label: a logreg that never saw Jamaica sides with it on 5,393 of
   the 5,920 disputed pixels; map-vs-extent IoU is 0.83 while map-vs-canopy IoU is 0.37.
4. Gage confirmed the drone labels measure canopy only. So this is extent versus canopy, not a
   demonstrated fault in GMW; whether GMW's extent is too generous cannot be settled with canopy
   labels.

Follow-up, approved: `2026-12-16-canopy-supported-labels.md`.
