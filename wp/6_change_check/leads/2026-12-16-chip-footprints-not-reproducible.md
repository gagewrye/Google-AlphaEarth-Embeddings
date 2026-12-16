# Note for WP0 (reproduction): four regions' chip footprints do not come back from a fresh pull

Date: 2026-12-16. From WP6. Status: open, belongs to WP0. WP6 worked around it (below).

## Finding
A fresh `mangrove chips` planning step followed by `mangrove temporal-chips` (commit e46d9e5,
`configs/default.yaml`, seed 42) returns the same 400 chip footprints per region as the checked-in
results for 7 regions, and different footprints for 4: **everglades, jamaica, mekong, sundarbans**
(the four leave-one-region-out regions).

## Evidence
- `results/change_report/loss_hotspots.csv` gives the lat/lon and chip id of 2,172 loss patches.
  Share of patches that fall inside the footprint of the chip with the same id in the fresh
  index: mahakam, matang, mexico_pacific, niger_delta, papua, para, rufiji 100%;
  everglades 0% (of 83), jamaica 0% (of 130), mekong 6% (of 744), sundarbans 17% (of 103).
- `results/change_report/baja/baja_tiles.geojson` lists all 400 mexico_pacific tiles: the fresh
  index matches every centre to the file's 3-decimal rounding.
- Total chip count matches (4,395; papua has 395).
- Consequence seen directly: the block split is one random stream over the regions in
  alphabetical order, so different footprints in everglades (first) change the test blocks of
  every region. Fresh pull: 980 test chips at seed 0; checked-in run: 1,080
  (`results/change/change_logreg_k2_y2025_s0/change.json`, test px 1,080,000). The `test` flag of
  the 400 Baja tiles agrees with the fresh split for only 67% of tiles.

## Likely cause (not verified)
`chips.plan_index` tops a region up with a different seed (`seed + 1000 + len(index)`) when an
index already exists. The four regions were probably first pulled with fewer chips and topped up
later, so their footprints depend on that history and not only on the config.

## What it means
- Numbers that depend on the chip set or the block split (pooled scores, all of 2.4-2.5) cannot be
  reproduced pixel for pixel from the config; they can only be re-estimated on a new draw.
- The shipped `models/change_logreg_k2.pt` cannot be scored as "held out" on a fresh pull: its
  training blocks are not the fresh pull's training blocks.

## What WP6 did
Retrained the same model on its own pull (`mangrove change --labels logreg --history 2
--save-bundle`) and drew the blind sample from that model's own held-out blocks.

## Suggested next step (WP0)
Compare the shared `data/chips/*/index.csv` with the four regions' original indexes if Gage still
has them, and either check the original index files in or make `plan_index` independent of
top-up history.
