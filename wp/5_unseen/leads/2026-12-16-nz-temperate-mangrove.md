# Lead: temperate mangrove in New Zealand is missed (and Qeshm's sparse mangrove partly)

Status: open (Dec 16, 2026). Budget: CPU only, under 1 hour. Affects: generalization section
(unseen regions), limitations.

## Finding
With seed 0 of every model trained on all 11 regions, mangrove IoU on `nz_northland` is 0.40-0.58,
against 0.84-0.88 on Baja north and 0.93-0.96 on Saloum. Recall is 0.54-0.69 for every model:
missed mangrove is predicted as other land (shrub and grass), herbaceous wetland, salt marsh,
coastal forest and tidal flat. False mangrove is almost all coastal forest. On `qeshm` recall is
0.74-0.85 with precision near 1.0, and the missed mangrove is predicted barren.

## Question
Is this a transfer failure (the 11 tropical and subtropical training regions hold nothing like
low temperate Avicennia), or do the embeddings not separate this mangrove from its neighbours
under these labels at all?

## Next run
`python wp/5_unseen/within_region.py`: logistic regression trained and tested inside each
unseen region with 5-fold spatial block cross-validation (0.1 degree blocks), same pixel sampling
as the main runs. If the within-region IoU is high, the embeddings carry the signal and the gap
is transfer. This is a diagnostic only: it trains on unseen-region labels, so its numbers are
never reported as unseen-region scores, and nothing in the main runs is changed because of it.

## Result
(pending)
