# Lead: temperate mangrove in New Zealand is missed (and Qeshm's sparse mangrove partly)

Status: closed Dec 16, 2026 (answered: transfer failure, not a missing signal). Budget: CPU only, under 1 hour. Affects: generalization section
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
Measured (`results/within_region.csv`, logistic regression, 5-fold block CV inside the region,
mean of seeds 0-2; these train on the region's own labels and are not unseen-region scores):

| region | within-region IoU | recall | precision |
|---|---|---|---|
| nz_northland | 0.839 | 0.912 | 0.914 |
| qeshm | 0.918 | 0.959 | 0.955 |
| saloum | 0.961 | 0.985 | 0.976 |
| baja_north | 0.881 | 0.933 | 0.940 |

The embeddings do separate New Zealand's mangrove from its neighbours when the model has seen
them (0.84, against about 0.55 for the same model trained on the 11 regions; see the README for
the final all-seed transfer numbers). So the failure is one of transfer: the training set has no
temperate, low-stature Avicennia next to pasture, scrub and salt marsh. The same holds, more
mildly, for Qeshm's sparse Avicennia on bare flats (0.92 within the region).

Not tested, proposed in the README: whether adding one temperate region (for example southeast
Australia) to training closes the gap, and whether part of the residual error in New Zealand is
label noise in GMW v3, which no within-region number can show.
