# Lead: do a few local labels fix Papua?

Status: closed Dec 17, 2026 (answered for logistic regression and kNN; not answerable for the
chip-trained MLP, see below). Approved by the coordinator (for Gage), Dec 17, 2026. Budget 2 GPU hours, 3 cores,
8 GB. Own PR, branch `wp/4_loro_papua_labels`, stacked on `wp/4_loro`.
Affects: 2.1 model choice, the deployment advice in the conclusion, limitations.

## Finding that prompts it
With Papua held out, logistic regression (0.500 ± 0.002 IoU) calls every forest pixel mangrove,
and the regularized MLP scores 0.863, 0.716 and 0.544 by seed
(`leads/2026-12-17-papua-coastal-forest.md`). WP5 found that 300 local pixels, weighted as one
region, lift NZ Northland from 0.527 to 0.796 and Qeshm from 0.815 to 0.904.

## Next run
`python wp/4_loro/papua_labels.py run`, then `summarize` and `wandb`. Protocol in the script's
docstring: n = 0, 30, 100, 300, 1,000 local pixels from 3 whole 0.1 degree blocks, class-stratified
or mangrove and coastal forest only, added to the 10-region pool at WP5's region-equal weight;
logistic regression, a pixel-sampled regularized MLP and kNN; seeds 0-2 x 5 label draws; test on
Papua chips at least 2 km from every label chip.

## Result
Measured (`results/papua_labels/curve.csv`, `tables.md`, `confusion.csv`; 3 seeds x 5 label
draws = 15 repeats; agreement with the global-product labels, not ground truth). No GPU was used.

Split: Papua's 300 chips fall in few 0.1 degree blocks, so the 3 label blocks hold 133-180 chips
per draw and the test set is the other 96-142 chips, after dropping the 16-39 chips within 2 km
of a label chip. The nearest label and test chip centres are 2.0-2.1 km apart; chips are 1.28 km
wide, so they do not overlap but they are neighbours, not distant sites. Only n pixels from the
label chips are used.

Mangrove IoU on the test chips, mean ± std over the 15 repeats:

| model | draw | n = 0 | 30 | 100 | 300 | 1,000 |
|---|---|---|---|---|---|---|
| logistic regression | stratified | 0.464 ± 0.192 | 0.874 ± 0.137 | 0.875 ± 0.140 | 0.889 ± 0.121 | 0.896 ± 0.122 |
| logistic regression | mangrove + forest | 0.464 ± 0.192 | 0.920 ± 0.078 | 0.923 ± 0.079 | 0.926 ± 0.070 | 0.927 ± 0.070 |
| MLP + BN + dropout (pixel-sampled) | stratified | 0.918 ± 0.077 | 0.880 ± 0.114 | 0.883 ± 0.129 | 0.905 ± 0.104 | 0.915 ± 0.100 |
| MLP + BN + dropout (pixel-sampled) | mangrove + forest | 0.918 ± 0.077 | 0.919 ± 0.097 | 0.915 ± 0.111 | 0.919 ± 0.080 | 0.930 ± 0.060 |
| kNN | stratified | 0.838 ± 0.151 | 0.797 ± 0.162 | 0.888 ± 0.090 | 0.899 ± 0.093 | 0.908 ± 0.087 |
| kNN | mangrove + forest | 0.838 ± 0.151 | 0.900 ± 0.092 | 0.912 ± 0.088 | 0.916 ± 0.077 | 0.915 ± 0.073 |

The std is mostly the test set changing with the label draw, not model noise: the std of the
per-seed means is 0.02-0.07.

- **Thirty local pixels fix logistic regression.** At n = 0 it calls 99.6% of coastal forest
  mangrove (precision 0.46, coastal-forest IoU 0.004). With 30 pixels, 15 mangrove and 15 forest,
  that falls to 1.4% (precision 0.96, recall 0.96, coastal-forest IoU 0.97), and more labels add
  under 0.01 IoU. The gain is larger and faster than WP5's NZ Northland (0.527 to 0.796 at 300).
- **Targeted labels beat class-stratified ones at every n.** A stratified draw spends most of its
  budget on classes that are rare in Papua, and it costs mangrove recall (0.90 against 0.96 at
  n = 30-300): at n = 300, 3.5% of mangrove goes to classes other than forest or water.
- **kNN improves too** (0.838 to 0.916 at 300 mangrove + forest pixels), but 30 stratified pixels
  make it worse (0.797).
- **Confusion at n = 0 and n = 300** (`tables.md`): the only large error at n = 0 is coastal
  forest predicted as mangrove (logreg 99.6%, kNN 9.6%, MLP 2.8%); at n = 300 it is 0.9-1.3% for
  all three models.
- **The regularized MLP's seed instability: not answered.** The pixel-sampled regularized MLP
  used here is not unstable in the first place (0.913, 0.903, 0.940 by seed at n = 0; std of seed
  means 0.019, and 0.017-0.024 with 300 local pixels), unlike the chip-trained one in the main
  table (0.863, 0.716, 0.544). Local labels neither help nor hurt it beyond the draw noise. So the
  instability belongs to the chip-trained recipe (dense chips, class-weighted Jaccard loss,
  epoch chosen on validation blocks of the other regions), not to the architecture, and whether
  local labels cure that recipe is untested.

## What it means for the paper
The Papua failure of logistic regression is a missing-class-contrast problem that about 30
labelled pixels of mangrove and neighbouring forest repair. The deployment advice can stand with
a condition: on a coast where closed forest meets mangrove, add a few dozen local pixels of both.

## Not done
- Fine-tuning the chip-trained regularized MLP, FCN or SegFormer with local labels (would use
  the 2 GPU hours; proposed as the next step if the paper recommends a chip-trained model).
- Label and test chips are 2 km apart at the nearest; a stricter split (for example east and
  west halves of the box) would be a harder test.
