# Lead: do a few local labels fix Papua?

Status: open. Approved by the coordinator (for Gage), Dec 17, 2026. Budget 2 GPU hours, 3 cores,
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
