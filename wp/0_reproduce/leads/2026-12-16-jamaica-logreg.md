# Lead: held-out Jamaica logistic regression, 0.575 (README) vs 0.828 (WP3)

Raised by WP3 through the coordinator. Affects README 2.1 ("Jamaica is the hardest region and the
one where logistic regression falls behind") and the abstract.

## Finding so far
Both runs use the same model (`pixel.make("logreg")`: sklearn LogisticRegression, max_iter 3000,
default L2, no standardization, no class weights), the same pixel sampler (30,000 px per training
region) and the same decision rule (argmax). They differ in the training set:
- README / `results/model_comparison/pixel_logreg`: the 4-region LORO, so 3 training regions
  (everglades, mekong, sundarbans), 90,000 px.
- WP3: 10 training regions, 300,000 px.
They also differ in chips (see 2026-12-16-chip-footprints.md).

## Next run
`reproduce_all.sh lead_jamaica`: held-out Jamaica logreg on today's chips, trained on 3 and on 10
regions, seeds 0-2. Result goes in the package README.
