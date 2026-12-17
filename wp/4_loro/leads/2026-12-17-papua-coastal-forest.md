# Lead: Papua fails for linear and unregularized models (proposed, not followed)

**Finding.** With Papua held out and the other 10 regions in training, logistic regression
(0.500 ± 0.002 IoU, 3 seeds), the unregularized per-pixel MLP (0.511), SegFormer (0.524) and the
per-pixel FCN (0.597) label almost all forest as mangrove: recall 0.99-1.00, precision 0.50-0.60,
coastal-forest IoU 0.00 for logreg. kNN (0.891 ± 0.025), the regularized MLP (0.863) and the
dilated FCN (0.719) hold up; the sklearn MLP swings by seed (0.59, 0.92, 0.89).

**Evidence.** `results/per_region.csv`, `results/runs/all11/*/holdout_papua.json`,
`results/region_stats.csv`: Papua's chips are 47% mangrove and 46% coastal forest (next highest
region: Jamaica at 26%) with 1.5% water. Only seed 0 exists for the GPU models.

**Next run (not done; needs GPU hours beyond the 12 h cap).** Seeds 1 and 2 for the GPU models on
the Papua fold alone (10 folds, about 1.7 GPU h) to see whether the regularized MLP's 0.863 is
stable, then the Papua confusion matrix per model.

**Paper section affected.** 2.1 model choice and the conclusion "use a regularized per-pixel MLP
(or logistic regression)": on this evidence logistic regression is not safe on a coast where
closed forest meets mangrove.

**Status.** Open; raised in the WP4 report.
