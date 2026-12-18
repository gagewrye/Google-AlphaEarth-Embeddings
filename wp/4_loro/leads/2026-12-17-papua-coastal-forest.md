# Lead: Papua is hard for every trained model (followed, closed)

**Finding (seed 0).** With Papua held out and the other 10 regions in training, logistic
regression, the unregularized per-pixel MLP, SegFormer and the per-pixel FCN label almost all
forest as mangrove, while kNN and the regularized MLP (0.863) appeared to hold up.

**Evidence.** `results/per_region.csv`, `results/runs/all11/*/holdout_papua.json`,
`results/region_stats.csv`: Papua's chips are 47% mangrove and 46% coastal forest (next highest
region: Jamaica at 26%) with 1.5% water.

**Run.** Seeds 1 and 2 for the GPU models on the Papua fold, approved by the coordinator as part
of the main queue (`run_loro.py --seeds 1 2 --holdouts papua ...`).

**Result.** Mangrove IoU on Papua by seed (0, 1, 2):

| model | seed 0 | seed 1 | seed 2 | mean ± std | precision | recall |
|---|---|---|---|---|---|---|
| kNN | 0.863 | 0.911 | 0.900 | 0.891 ± 0.025 | 0.904 | 0.985 |
| pixel MLP (sklearn) | 0.591 | 0.916 | 0.893 | 0.800 ± 0.182 | 0.806 | 0.993 |
| MLP + BatchNorm + dropout | 0.863 | 0.716 | 0.544 | 0.708 ± 0.160 | 0.709 | 0.997 |
| dilated FCN | 0.719 | 0.846 | 0.514 | 0.693 ± 0.168 | 0.698 | 0.991 |
| per-pixel FCN | 0.597 | 0.841 | 0.507 | 0.648 ± 0.173 | 0.651 | 0.995 |
| SegFormer-B0 | 0.524 | 0.728 | 0.545 | 0.599 ± 0.112 | 0.600 | 0.997 |
| MLP, no regularization (torch) | 0.511 | 0.503 | 0.503 | 0.506 ± 0.005 | 0.506 | 0.999 |
| logistic regression | 0.501 | 0.498 | 0.501 | 0.500 ± 0.002 | 0.500 | 0.999 |

The seed-0 impression that the regularized MLP is safe in Papua was wrong: it scores 0.863, 0.716
and 0.544. Only kNN is reliably good. Logistic regression and the unregularized torch MLP fail the
same way every time (every forest pixel called mangrove); the regularized and convolutional models
land anywhere between that failure and 0.86 depending on the seed. Whether a trained model
separates mangrove from closed forest it has barely seen is decided by initialization, not by
architecture.

**Paper section affected.** 2.1 model choice and the conclusion "use a regularized per-pixel MLP
(or logistic regression) ... the safest choice on a new coast". On a coast where closed forest
meets mangrove, no trained model here is safe without local forest labels; kNN is.

**Not done.** A per-model confusion matrix for Papua (the fold files store per-class IoU only),
and a test of whether adding a few Papua forest labels fixes it. Proposed as a follow-up.
