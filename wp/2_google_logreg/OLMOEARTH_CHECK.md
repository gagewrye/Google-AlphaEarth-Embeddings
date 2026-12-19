# Check: why OlmoEarth v1.3's AlphaEarth scores differ from ours on Ethiopia and Africa

OlmoEarth v1.3 (Tseng et al. 2026, arXiv 2610.32294, Table 1) reran 8 of Google's 15 evaluations
on the public annual AlphaEarth embeddings. Their linear-probe scores agree with ours on six of
the eight. They do not agree on two:

| Evaluation | OlmoEarth (ridge λ=0) | Ours (published) | Google |
|---|---|---|---|
| Ethiopia crops | 68.5 | 44.0 | 42.5 |
| Africa crop mask | 88.8 | 91.4 | 89.0 |

**Answer:** both gaps come from one difference in protocol. OlmoEarth does not use the released
train/test split. Their code pools the train and test rows, draws a class-balanced training set
from the pool, and scores on every row not drawn. When we run that protocol on our own cached
embeddings, we get their numbers: 70.0 on Ethiopia and 88.8 on Africa. Metric, probe, label set,
sample count and year are the same in both reruns. The published table uses the fixed split, and
the fixed split is what Google's paper describes, so our published numbers are the like-for-like
comparison with Google.

Run on 2026-12-19 with `python -m aef_eval.olmoearth_check`, from the same cached extraction
as the main WP2 run. No new Earth Engine pulls were needed. Outputs are in
`results/olmoearth_check/`: `summary.csv` (means), `draws.csv` (every draw), `per_class.csv`
(linear-probe recall by class) and `leakage.csv` (distance from each scored row to the nearest
training row).

## Settings side by side

Sources: OlmoEarth §3.1 and Table 1, plus their released code at
github.com/allenai/olmoearth_pretrain (commit `340df0a`): `evals/balanced_trial.py`, `evals/knn.py`,
`internal/all_evals.py` (`AEF_MAX_TRIAL_CAPS`), `evals/studio_ingest/registry.json` and
`evals/embedding_materializer/materialize.py`. Brown et al.: arXiv 2507.22291v2, Table 1,
§S17.3.4, §S17.3.6, Tables S11 and S14, §S18. Ours: `aef_eval/`.

| Setting | Brown et al. (Google) | Ours (WP2, published table) | OlmoEarth v1.3 |
|---|---|---|---|
| Dataset | Their own processing of EthCT2020 (Mendeley) and Kerner et al. 2024 | Zenodo 10.5281/zenodo.16585402, the files Google released | The same rows. Registry counts: Ethiopia 574 train / 978 val / 978 test = 2,530; Africa 400 / 1,078 / 1,078 = 2,556. Same totals as Zenodo, with Google's test split cut in half to make a val split |
| Classes | Ethiopia 4 (wheat, barley, maize, teff); Africa 2 (Table 1 says "4 classes" for Africa, but Table S11 and the data have 2) | 4; 2 | 4; 2 |
| Labels per class (max trial) | 49; 200 (Table 1) | 49; 200 (from the trial JSON) | 49; 200 (`AEF_MAX_TRIAL_CAPS`) |
| Where the training draw comes from | The fixed train split. Main text: "the remainder of the dataset reserved for testing". S18.4: "subsampling the full training split" | The fixed train split | **All splits pooled** (`draw_pool = ("train","val","test")`) |
| Where the score is computed | The fixed test split. Ethiopia 1,956 rows (Table S14 sums to 574 / 1,956, although the text says 873 / 1,657); Africa 2,156 | The fixed test split (1,956; 2,156) | **Every pooled row not drawn** (Ethiopia 2,334; Africa 2,156) |
| Spatial separation between train and score rows | Ethiopia: whole 1.28 km connected components go to one split. Africa: 1.28 km filtering | Inherited from the split | Gone for Ethiopia: drawn and scored rows come from the same components |
| Number of draws | Ethiopia 310 (S18.3, k = ⌈1000 / 2^log10 c′⌉; matches the trial JSON); Africa 1 | Ethiopia 310 × 3 seeds; Africa 1 | Ethiopia 296; Africa 217, from k = round(1000 / (2 log10 n)), their reading of S18.3 |
| Metric | Balanced accuracy | Balanced accuracy | Balanced accuracy. The code's primary metric is sklearn `balanced_accuracy_score`; the text's "mean accuracy" means the mean over draws |
| Linear probe | Least squares, λ = 0, one-vs-rest on ±1 targets | Same, with intercept | `RidgeClassifier` in closed form, λ = 0, intercept, one-vs-rest on ±1 targets. The same estimator |
| kNN | k = 1 and 3, L2 | k = 1 and 3, L2 | k = 5 and 20, cosine similarity, votes weighted by exp(sim/0.07) |
| Embedding | v2.0, float, summarised over each label's own valid period | Public annual v2.1 from Earth Engine (8-bit), year = the calendar year that contains the midpoint of the valid period | Public annual v1 from the AWS Open Data copy, dequantised int8, year = the midpoint year of the window's time range ("aligned to its labels' calendar year") |
| Pixel | The point | The point, on the native 10 m UTM grid | The centre pixel of a 32 × 32 window |

## Reruns from our embeddings

Each cell is the mean balanced accuracy over all draws and 3 seeds. The sd over draws is in
`summary.csv`; it is 0.02 to 0.06, so the standard error of every mean is under 0.003. The
protocols in the left five columns are defined in the docstring of `aef_eval/olmoearth_check.py`.

**Ethiopia crops** (49 per class; OlmoEarth reports 68.5 / 66.4 / 64.3)

| Probe | Fixed split (ours) | Pooled, OlmoEarth | Draw from train, score the rest | Pooled draw, score test rows only | Pooled, score only rows > 1.28 km from training |
|---|---|---|---|---|---|
| Linear (λ=0) | 0.440 | **0.700** | 0.505 | 0.625 | 0.596 |
| kNN5, OlmoEarth form | 0.333 | **0.691** | 0.474 | 0.588 | 0.582 |
| kNN20, OlmoEarth form | 0.313 | **0.665** | 0.456 | 0.524 | 0.578 |
| kNN1 (Google) | 0.400 | 0.684 | 0.489 | 0.603 | 0.592 |
| Linear, plain accuracy | 0.352 | 0.629 | | | |
| Linear, macro F1 | 0.215 | 0.415 | | | |

**Africa crop mask** (200 per class; OlmoEarth reports 88.8 / 87.6 / 86.9)

| Probe | Fixed split (ours) | Pooled, OlmoEarth | Pooled draw, score test rows only |
|---|---|---|---|
| Linear (λ=0) | 0.914 | **0.888** | 0.891 |
| kNN5, OlmoEarth form | 0.880 | **0.880** | 0.880 |
| kNN20, OlmoEarth form | 0.875 | **0.873** | 0.879 |
| kNN1 (Google) | 0.871 | 0.866 | 0.861 |

On Africa, "draw from train, score the rest" is identical to the fixed split. The train split is
exactly 200 per class, so nothing in it is left over. Buffering changes nothing either, because no
row in the dataset is within 1.28 km of another.

What the reruns show:

- **Ethiopia is explained by the split.** OlmoEarth's protocol, run on our embeddings, gives
  0.700, 0.691 and 0.665 against their 0.685, 0.664 and 0.643. Our fixed-split number is 0.440.
  So the protocol accounts for +26 of their +24.5 points. Our rerun lands 1.5 to 2.7 points above
  their figures. We have not traced that residual. Candidates are their window's centre pixel and
  their window time ranges, which we cannot see.
- **The mechanism for Ethiopia is spatial leakage, plus a change in which rows are scored.**
  Under pooling, 39% of scored rows are within 1.28 km of a training row and 8% within 100 m; under
  the fixed split, none are (`leakage.csv`). Two things follow:
  - The released test split has only 20 barley and 30 maize rows. Under pooling, barley and
    maize are scored mostly on leftover train-split rows from the same clusters as the drawn
    ones: 53 and 47 rows, with recall 0.71 and 0.81 against 0.48 and 0.55 (`per_class.csv`).
  - Removing every scored row within 1.28 km of a training row still leaves 0.596. Pooling
    also lets the training draw cover the test split's regions, which Google's
    component-based split deliberately prevents.
- **Africa is explained by the same pooling, but not through leakage.** Pooling gives 0.888,
  their exact number. The dataset was already spatially filtered, so pooling only reshuffles which
  of the 318 crop points are trained on and which are scored. The released test split's 118 crop
  points happen to be easier than average: recall is 0.966 under the fixed split against 0.924
  averaged over pooled draws. With one possible draw, our 0.914 sits about 2 sd above the pooled
  mean, where the sd over draws is 0.012.
- **Not the cause:** the metric (plain accuracy and macro F1 are both far below either balanced
  accuracy, so OlmoEarth reports balanced accuracy); the probe (same estimator; their kNN on the
  fixed split scores lower, not higher); the class set and labels per class (identical); the
  year (both take the midpoint year, and shifting Ethiopia's year either way lowers our linear probe by 3.6 to 5.1
  points, `results/lead_year_sensitivity.csv`).

## Verdicts

| Evaluation | Verdict | Like-for-like with Google? |
|---|---|---|
| Ethiopia crops | **Explained** by OlmoEarth pooling train and test and scoring the remainder: our embeddings give 0.700 under their protocol (theirs 0.685) and 0.440 under the fixed split. A residual of +1.5 to +2.7 points against their figures is not traced | Yes. Google's protocol is the fixed split (main text and S18.4), and our 0.440 against Google's 0.425 is the comparable pair. OlmoEarth's 68.5 is not comparable with Google's figure |
| Africa crop mask | **Explained** by the same pooling: 0.888 under their protocol, exactly their number; 0.914 on the fixed split | Yes, on protocol: the fixed split is Google's. Google's 0.890 is closer to the pooled mean than to our fixed-split value. On a single fixed draw, our +2.4 gap is about 2 sd of draw-to-draw spread, which supports the existing "just over the threshold" note |

## What this does not establish

- We did not run OlmoEarth's code or read their materialised AlphaEarth values. The match rests
  on reimplementing `balanced_trial.py` and `knn.py`. That match is exact for Africa and 1.5 to
  2.7 points high for Ethiopia.
- We cannot tell from the release whether their Table 1 used the `ethiopia_crops` or the
  `ethiopia_crops_year_aligned` window set. Both have the same row counts.
- Brown et al.'s Ethiopia text gives a 873 / 1,657 split, but their own Table S14 sums to the
  released 574 / 1,956. The WP2 README says the released split "is not the one behind the
  paper's figure". That should be softened to: the text and Table S14 disagree, and Table S14
  matches the release.
