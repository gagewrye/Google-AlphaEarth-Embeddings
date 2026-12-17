# Lead: how many local labels repair transfer?

Status: closed Dec 16, 2026 (answered). Approved by the coordinator (for Gage). Budget: under 1 day and
4 GPU hours, 3 cores, 8 GB. Own PR, branch `wp/5_unseen_fewshot`, base `wp/5_unseen`.
Affects: generalization section (practical advice for mapping a new coast), limitations.

## Finding that prompts it
Trained on the 11 regions, logistic regression scores 0.567 IoU on NZ Northland and 0.803 on
Qeshm; trained inside the region it scores 0.839 and 0.918
(`leads/2026-12-16-nz-temperate-mangrove.md`). The failure is transfer, so some number of local
labels must close it. Anyone mapping a new coast needs the curve between those two points.

## Next run
`python wp/5_unseen/fewshot.py run`, then `summarize`. For logistic regression and a plain
per-pixel MLP 128-64, on NZ Northland, Qeshm, Saloum and Baja north:

- k = 10, 30, 100, 300, 1,000, 3,000 local labelled pixels, drawn from 3 whole 0.1 degree blocks
  of the region (nested: the 10 are among the 30, and so on), not scattered single pixels.
- Three ways to use them: added to the 11-region pool at weight 1; added with the local set
  weighted to count as much as one training region in total (30,000 / k per pixel); and alone.
- Test on every block of the region not used for the local labels. Seeds 0-2 (11-region pixel
  sample and model seed) times 3 block draws each.
- Ends of the curve: k = 0 (zero-shot, same test blocks) and within-region 5-fold block
  cross-validation with 30,000 training pixels.

The labels are the same global products as everywhere else in the paper, so this measures
agreement with the label source, not accuracy against ground truth.

## Result
Measured (`results/fewshot_curve.csv`, `results/fewshot_tables.md`; mean over 3 seeds x 3 block
draws; agreement with the global-product labels, not ground truth). Logistic regression,
mangrove IoU on the region's other blocks:

| region | zero-shot | pool + 30 | pool + 100 | pool + 300 | pool + 3,000 | 300 alone | 3,000 alone | within-region |
|---|---|---|---|---|---|---|---|---|
| NZ Northland | 0.527 | 0.667 | 0.768 | 0.796 | 0.799 | 0.793 | 0.819 | 0.840 |
| Qeshm | 0.815 | 0.869 | 0.881 | 0.904 | 0.910 | 0.867 | 0.882 | 0.918 |
| Saloum | 0.909 | 0.949 | 0.951 | 0.950 | 0.952 | 0.907 | 0.946 | 0.961 |
| Baja north | 0.835 | 0.860 | 0.861 | 0.869 | 0.868 | 0.732 | 0.844 | 0.881 |

"pool + k" is the region-equal weighting. A few hundred local pixels from three blocks close
most of the gap: 300 take NZ Northland from 0.53 to 0.80 and Qeshm from 0.82 to 0.90. The
weighting matters: at weight 1 the same 300 pixels barely move logistic regression (NZ 0.545),
because they are 0.1% of the pool. Local labels alone need about 300 to 1,000 pixels to match,
and below 100 they are erratic (std 0.2-0.3). The per-pixel MLP ends at the same level and
gains from weight-1 labels sooner. Details and the MLP table are in the README.

## Proposed, not approved for now
- Add a temperate and an Indo-Pacific arid training region and re-score. It would need fresh
  unseen regions to test on.
- Check NZ Northland errors against imagery to separate GMW v3 label noise from model error.
