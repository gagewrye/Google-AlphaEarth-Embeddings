# Lead: how many local labels repair transfer?

Status: open (Dec 16, 2026). Approved by the coordinator (for Gage). Budget: under 1 day and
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
(pending)

## Proposed, not approved for now
- Add a temperate and an Indo-Pacific arid training region and re-score. It would need fresh
  unseen regions to test on.
- Check NZ Northland errors against imagery to separate GMW v3 label noise from model error.
