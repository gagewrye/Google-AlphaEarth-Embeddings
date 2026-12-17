# Lead: a small CNN on the Sentinel-2 + Sentinel-1 composite matches AlphaEarth

Status: open. Evidence in hand; the follow-up runs below are proposed, not run.

**Finding.** With the repo's dilated FCN (630 m receptive field), the 14-band S2 + S1 annual
composite scores 0.875 ± 0.005 mangrove IoU on the README's four held-out regions, AlphaEarth
0.864 ± 0.015, CCDC 0.851 ± 0.006 (3 seeds each). With per-pixel models AlphaEarth leads by
0.025-0.036 (logreg 0.850 vs 0.825, MLP 0.868 vs 0.832, 11 regions).

**Evidence.** `results/summary.csv`, rows `model=fcn`; `results/fcn/<features>/loro_fcn_s*/`;
tables in `results/table.md`.

**What it means.** The embeddings do not carry mangrove information the annual composite lacks;
they make it linearly readable per pixel. That supports "a per-pixel model is enough" and weakens
any reading of the paper as "embeddings beat raw imagery".

**Next runs (about 3 GPU hours, within the lead budget).**
1. FCN on S2 + S1 and AlphaEarth with all 11 regions held out in turn (now 4).
2. Probes on AlphaEarth and S2 + S1 concatenated, to see whether they are complementary.
3. Repeat against WP3's drone labels, since classes 2-11 derive from WorldCover (a Sentinel-1/2
   product) and the composite may be favoured by that.

**Paper section affected.** Main results table and the abstract's first claim. Changing the main
claim needs Gage's decision, so this is raised as a question rather than followed further.
