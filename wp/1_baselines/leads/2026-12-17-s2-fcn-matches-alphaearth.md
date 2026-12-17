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

## Follow-up fcn11 (approved by the coordinator, Dec 17): partial, stopped at the GPU budget

Run: `bash leads/fcn11/run.sh` (`python -m baselines.lead_fcn11 run --budget-hours 3.75`, then
`report`). Results: `leads/fcn11/results/summary.csv`, `leads/fcn11/results/table.md`.

The three inputs share the architecture (TinyFCN, width 64, dilations 1-2-4-8-16), schedule, loss,
validation blocks and scoring. They differ in the raster only: AlphaEarth is fed as released
(64 unit-vector channels); the S2 + S1 composite is z-scored per channel with label-free
statistics over all chips (14 channels); "both" stacks the two (78 channels). Parameters: 189,899,
186,699 and 190,795 (only the first 1x1 conv changes). Wall time per fold on the shared machine:
11.3, 3.9 and 14.1 minutes, most of it reading compressed chips with two loader workers.

Measured so far (the queue stopped starting folds after 3.75 GPU hours):

- **Seed 0, all 11 regions held out:** S2 + S1 0.860 mangrove IoU, AlphaEarth 0.854 (balanced
  accuracy 0.916 and 0.906). One seed, so no seed sd for the 11-region mean yet; on the four
  regions with three seeds the sd is 0.005 and 0.015.
- **The tie is an average of wins and losses, not uniform.** Paired by region, S2 + S1 minus
  AlphaEarth ranges from −0.062 (Mahakam) to +0.038 (Jamaica); S2 + S1 is ahead in 5 of 11.
- **Flagged regions.** Papua is the worst region for both (0.579 AlphaEarth, 0.612 S2 + S1).
  Niger Delta: 0.891 and 0.919. Without the two, the means are 0.880 and 0.881.
- **Stacking both helps, mostly in Papua** (8 of 11 regions, seed 0 only): +0.052 IoU on average
  over AlphaEarth alone, ahead in 7 of 8, +0.272 in Papua (0.579 → 0.851), −0.054 in Mexico
  Pacific. Without Papua the average gain is +0.020.

Not yet run: "both" for Pará, Rufiji and Sundarbans at seed 0; seeds 1 and 2 for the seven
regions outside the README's four (AlphaEarth and S2 + S1) and for every region ("both"). About
9.4 more GPU hours at the measured rates, which needs a budget extension. The queue is resumable:
rerun the same command.

Status: open, awaiting the extension decision.
