# Lead: a small CNN on the Sentinel-2 + Sentinel-1 composite matches AlphaEarth

Status: closed Dec 17, 2026. Result: confirmed on all 11 regions with 3 seeds; see "Follow-up fcn11" below.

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

## Follow-up fcn11 (approved by the coordinator; run Dec 17, 2026)

Run: `bash leads/fcn11/run.sh` (`python -m baselines.lead_fcn11 run`, then `report`), 13.5 GPU
hours in two sessions under the approved budgets. Results: `leads/fcn11/results/summary.csv`,
`leads/fcn11/results/table.md`.

The three inputs share the architecture (TinyFCN, width 64, dilations 1-2-4-8-16), schedule, loss,
validation blocks and scoring. They differ in the raster only: AlphaEarth is fed as released
(64 unit-vector channels); the S2 + S1 composite is z-scored per channel with label-free
statistics over all chips (14 channels); "both" stacks the two (78 channels). Parameters: 189,899,
186,699 and 190,795 (only the first 1x1 conv changes). Wall time per fold on the shared machine:
12.1, 3.9 and 15.2 minutes, most of it reading compressed chips with two loader workers.

**Result (all 11 regions held out, seeds 0-2, mean ± sd over seeds).**

| input | mangrove IoU | without Niger Delta and Papua | balanced accuracy |
|---|---|---|---|
| AlphaEarth | 0.863 ± 0.020 | 0.881 ± 0.006 | 0.916 ± 0.017 |
| S2 + S1 composite | 0.853 ± 0.007 | 0.877 ± 0.004 | 0.911 ± 0.004 |
| both stacked (seeds 0-1; seed 2 lacks Sundarbans) | 0.884 ± 0.010 | 0.891 ± 0.000 | 0.937 ± 0.008 |

- **The tie holds with seed spread.** The 0.010 IoU gap between AlphaEarth and the composite is
  half of AlphaEarth's own seed sd.
- **It is not uniform, but few regional differences are larger than seed noise.** S2 + S1 minus
  AlphaEarth ranges from −0.069 (Mahakam) to +0.038 (Jamaica); S2 + S1 is ahead in 4 of 11
  regions. The difference exceeds twice its seed sd in 2 of 11: Mahakam (−0.069 ± 0.008) and
  Pará (−0.010 ± 0.004), both for AlphaEarth.
- **Papua is unstable, not rescued.** AlphaEarth scores 0.579, 0.873 and 0.537 over the three
  seeds; the composite 0.612, 0.602, 0.588; both stacked 0.851, 0.669, 0.601. The seed-0 gain of
  +0.272 from stacking, reported in the partial result, was seed noise: over three seeds it is
  +0.044 ± 0.239. Most of AlphaEarth's seed sd on the 11-region mean comes from Papua.
- **Niger Delta:** 0.901 AlphaEarth, 0.888 S2 + S1, 0.934 both; no difference beyond seed noise.
- **Stacking adds a little:** +0.015 IoU over AlphaEarth on average (paired, same seeds), ahead in
  8 of 11 regions, beyond twice the seed sd only in Jamaica (+0.043 ± 0.021) and, the other way,
  Pará (−0.016 ± 0.004).

**Not run:** one fold, both stacked, seed 2, Sundarbans held out; the queue reached the 10-hour
extension cap one fold short. `bash leads/fcn11/run.sh` trains it (about 15 minutes).

**For the paper.** A 187k-parameter CNN on a 14-band annual Sentinel-2 + Sentinel-1 composite
matches the same CNN on AlphaEarth under leave-one-region-out. The embeddings' measured advantage
is with per-pixel models (logreg +0.025, MLP +0.036 IoU) and with few labels (+0.05 to +0.09 at 10
per class), not with a spatial model and all labels. Whether that changes the abstract's first
claim is Gage's call. The circularity of classes 2-11 with WorldCover was not tested.
