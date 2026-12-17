# Lead: buffered check with a random-drop control

**Status:** followed, closed. Dec 16, 2026.

**Finding that prompted it.** The block-size sweep alone is ambiguous: logistic regression loses
0.010 IoU from 5.6 to 11 km blocks, but the spread over block assignments (0.009 to 0.020) is as
large, and larger blocks also change which places are tested.

**Run.** Fix the test chips, drop training chips within 1.81, 5 and 10 km of them, and compare
with dropping the same number at random (`wp7_sweep.py run --exp buffer`).

**Result.** Buffered minus control: -0.0004 at 1.81 km, -0.004 at 5 km (logreg, 10 assignments,
SE 0.001); -0.007 for the per-pixel FCN and the regularized MLP at 5 km (3 assignments). At 10 km
the buffer removes most of a small region's training chips and the drop (-0.038) is no longer
about proximity. Source: `results/buffer_table.csv`.

**Paper section affected.** Evaluation methods: pooled scores are inflated by under 0.01 by
proximity of training chips.
