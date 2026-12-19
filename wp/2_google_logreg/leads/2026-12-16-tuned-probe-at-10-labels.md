# Lead: a regularised probe wins at 10 labels per class and on many-class tasks

Status: followed inside the package (no extra budget used), closed with the result below.

**Finding.** On the released annual embeddings, logistic regression tuned by inner cross-validation
beats the best of Google's probes on 10 of 13 classification evaluations at 10 labels per class
(+1.0 to +6.8 points of balanced accuracy) and on the many-class evaluations at the max label
count (lucas_lc +5.5, canada_crops_fine +3.6, lucas_lu +2.6). Much of the 10-label gain is
Google's unregularised least-squares probe failing when the label count is near the 64 embedding
dimensions (lcmap_lc: 0.437 with 60 labels, against kNN 0.707 and tuned 0.746).

**Evidence.** `results/table_lowshot.md`, `results/table_max.md`; 3 seeds, 500 draws per seed.

**What was run.** Feature scaling was added to the sweep (raw or standardised), since without it a
loss to least squares could be blamed on scaling. Standardised features were chosen on 5 of the
single-draw max trials (descals, glance, lcmap_luc, lucas_lc, lucas_lu).

**Paper section.** Supporting table on Google's datasets; also relevant to WP1, whose linear
probes at 10 labels per class would hit the same least-squares failure for any feature set with
about as many dimensions as labels.

**Not shown.** That the tuned probe beats Google's reported numbers in general: only 6 of 15
evaluations reproduce within 2 points.
