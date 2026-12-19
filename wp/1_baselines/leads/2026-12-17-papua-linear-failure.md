# Lead: AlphaEarth's linear models fail on Papua, its kNN does not

Status: open, handed to WP4 (full LORO with seeds) as a note; not followed here.

**Finding.** With Papua held out (chip pixels, mean of 3 seeds), AlphaEarth logistic regression
scores 0.501 mangrove IoU and AlphaEarth kNN (k=1) 0.871. Every imagery baseline's logreg does
better there than AlphaEarth's: Clay 0.707, MOSAIKS 0.650, CCDC 0.584, S2 + S1 0.575, S2 0.545.
Jamaica is the mirror image: AlphaEarth kNN 0.428, logreg 0.832.

**Evidence.** `results/table.md`, "Mangrove IoU by held-out region" for logreg and kNN.

**Next run.** Per-class confusion for Papua under logreg vs kNN (which class absorbs the
mangrove: coastal forest or herbaceous wetland?), and whether a region-centred embedding fixes it.

**Paper section affected.** Generalization: a region where model ranking flips.
