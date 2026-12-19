## A. Existing models against both targets (drone-scored pixels where the 2020 label is defined; fraction 0.5; mean over seeds)

| site | split | model | pixels | extent IoU (2020 label) | canopy IoU (drone) | extent_label_vs_canopy |
|---|---|---|---|---|---|---|
| jamaica | holdout_jamaica | knn | 16042 | 0.765 ± 0.007 | 0.356 ± 0.003 | 0.401 |
| jamaica | holdout_jamaica | logreg | 16042 | 0.830 ± 0.002 | 0.370 ± 0.001 | 0.401 |
| jamaica | holdout_jamaica | mlp | 16042 | 0.765 ± 0.022 | 0.382 ± 0.024 | 0.401 |
| jamaica | pooled | knn | 16042 | 0.857 ± 0.006 | 0.383 ± 0.007 | 0.401 |
| jamaica | pooled | logreg | 16042 | 0.837 ± 0.001 | 0.377 ± 0.002 | 0.401 |
| jamaica | pooled | mlp | 16042 | 0.835 ± 0.001 | 0.377 ± 0.008 | 0.401 |
| la_paz | holdout_mexico_pacific | knn | 3320 | 0.739 ± 0.008 | 0.527 ± 0.039 | 0.572 |
| la_paz | holdout_mexico_pacific | logreg | 3320 | 0.751 ± 0.020 | 0.634 ± 0.014 | 0.572 |
| la_paz | holdout_mexico_pacific | mlp | 3320 | 0.712 ± 0.044 | 0.601 ± 0.093 | 0.572 |
| la_paz | pooled | knn | 3320 | 0.734 ± 0.007 | 0.591 ± 0.036 | 0.572 |
| la_paz | pooled | logreg | 3320 | 0.779 ± 0.012 | 0.538 ± 0.009 | 0.572 |
| la_paz | pooled | mlp | 3320 | 0.747 ± 0.019 | 0.676 ± 0.018 | 0.572 |
| puerto_san_carlos | holdout_mexico_pacific | knn | 5639 | 0.812 ± 0.018 | 0.666 ± 0.028 | 0.665 |
| puerto_san_carlos | holdout_mexico_pacific | logreg | 5639 | 0.825 ± 0.013 | 0.707 ± 0.012 | 0.665 |
| puerto_san_carlos | holdout_mexico_pacific | mlp | 5639 | 0.809 ± 0.017 | 0.683 ± 0.044 | 0.665 |
| puerto_san_carlos | pooled | knn | 5639 | 0.874 ± 0.006 | 0.657 ± 0.020 | 0.665 |
| puerto_san_carlos | pooled | logreg | 5639 | 0.867 ± 0.001 | 0.641 ± 0.002 | 0.665 |
| puerto_san_carlos | pooled | mlp | 5639 | 0.875 ± 0.032 | 0.701 ± 0.004 | 0.665 | 

## B. Canopy-supported labels, NDVI threshold 0.2 fixed in advance (mangrove; canopy = drone fraction >= 0.5, stable mask; mean ± sd over seeds)

| site | split | model | variant | canopy IoU | precision | recall | extent IoU, region chips | extent_recall | site_extent_iou |
|---|---|---|---|---|---|---|---|---|---|
| jamaica | holdout_jamaica | logreg | original | 0.424 ± 0.001 | 0.427 | 0.983 | 0.827 ± 0.004 | 0.922 | 0.828 |
| jamaica | holdout_jamaica | logreg | mask@0.2 | 0.460 ± 0.002 | 0.464 | 0.982 | 0.826 ± 0.004 | 0.905 | 0.828 |
| jamaica | holdout_jamaica | logreg | relabel@0.2 | 0.658 ± 0.010 | 0.669 | 0.976 | 0.805 ± 0.004 | 0.876 | 0.555 |
| jamaica | holdout_jamaica | mlp_bn_do | original | 0.443 ± 0.010 | 0.447 | 0.977 | 0.815 ± 0.024 | 0.865 | 0.828 |
| jamaica | holdout_jamaica | mlp_bn_do | mask@0.2 | 0.494 ± 0.008 | 0.499 | 0.981 | 0.816 ± 0.012 | 0.861 | 0.791 |
| jamaica | holdout_jamaica | mlp_bn_do | relabel@0.2 | 0.661 ± 0.009 | 0.673 | 0.975 | 0.795 ± 0.021 | 0.830 | 0.546 |
| jamaica | pooled | logreg | original | 0.428 ± 0.000 | 0.431 | 0.983 | 0.923 ± 0.006 | 0.968 | 0.838 |
| jamaica | pooled | logreg | mask@0.2 | 0.465 ± 0.002 | 0.469 | 0.983 | 0.923 ± 0.006 | 0.953 | 0.827 |
| jamaica | pooled | logreg | relabel@0.2 | 0.646 ± 0.009 | 0.655 | 0.979 | 0.910 ± 0.011 | 0.936 | 0.567 |
| jamaica | pooled | mlp_bn_do | original | 0.436 ± 0.006 | 0.440 | 0.978 | 0.937 ± 0.003 | 0.966 | 0.853 |
| jamaica | pooled | mlp_bn_do | mask@0.2 | 0.489 ± 0.011 | 0.496 | 0.972 | 0.932 ± 0.005 | 0.950 | 0.797 |
| jamaica | pooled | mlp_bn_do | relabel@0.2 | 0.633 ± 0.014 | 0.649 | 0.961 | 0.914 ± 0.014 | 0.931 | 0.558 |
| la_paz | holdout_mexico_pacific | logreg | original | 0.655 ± 0.032 | 0.657 | 0.997 | 0.870 ± 0.011 | 0.888 | 0.759 |
| la_paz | holdout_mexico_pacific | logreg | mask@0.2 | 0.754 ± 0.032 | 0.760 | 0.989 | 0.847 ± 0.020 | 0.848 | 0.719 |
| la_paz | holdout_mexico_pacific | logreg | relabel@0.2 | 0.745 ± 0.023 | 0.746 | 0.998 | 0.859 ± 0.015 | 0.863 | 0.726 |
| la_paz | holdout_mexico_pacific | mlp_bn_do | original | 0.655 ± 0.041 | 0.660 | 0.990 | 0.890 ± 0.005 | 0.917 | 0.749 |
| la_paz | holdout_mexico_pacific | mlp_bn_do | mask@0.2 | 0.705 ± 0.016 | 0.707 | 0.996 | 0.909 ± 0.007 | 0.920 | 0.732 |
| la_paz | holdout_mexico_pacific | mlp_bn_do | relabel@0.2 | 0.729 ± 0.020 | 0.743 | 0.976 | 0.903 ± 0.010 | 0.916 | 0.724 |
| la_paz | pooled | logreg | original | 0.605 ± 0.017 | 0.605 | 1 | 0.923 ± 0.006 | 0.968 | 0.778 |
| la_paz | pooled | logreg | mask@0.2 | 0.636 ± 0.007 | 0.636 | 1 | 0.923 ± 0.006 | 0.953 | 0.790 |
| la_paz | pooled | logreg | relabel@0.2 | 0.670 ± 0.005 | 0.670 | 1 | 0.910 ± 0.011 | 0.936 | 0.770 |
| la_paz | pooled | mlp_bn_do | original | 0.659 ± 0.023 | 0.659 | 0.999 | 0.937 ± 0.003 | 0.966 | 0.768 |
| la_paz | pooled | mlp_bn_do | mask@0.2 | 0.716 ± 0.004 | 0.717 | 0.997 | 0.932 ± 0.005 | 0.950 | 0.737 |
| la_paz | pooled | mlp_bn_do | relabel@0.2 | 0.750 ± 0.005 | 0.752 | 0.996 | 0.914 ± 0.014 | 0.931 | 0.718 |
| puerto_san_carlos | holdout_mexico_pacific | logreg | original | 0.680 ± 0.014 | 0.706 | 0.949 | 0.870 ± 0.011 | 0.888 | 0.821 |
| puerto_san_carlos | holdout_mexico_pacific | logreg | mask@0.2 | 0.743 ± 0.008 | 0.796 | 0.918 | 0.847 ± 0.020 | 0.848 | 0.776 |
| puerto_san_carlos | holdout_mexico_pacific | logreg | relabel@0.2 | 0.735 ± 0.017 | 0.772 | 0.939 | 0.859 ± 0.015 | 0.863 | 0.807 |
| puerto_san_carlos | holdout_mexico_pacific | mlp_bn_do | original | 0.706 ± 0.028 | 0.736 | 0.947 | 0.890 ± 0.005 | 0.917 | 0.811 |
| puerto_san_carlos | holdout_mexico_pacific | mlp_bn_do | mask@0.2 | 0.701 ± 0.014 | 0.725 | 0.956 | 0.909 ± 0.007 | 0.920 | 0.849 |
| puerto_san_carlos | holdout_mexico_pacific | mlp_bn_do | relabel@0.2 | 0.714 ± 0.027 | 0.741 | 0.952 | 0.903 ± 0.010 | 0.916 | 0.830 |
| puerto_san_carlos | pooled | logreg | original | 0.653 ± 0.006 | 0.659 | 0.986 | 0.923 ± 0.006 | 0.968 | 0.860 |
| puerto_san_carlos | pooled | logreg | mask@0.2 | 0.675 ± 0.003 | 0.684 | 0.982 | 0.923 ± 0.006 | 0.953 | 0.879 |
| puerto_san_carlos | pooled | logreg | relabel@0.2 | 0.681 ± 0.002 | 0.690 | 0.982 | 0.910 ± 0.011 | 0.936 | 0.886 |
| puerto_san_carlos | pooled | mlp_bn_do | original | 0.687 ± 0.014 | 0.697 | 0.979 | 0.937 ± 0.003 | 0.966 | 0.888 |
| puerto_san_carlos | pooled | mlp_bn_do | mask@0.2 | 0.707 ± 0.006 | 0.717 | 0.981 | 0.932 ± 0.005 | 0.950 | 0.888 |
| puerto_san_carlos | pooled | mlp_bn_do | relabel@0.2 | 0.709 ± 0.007 | 0.721 | 0.978 | 0.914 ± 0.014 | 0.931 | 0.885 | 

## B2. Same, without the stable mask

| site | split | model | variant | canopy IoU | precision | recall | extent IoU, region chips | extent_recall | site_extent_iou |
|---|---|---|---|---|---|---|---|---|---|
| jamaica | holdout_jamaica | logreg | original | 0.403 ± 0.001 | 0.407 | 0.975 | 0.827 ± 0.004 | 0.922 | 0.828 |
| jamaica | holdout_jamaica | logreg | mask@0.2 | 0.449 ± 0.001 | 0.455 | 0.972 | 0.826 ± 0.004 | 0.905 | 0.828 |
| jamaica | holdout_jamaica | logreg | relabel@0.2 | 0.640 ± 0.010 | 0.655 | 0.966 | 0.805 ± 0.004 | 0.876 | 0.555 |
| jamaica | holdout_jamaica | mlp_bn_do | original | 0.429 ± 0.013 | 0.435 | 0.967 | 0.815 ± 0.024 | 0.865 | 0.828 |
| jamaica | holdout_jamaica | mlp_bn_do | mask@0.2 | 0.485 ± 0.009 | 0.493 | 0.970 | 0.816 ± 0.012 | 0.861 | 0.791 |
| jamaica | holdout_jamaica | mlp_bn_do | relabel@0.2 | 0.649 ± 0.009 | 0.665 | 0.963 | 0.795 ± 0.021 | 0.830 | 0.546 |
| jamaica | pooled | logreg | original | 0.410 ± 0.000 | 0.415 | 0.973 | 0.923 ± 0.006 | 0.968 | 0.838 |
| jamaica | pooled | logreg | mask@0.2 | 0.459 ± 0.001 | 0.465 | 0.971 | 0.923 ± 0.006 | 0.953 | 0.827 |
| jamaica | pooled | logreg | relabel@0.2 | 0.635 ± 0.009 | 0.649 | 0.967 | 0.910 ± 0.011 | 0.936 | 0.567 |
| jamaica | pooled | mlp_bn_do | original | 0.423 ± 0.010 | 0.430 | 0.966 | 0.937 ± 0.003 | 0.966 | 0.853 |
| jamaica | pooled | mlp_bn_do | mask@0.2 | 0.482 ± 0.013 | 0.492 | 0.960 | 0.932 ± 0.005 | 0.950 | 0.797 |
| jamaica | pooled | mlp_bn_do | relabel@0.2 | 0.623 ± 0.013 | 0.645 | 0.948 | 0.914 ± 0.014 | 0.931 | 0.558 |
| la_paz | holdout_mexico_pacific | logreg | original | 0.607 ± 0.047 | 0.608 | 0.997 | 0.870 ± 0.011 | 0.888 | 0.759 |
| la_paz | holdout_mexico_pacific | logreg | mask@0.2 | 0.753 ± 0.032 | 0.760 | 0.988 | 0.847 ± 0.020 | 0.848 | 0.719 |
| la_paz | holdout_mexico_pacific | logreg | relabel@0.2 | 0.744 ± 0.023 | 0.746 | 0.997 | 0.859 ± 0.015 | 0.863 | 0.726 |
| la_paz | holdout_mexico_pacific | mlp_bn_do | original | 0.631 ± 0.068 | 0.636 | 0.989 | 0.890 ± 0.005 | 0.917 | 0.749 |
| la_paz | holdout_mexico_pacific | mlp_bn_do | mask@0.2 | 0.702 ± 0.016 | 0.704 | 0.995 | 0.909 ± 0.007 | 0.920 | 0.732 |
| la_paz | holdout_mexico_pacific | mlp_bn_do | relabel@0.2 | 0.728 ± 0.020 | 0.743 | 0.975 | 0.903 ± 0.010 | 0.916 | 0.724 |
| la_paz | pooled | logreg | original | 0.535 ± 0.027 | 0.535 | 1 | 0.923 ± 0.006 | 0.968 | 0.778 |
| la_paz | pooled | logreg | mask@0.2 | 0.622 ± 0.012 | 0.622 | 0.999 | 0.923 ± 0.006 | 0.953 | 0.790 |
| la_paz | pooled | logreg | relabel@0.2 | 0.660 ± 0.010 | 0.661 | 0.999 | 0.910 ± 0.011 | 0.936 | 0.770 |
| la_paz | pooled | mlp_bn_do | original | 0.637 ± 0.044 | 0.638 | 0.999 | 0.937 ± 0.003 | 0.966 | 0.768 |
| la_paz | pooled | mlp_bn_do | mask@0.2 | 0.715 ± 0.004 | 0.716 | 0.997 | 0.932 ± 0.005 | 0.950 | 0.737 |
| la_paz | pooled | mlp_bn_do | relabel@0.2 | 0.749 ± 0.005 | 0.752 | 0.995 | 0.914 ± 0.014 | 0.931 | 0.718 |
| puerto_san_carlos | holdout_mexico_pacific | logreg | original | 0.658 ± 0.018 | 0.691 | 0.933 | 0.870 ± 0.011 | 0.888 | 0.821 |
| puerto_san_carlos | holdout_mexico_pacific | logreg | mask@0.2 | 0.731 ± 0.008 | 0.795 | 0.901 | 0.847 ± 0.020 | 0.848 | 0.776 |
| puerto_san_carlos | holdout_mexico_pacific | logreg | relabel@0.2 | 0.724 ± 0.016 | 0.771 | 0.923 | 0.859 ± 0.015 | 0.863 | 0.807 |
| puerto_san_carlos | holdout_mexico_pacific | mlp_bn_do | original | 0.687 ± 0.035 | 0.725 | 0.930 | 0.890 ± 0.005 | 0.917 | 0.811 |
| puerto_san_carlos | holdout_mexico_pacific | mlp_bn_do | mask@0.2 | 0.686 ± 0.020 | 0.717 | 0.941 | 0.909 ± 0.007 | 0.920 | 0.849 |
| puerto_san_carlos | holdout_mexico_pacific | mlp_bn_do | relabel@0.2 | 0.701 ± 0.031 | 0.736 | 0.937 | 0.903 ± 0.010 | 0.916 | 0.830 |
| puerto_san_carlos | pooled | logreg | original | 0.600 ± 0.009 | 0.609 | 0.978 | 0.923 ± 0.006 | 0.968 | 0.860 |
| puerto_san_carlos | pooled | logreg | mask@0.2 | 0.651 ± 0.009 | 0.665 | 0.968 | 0.923 ± 0.006 | 0.953 | 0.879 |
| puerto_san_carlos | pooled | logreg | relabel@0.2 | 0.656 ± 0.006 | 0.670 | 0.971 | 0.910 ± 0.011 | 0.936 | 0.886 |
| puerto_san_carlos | pooled | mlp_bn_do | original | 0.669 ± 0.015 | 0.683 | 0.969 | 0.937 ± 0.003 | 0.966 | 0.888 |
| puerto_san_carlos | pooled | mlp_bn_do | mask@0.2 | 0.693 ± 0.005 | 0.707 | 0.972 | 0.932 ± 0.005 | 0.950 | 0.888 |
| puerto_san_carlos | pooled | mlp_bn_do | relabel@0.2 | 0.695 ± 0.006 | 0.711 | 0.969 | 0.914 ± 0.014 | 0.931 | 0.885 | 

## C. Sensitivity to the NDVI threshold (mask variant; NOT used to choose the threshold)

| site | split | model | variant | canopy IoU | precision | recall | extent IoU, region chips | extent_recall | site_extent_iou |
|---|---|---|---|---|---|---|---|---|---|
| jamaica | holdout_jamaica | logreg | original | 0.424 ± 0.001 | 0.427 | 0.983 | 0.827 ± 0.004 | 0.922 | 0.828 |
| jamaica | holdout_jamaica | logreg | mask@0.2 | 0.460 ± 0.002 | 0.464 | 0.982 | 0.826 ± 0.004 | 0.905 | 0.828 |
| jamaica | holdout_jamaica | logreg | mask@0.3 | 0.489 ± 0.003 | 0.493 | 0.981 | 0.824 ± 0.004 | 0.890 | 0.800 |
| jamaica | holdout_jamaica | logreg | mask@0.4 | 0.573 ± 0.008 | 0.580 | 0.977 | 0.820 ± 0.004 | 0.873 | 0.659 |
| jamaica | holdout_jamaica | logreg | mask@0.5 | 0.659 ± 0.003 | 0.672 | 0.971 | 0.815 ± 0.003 | 0.853 | 0.552 |
| jamaica | holdout_jamaica | mlp_bn_do | original | 0.443 ± 0.010 | 0.447 | 0.977 | 0.815 ± 0.024 | 0.865 | 0.828 |
| jamaica | holdout_jamaica | mlp_bn_do | mask@0.2 | 0.494 ± 0.008 | 0.499 | 0.981 | 0.816 ± 0.012 | 0.861 | 0.791 |
| jamaica | holdout_jamaica | mlp_bn_do | mask@0.3 | 0.557 ± 0.038 | 0.566 | 0.973 | 0.806 ± 0.011 | 0.846 | 0.683 |
| jamaica | holdout_jamaica | mlp_bn_do | mask@0.4 | 0.614 ± 0.034 | 0.623 | 0.977 | 0.801 ± 0.010 | 0.839 | 0.607 |
| jamaica | holdout_jamaica | mlp_bn_do | mask@0.5 | 0.673 ± 0.017 | 0.689 | 0.969 | 0.791 ± 0.006 | 0.816 | 0.540 |
| jamaica | pooled | logreg | original | 0.428 ± 0.000 | 0.431 | 0.983 | 0.923 ± 0.006 | 0.968 | 0.838 |
| jamaica | pooled | logreg | mask@0.2 | 0.465 ± 0.002 | 0.469 | 0.983 | 0.923 ± 0.006 | 0.953 | 0.827 |
| jamaica | pooled | logreg | mask@0.3 | 0.492 ± 0.001 | 0.496 | 0.982 | 0.918 ± 0.009 | 0.944 | 0.802 |
| jamaica | pooled | logreg | mask@0.4 | 0.586 ± 0.006 | 0.594 | 0.978 | 0.913 ± 0.010 | 0.935 | 0.642 |
| jamaica | pooled | logreg | mask@0.5 | 0.657 ± 0.006 | 0.669 | 0.973 | 0.906 ± 0.014 | 0.923 | 0.554 |
| jamaica | pooled | mlp_bn_do | original | 0.436 ± 0.006 | 0.440 | 0.978 | 0.937 ± 0.003 | 0.966 | 0.853 |
| jamaica | pooled | mlp_bn_do | mask@0.2 | 0.489 ± 0.011 | 0.496 | 0.972 | 0.932 ± 0.005 | 0.950 | 0.797 |
| jamaica | pooled | mlp_bn_do | mask@0.3 | 0.561 ± 0.039 | 0.571 | 0.972 | 0.926 ± 0.011 | 0.940 | 0.679 |
| jamaica | pooled | mlp_bn_do | mask@0.4 | 0.617 ± 0.014 | 0.630 | 0.967 | 0.918 ± 0.009 | 0.931 | 0.601 |
| jamaica | pooled | mlp_bn_do | mask@0.5 | 0.673 ± 0.007 | 0.694 | 0.956 | 0.906 ± 0.017 | 0.917 | 0.536 |
| la_paz | holdout_mexico_pacific | logreg | original | 0.655 ± 0.032 | 0.657 | 0.997 | 0.870 ± 0.011 | 0.888 | 0.759 |
| la_paz | holdout_mexico_pacific | logreg | mask@0.2 | 0.754 ± 0.032 | 0.760 | 0.989 | 0.847 ± 0.020 | 0.848 | 0.719 |
| la_paz | holdout_mexico_pacific | logreg | mask@0.3 | 0.776 ± 0.023 | 0.786 | 0.985 | 0.843 ± 0.017 | 0.844 | 0.707 |
| la_paz | holdout_mexico_pacific | logreg | mask@0.4 | 0.789 ± 0.019 | 0.800 | 0.983 | 0.842 ± 0.014 | 0.843 | 0.700 |
| la_paz | holdout_mexico_pacific | logreg | mask@0.5 | 0.804 ± 0.010 | 0.828 | 0.967 | 0.834 ± 0.014 | 0.835 | 0.680 |
| la_paz | holdout_mexico_pacific | mlp_bn_do | original | 0.655 ± 0.041 | 0.660 | 0.990 | 0.890 ± 0.005 | 0.917 | 0.749 |
| la_paz | holdout_mexico_pacific | mlp_bn_do | mask@0.2 | 0.705 ± 0.016 | 0.707 | 0.996 | 0.909 ± 0.007 | 0.920 | 0.732 |
| la_paz | holdout_mexico_pacific | mlp_bn_do | mask@0.3 | 0.764 ± 0.024 | 0.770 | 0.990 | 0.894 ± 0.006 | 0.899 | 0.712 |
| la_paz | holdout_mexico_pacific | mlp_bn_do | mask@0.4 | 0.812 ± 0.012 | 0.850 | 0.950 | 0.872 ± 0.013 | 0.874 | 0.651 |
| la_paz | holdout_mexico_pacific | mlp_bn_do | mask@0.5 | 0.808 ± 0.007 | 0.865 | 0.927 | 0.856 ± 0.013 | 0.857 | 0.641 |
| la_paz | pooled | logreg | original | 0.605 ± 0.017 | 0.605 | 1 | 0.923 ± 0.006 | 0.968 | 0.778 |
| la_paz | pooled | logreg | mask@0.2 | 0.636 ± 0.007 | 0.636 | 1 | 0.923 ± 0.006 | 0.953 | 0.790 |
| la_paz | pooled | logreg | mask@0.3 | 0.662 ± 0.007 | 0.662 | 1 | 0.918 ± 0.009 | 0.944 | 0.774 |
| la_paz | pooled | logreg | mask@0.4 | 0.698 ± 0.009 | 0.698 | 1 | 0.913 ± 0.010 | 0.935 | 0.758 |
| la_paz | pooled | logreg | mask@0.5 | 0.739 ± 0.007 | 0.739 | 1 | 0.906 ± 0.014 | 0.923 | 0.741 |
| la_paz | pooled | mlp_bn_do | original | 0.659 ± 0.023 | 0.659 | 0.999 | 0.937 ± 0.003 | 0.966 | 0.768 |
| la_paz | pooled | mlp_bn_do | mask@0.2 | 0.716 ± 0.004 | 0.717 | 0.997 | 0.932 ± 0.005 | 0.950 | 0.737 |
| la_paz | pooled | mlp_bn_do | mask@0.3 | 0.751 ± 0.006 | 0.755 | 0.994 | 0.926 ± 0.011 | 0.940 | 0.718 |
| la_paz | pooled | mlp_bn_do | mask@0.4 | 0.790 ± 0.010 | 0.796 | 0.990 | 0.918 ± 0.009 | 0.931 | 0.698 |
| la_paz | pooled | mlp_bn_do | mask@0.5 | 0.806 ± 0.012 | 0.816 | 0.984 | 0.906 ± 0.017 | 0.917 | 0.687 |
| puerto_san_carlos | holdout_mexico_pacific | logreg | original | 0.680 ± 0.014 | 0.706 | 0.949 | 0.870 ± 0.011 | 0.888 | 0.821 |
| puerto_san_carlos | holdout_mexico_pacific | logreg | mask@0.2 | 0.743 ± 0.008 | 0.796 | 0.918 | 0.847 ± 0.020 | 0.848 | 0.776 |
| puerto_san_carlos | holdout_mexico_pacific | logreg | mask@0.3 | 0.750 ± 0.007 | 0.802 | 0.921 | 0.843 ± 0.017 | 0.844 | 0.777 |
| puerto_san_carlos | holdout_mexico_pacific | logreg | mask@0.4 | 0.762 ± 0.005 | 0.817 | 0.919 | 0.842 ± 0.014 | 0.843 | 0.762 |
| puerto_san_carlos | holdout_mexico_pacific | logreg | mask@0.5 | 0.772 ± 0.007 | 0.830 | 0.918 | 0.834 ± 0.014 | 0.835 | 0.750 |
| puerto_san_carlos | holdout_mexico_pacific | mlp_bn_do | original | 0.706 ± 0.028 | 0.736 | 0.947 | 0.890 ± 0.005 | 0.917 | 0.811 |
| puerto_san_carlos | holdout_mexico_pacific | mlp_bn_do | mask@0.2 | 0.701 ± 0.014 | 0.725 | 0.956 | 0.909 ± 0.007 | 0.920 | 0.849 |
| puerto_san_carlos | holdout_mexico_pacific | mlp_bn_do | mask@0.3 | 0.734 ± 0.004 | 0.769 | 0.942 | 0.894 ± 0.006 | 0.899 | 0.808 |
| puerto_san_carlos | holdout_mexico_pacific | mlp_bn_do | mask@0.4 | 0.757 ± 0.001 | 0.813 | 0.917 | 0.872 ± 0.013 | 0.874 | 0.762 |
| puerto_san_carlos | holdout_mexico_pacific | mlp_bn_do | mask@0.5 | 0.766 ± 0.009 | 0.835 | 0.903 | 0.856 ± 0.013 | 0.857 | 0.734 |
| puerto_san_carlos | pooled | logreg | original | 0.653 ± 0.006 | 0.659 | 0.986 | 0.923 ± 0.006 | 0.968 | 0.860 |
| puerto_san_carlos | pooled | logreg | mask@0.2 | 0.675 ± 0.003 | 0.684 | 0.982 | 0.923 ± 0.006 | 0.953 | 0.879 |
| puerto_san_carlos | pooled | logreg | mask@0.3 | 0.686 ± 0.002 | 0.698 | 0.977 | 0.918 ± 0.009 | 0.944 | 0.875 |
| puerto_san_carlos | pooled | logreg | mask@0.4 | 0.711 ± 0.007 | 0.727 | 0.969 | 0.913 ± 0.010 | 0.935 | 0.859 |
| puerto_san_carlos | pooled | logreg | mask@0.5 | 0.739 ± 0.007 | 0.761 | 0.961 | 0.906 ± 0.014 | 0.923 | 0.834 |
| puerto_san_carlos | pooled | mlp_bn_do | original | 0.687 ± 0.014 | 0.697 | 0.979 | 0.937 ± 0.003 | 0.966 | 0.888 |
| puerto_san_carlos | pooled | mlp_bn_do | mask@0.2 | 0.707 ± 0.006 | 0.717 | 0.981 | 0.932 ± 0.005 | 0.950 | 0.888 |
| puerto_san_carlos | pooled | mlp_bn_do | mask@0.3 | 0.723 ± 0.001 | 0.736 | 0.976 | 0.926 ± 0.011 | 0.940 | 0.877 |
| puerto_san_carlos | pooled | mlp_bn_do | mask@0.4 | 0.745 ± 0.009 | 0.763 | 0.970 | 0.918 ± 0.009 | 0.931 | 0.849 |
| puerto_san_carlos | pooled | mlp_bn_do | mask@0.5 | 0.763 ± 0.014 | 0.791 | 0.957 | 0.906 ± 0.017 | 0.917 | 0.814 | 

## D. Water against drone water (no_intertidal mask, fraction 0.5)

| site | split | model | variant | water IoU | recall |
|---|---|---|---|---|---|
| jamaica | holdout_jamaica | logreg | mask@0.2 | 0.541 ± 0.010 | 0.542 |
| jamaica | holdout_jamaica | logreg | original | 0.513 ± 0.006 | 0.513 |
| jamaica | holdout_jamaica | logreg | relabel@0.2 | 0.657 ± 0.003 | 0.659 |
| jamaica | holdout_jamaica | mlp_bn_do | mask@0.2 | 0.572 ± 0.017 | 0.573 |
| jamaica | holdout_jamaica | mlp_bn_do | original | 0.546 ± 0.015 | 0.546 |
| jamaica | holdout_jamaica | mlp_bn_do | relabel@0.2 | 0.632 ± 0.025 | 0.690 |
| jamaica | pooled | logreg | mask@0.2 | 0.472 ± 0.010 | 0.473 |
| jamaica | pooled | logreg | original | 0.471 ± 0.006 | 0.472 |
| jamaica | pooled | logreg | relabel@0.2 | 0.604 ± 0.017 | 0.605 |
| jamaica | pooled | mlp_bn_do | mask@0.2 | 0.512 ± 0.052 | 0.517 |
| jamaica | pooled | mlp_bn_do | original | 0.485 ± 0.007 | 0.485 |
| jamaica | pooled | mlp_bn_do | relabel@0.2 | 0.544 ± 0.036 | 0.626 |
| la_paz | holdout_mexico_pacific | logreg | mask@0.2 | 0.042 ± 0.022 | 0.042 |
| la_paz | holdout_mexico_pacific | logreg | original | 0.031 ± 0.005 | 0.031 |
| la_paz | holdout_mexico_pacific | logreg | relabel@0.2 | 0.014 ± 0.005 | 0.014 |
| la_paz | holdout_mexico_pacific | mlp_bn_do | mask@0.2 | 0.107 ± 0.049 | 0.114 |
| la_paz | holdout_mexico_pacific | mlp_bn_do | original | 0.070 ± 0.030 | 0.075 |
| la_paz | holdout_mexico_pacific | mlp_bn_do | relabel@0.2 | 0.110 ± 0.101 | 0.117 |
| la_paz | pooled | logreg | mask@0.2 | 0.000 ± 0.000 | 0.000 |
| la_paz | pooled | logreg | original | 0.000 ± 0.000 | 0.000 |
| la_paz | pooled | logreg | relabel@0.2 | 0.000 ± 0.000 | 0.000 |
| la_paz | pooled | mlp_bn_do | mask@0.2 | 0.000 ± 0.000 | 0.000 |
| la_paz | pooled | mlp_bn_do | original | 0.000 ± 0.000 | 0.000 |
| la_paz | pooled | mlp_bn_do | relabel@0.2 | 0.011 ± 0.010 | 0.011 |
| puerto_san_carlos | holdout_mexico_pacific | logreg | mask@0.2 | 0.833 ± 0.005 | 0.834 |
| puerto_san_carlos | holdout_mexico_pacific | logreg | original | 0.826 ± 0.003 | 0.827 |
| puerto_san_carlos | holdout_mexico_pacific | logreg | relabel@0.2 | 0.792 ± 0.015 | 0.792 |
| puerto_san_carlos | holdout_mexico_pacific | mlp_bn_do | mask@0.2 | 0.840 ± 0.031 | 0.845 |
| puerto_san_carlos | holdout_mexico_pacific | mlp_bn_do | original | 0.844 ± 0.012 | 0.858 |
| puerto_san_carlos | holdout_mexico_pacific | mlp_bn_do | relabel@0.2 | 0.805 ± 0.098 | 0.809 |
| puerto_san_carlos | pooled | logreg | mask@0.2 | 0.710 ± 0.015 | 0.710 |
| puerto_san_carlos | pooled | logreg | original | 0.696 ± 0.010 | 0.696 |
| puerto_san_carlos | pooled | logreg | relabel@0.2 | 0.753 ± 0.015 | 0.753 |
| puerto_san_carlos | pooled | mlp_bn_do | mask@0.2 | 0.473 ± 0.071 | 0.473 |
| puerto_san_carlos | pooled | mlp_bn_do | original | 0.516 ± 0.093 | 0.516 |
| puerto_san_carlos | pooled | mlp_bn_do | relabel@0.2 | 0.622 ± 0.112 | 0.623 | 

## E. Share of label-mangrove training pixels failing the NDVI test, per region

| region | label_mangrove_px | no_ndvi | median_ndvi | fail@0.2 | fail@0.3 | fail@0.4 | fail@0.5 |
|---|---|---|---|---|---|---|---|
| everglades | 17487 | 0.000 | 0.813 | 0.026 | 0.049 | 0.081 | 0.113 |
| jamaica | 6273 | 0.000 | 0.798 | 0.072 | 0.100 | 0.132 | 0.171 |
| mahakam | 12661 | 0.000 | 0.739 | 0.118 | 0.154 | 0.196 | 0.240 |
| matang | 14446 | 0.000 | 0.840 | 0.016 | 0.027 | 0.045 | 0.069 |
| mekong | 12274 | 0.000 | 0.561 | 0.164 | 0.244 | 0.338 | 0.432 |
| mexico_pacific | 6007 | 0.000 | 0.727 | 0.052 | 0.086 | 0.133 | 0.187 |
| niger_delta | 22584 | 0.000 | 0.506 | 0.052 | 0.101 | 0.222 | 0.480 |
| papua | 14410 | 0.000 | 0.804 | 0.008 | 0.012 | 0.016 | 0.023 |
| para | 14929 | 0.000 | 0.807 | 0.030 | 0.035 | 0.043 | 0.055 |
| rufiji | 14374 | 0.000 | 0.794 | 0.023 | 0.035 | 0.057 | 0.087 |
| sundarbans | 19983 | 0.000 | 0.695 | 0.039 | 0.051 | 0.070 | 0.107 | 

## F. Mangrove fraction-cover MAE and bias (stable mask)

| site | split | model | variant | mae_prob | bias_prob |
|---|---|---|---|---|---|
| jamaica | holdout_jamaica | logreg | mask@0.2 | 0.320 | 0.307 |
| jamaica | holdout_jamaica | logreg | original | 0.394 | 0.381 |
| jamaica | holdout_jamaica | logreg | relabel@0.2 | 0.168 | 0.150 |
| jamaica | holdout_jamaica | mlp_bn_do | mask@0.2 | 0.290 | 0.275 |
| jamaica | holdout_jamaica | mlp_bn_do | original | 0.364 | 0.344 |
| jamaica | holdout_jamaica | mlp_bn_do | relabel@0.2 | 0.153 | 0.129 |
| jamaica | pooled | logreg | mask@0.2 | 0.309 | 0.296 |
| jamaica | pooled | logreg | original | 0.387 | 0.372 |
| jamaica | pooled | logreg | relabel@0.2 | 0.176 | 0.158 |
| jamaica | pooled | mlp_bn_do | mask@0.2 | 0.289 | 0.266 |
| jamaica | pooled | mlp_bn_do | original | 0.375 | 0.358 |
| jamaica | pooled | mlp_bn_do | relabel@0.2 | 0.165 | 0.137 |
| la_paz | holdout_mexico_pacific | logreg | mask@0.2 | 0.140 | 0.097 |
| la_paz | holdout_mexico_pacific | logreg | original | 0.219 | 0.195 |
| la_paz | holdout_mexico_pacific | logreg | relabel@0.2 | 0.137 | 0.117 |
| la_paz | holdout_mexico_pacific | mlp_bn_do | mask@0.2 | 0.168 | 0.142 |
| la_paz | holdout_mexico_pacific | mlp_bn_do | original | 0.205 | 0.172 |
| la_paz | holdout_mexico_pacific | mlp_bn_do | relabel@0.2 | 0.140 | 0.072 |
| la_paz | pooled | logreg | mask@0.2 | 0.250 | 0.249 |
| la_paz | pooled | logreg | original | 0.303 | 0.301 |
| la_paz | pooled | logreg | relabel@0.2 | 0.216 | 0.215 |
| la_paz | pooled | mlp_bn_do | mask@0.2 | 0.171 | 0.165 |
| la_paz | pooled | mlp_bn_do | original | 0.225 | 0.222 |
| la_paz | pooled | mlp_bn_do | relabel@0.2 | 0.144 | 0.136 |
| puerto_san_carlos | holdout_mexico_pacific | logreg | mask@0.2 | 0.107 | 0.023 |
| puerto_san_carlos | holdout_mexico_pacific | logreg | original | 0.140 | 0.078 |
| puerto_san_carlos | holdout_mexico_pacific | logreg | relabel@0.2 | 0.108 | 0.045 |
| puerto_san_carlos | holdout_mexico_pacific | mlp_bn_do | mask@0.2 | 0.121 | 0.075 |
| puerto_san_carlos | holdout_mexico_pacific | mlp_bn_do | original | 0.129 | 0.077 |
| puerto_san_carlos | holdout_mexico_pacific | mlp_bn_do | relabel@0.2 | 0.110 | 0.053 |
| puerto_san_carlos | pooled | logreg | mask@0.2 | 0.147 | 0.128 |
| puerto_san_carlos | pooled | logreg | original | 0.178 | 0.162 |
| puerto_san_carlos | pooled | logreg | relabel@0.2 | 0.144 | 0.126 |
| puerto_san_carlos | pooled | mlp_bn_do | mask@0.2 | 0.128 | 0.111 |
| puerto_san_carlos | pooled | mlp_bn_do | original | 0.150 | 0.131 |
| puerto_san_carlos | pooled | mlp_bn_do | relabel@0.2 | 0.125 | 0.106 | 

