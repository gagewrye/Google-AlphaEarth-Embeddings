## IoU by fraction threshold (argmax map, primary masks, flight-year embedding; mean ± sd over seeds 0-2)

| site | target | split | model | 0.3 | 0.5 | 0.7 | n_pos (0.3 / 0.5 / 0.7) | n |
|---|---|---|---|---|---|---|---|---|
| jamaica | building | holdout_jamaica | knn | 0.118 ± 0.016 | 0.075 ± 0.024 | 0.056 ± 0.020 | 82 / 34 / 19 | 20249 |
| jamaica | building | holdout_jamaica | logreg | 0.102 ± 0.010 | 0.039 ± 0.006 | 0.027 ± 0.004 | 82 / 34 / 19 | 20249 |
| jamaica | building | holdout_jamaica | mlp | 0.096 ± 0.065 | 0.067 ± 0.043 | 0.061 ± 0.035 | 82 / 34 / 19 | 20249 |
| jamaica | building | none | labels_2020 | 0.079 | 0.035 | 0.020 | 82 / 34 / 19 | 16042 |
| jamaica | building | pooled | knn | 0.076 ± 0.015 | 0.031 ± 0.006 | 0.019 ± 0.004 | 82 / 34 / 19 | 20249 |
| jamaica | building | pooled | logreg | 0.117 ± 0.012 | 0.046 ± 0.006 | 0.029 ± 0.004 | 82 / 34 / 19 | 20249 |
| jamaica | building | pooled | mlp | 0.087 ± 0.014 | 0.037 ± 0.007 | 0.023 ± 0.004 | 82 / 34 / 19 | 20249 |
| jamaica | impervious | holdout_jamaica | knn | 0.134 ± 0.043 | 0.058 ± 0.007 | 0.049 ± 0.011 | 533 / 258 / 111 | 20249 |
| jamaica | impervious | holdout_jamaica | logreg | 0.220 ± 0.044 | 0.106 ± 0.018 | 0.061 ± 0.008 | 533 / 258 / 111 | 20249 |
| jamaica | impervious | holdout_jamaica | mlp | 0.128 ± 0.153 | 0.061 ± 0.058 | 0.038 ± 0.018 | 533 / 258 / 111 | 20249 |
| jamaica | impervious | none | labels_2020 | 0.290 | 0.130 | 0.055 | 457 / 203 / 82 | 16042 |
| jamaica | impervious | pooled | knn | 0.288 ± 0.028 | 0.118 ± 0.020 | 0.050 ± 0.009 | 533 / 258 / 111 | 20249 |
| jamaica | impervious | pooled | logreg | 0.260 ± 0.031 | 0.128 ± 0.008 | 0.064 ± 0.005 | 533 / 258 / 111 | 20249 |
| jamaica | impervious | pooled | mlp | 0.282 ± 0.013 | 0.143 ± 0.042 | 0.067 ± 0.028 | 533 / 258 / 111 | 20249 |
| jamaica | mangrove | holdout_jamaica | knn | 0.462 ± 0.004 | 0.413 ± 0.003 | 0.366 ± 0.002 | 6731 / 5997 / 5304 | 19137 |
| jamaica | mangrove | holdout_jamaica | logreg | 0.475 ± 0.001 | 0.425 ± 0.001 | 0.377 ± 0.001 | 6731 / 5997 / 5304 | 19137 |
| jamaica | mangrove | holdout_jamaica | mlp | 0.487 ± 0.025 | 0.437 ± 0.022 | 0.387 ± 0.019 | 6731 / 5997 / 5304 | 19137 |
| jamaica | mangrove | none | labels_2020 | 0.452 | 0.411 | 0.368 | 4526 / 4040 / 3571 | 15171 |
| jamaica | mangrove | pooled | knn | 0.481 ± 0.004 | 0.432 ± 0.004 | 0.385 ± 0.005 | 6731 / 5997 / 5304 | 19137 |
| jamaica | mangrove | pooled | logreg | 0.479 ± 0.001 | 0.428 ± 0.001 | 0.380 ± 0.001 | 6731 / 5997 / 5304 | 19137 |
| jamaica | mangrove | pooled | mlp | 0.474 ± 0.006 | 0.426 ± 0.007 | 0.379 ± 0.006 | 6731 / 5997 / 5304 | 19137 |
| jamaica | road | holdout_jamaica | knn | 0.101 ± 0.038 | 0.019 ± 0.007 | 0.006 ± 0.005 | 444 / 216 / 87 | 20249 |
| jamaica | road | holdout_jamaica | logreg | 0.167 ± 0.030 | 0.076 ± 0.007 | 0.033 ± 0.003 | 444 / 216 / 87 | 20249 |
| jamaica | road | holdout_jamaica | mlp | 0.088 ± 0.123 | 0.031 ± 0.048 | 0.008 ± 0.013 | 444 / 216 / 87 | 20249 |
| jamaica | road | none | labels_2020 | 0.222 | 0.093 | 0.030 | 368 / 161 / 58 | 16042 |
| jamaica | road | pooled | knn | 0.227 ± 0.032 | 0.087 ± 0.024 | 0.028 ± 0.012 | 444 / 216 / 87 | 20249 |
| jamaica | road | pooled | logreg | 0.183 ± 0.029 | 0.087 ± 0.005 | 0.032 ± 0.002 | 444 / 216 / 87 | 20249 |
| jamaica | road | pooled | mlp | 0.221 ± 0.023 | 0.106 ± 0.046 | 0.039 ± 0.029 | 444 / 216 / 87 | 20249 |
| jamaica | water | holdout_jamaica | knn | 0.362 ± 0.081 | 0.396 ± 0.089 | 0.432 ± 0.096 | 3978 / 3630 / 3318 | 16528 |
| jamaica | water | holdout_jamaica | logreg | 0.479 ± 0.006 | 0.525 ± 0.007 | 0.573 ± 0.008 | 3978 / 3630 / 3318 | 16528 |
| jamaica | water | holdout_jamaica | mlp | 0.486 ± 0.004 | 0.532 ± 0.005 | 0.581 ± 0.005 | 3978 / 3630 / 3318 | 16528 |
| jamaica | water | none | labels_2020 | 0.626 | 0.679 | 0.729 | 3238 / 2967 / 2748 | 13138 |
| jamaica | water | pooled | knn | 0.420 ± 0.028 | 0.461 ± 0.031 | 0.503 ± 0.034 | 3978 / 3630 / 3318 | 16528 |
| jamaica | water | pooled | logreg | 0.453 ± 0.002 | 0.496 ± 0.002 | 0.542 ± 0.002 | 3978 / 3630 / 3318 | 16528 |
| jamaica | water | pooled | mlp | 0.382 ± 0.096 | 0.418 ± 0.105 | 0.457 ± 0.116 | 3978 / 3630 / 3318 | 16528 |
| la_paz | building | holdout_mexico_pacific | knn | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0 / 0 / 0 | 3880 |
| la_paz | building | holdout_mexico_pacific | logreg | nan | nan | nan | 0 / 0 / 0 | 3880 |
| la_paz | building | holdout_mexico_pacific | mlp | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0 / 0 / 0 | 3880 |
| la_paz | building | none | labels_2018 | nan | nan | nan | 0 / 0 / 0 | 3335 |
| la_paz | building | none | labels_2020 | nan | nan | nan | 0 / 0 / 0 | 3320 |
| la_paz | building | pooled | knn | nan | nan | nan | 0 / 0 / 0 | 3880 |
| la_paz | building | pooled | logreg | nan | nan | nan | 0 / 0 / 0 | 3880 |
| la_paz | building | pooled | mlp | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0 / 0 / 0 | 3880 |
| la_paz | impervious | holdout_mexico_pacific | knn | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0 / 0 / 0 | 3880 |
| la_paz | impervious | holdout_mexico_pacific | logreg | nan | nan | nan | 0 / 0 / 0 | 3880 |
| la_paz | impervious | holdout_mexico_pacific | mlp | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0 / 0 / 0 | 3880 |
| la_paz | impervious | none | labels_2018 | nan | nan | nan | 0 / 0 / 0 | 3335 |
| la_paz | impervious | none | labels_2020 | nan | nan | nan | 0 / 0 / 0 | 3320 |
| la_paz | impervious | pooled | knn | nan | nan | nan | 0 / 0 / 0 | 3880 |
| la_paz | impervious | pooled | logreg | nan | nan | nan | 0 / 0 / 0 | 3880 |
| la_paz | impervious | pooled | mlp | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0 / 0 / 0 | 3880 |
| la_paz | mangrove | holdout_mexico_pacific | knn | 0.649 ± 0.040 | 0.591 ± 0.037 | 0.535 ± 0.034 | 1751 / 1586 / 1433 | 3450 |
| la_paz | mangrove | holdout_mexico_pacific | logreg | 0.732 ± 0.009 | 0.674 ± 0.013 | 0.610 ± 0.014 | 1751 / 1586 / 1433 | 3450 |
| la_paz | mangrove | holdout_mexico_pacific | mlp | 0.695 ± 0.050 | 0.639 ± 0.053 | 0.585 ± 0.052 | 1751 / 1586 / 1433 | 3450 |
| la_paz | mangrove | none | labels_2018 | 0.648 | 0.597 | 0.551 | 1396 / 1279 / 1178 | 2924 |
| la_paz | mangrove | none | labels_2020 | 0.666 | 0.616 | 0.571 | 1399 / 1283 / 1187 | 2906 |
| la_paz | mangrove | pooled | knn | 0.686 ± 0.020 | 0.624 ± 0.018 | 0.564 ± 0.017 | 1751 / 1586 / 1433 | 3450 |
| la_paz | mangrove | pooled | logreg | 0.678 ± 0.007 | 0.614 ± 0.006 | 0.555 ± 0.006 | 1751 / 1586 / 1433 | 3450 |
| la_paz | mangrove | pooled | mlp | 0.735 ± 0.012 | 0.673 ± 0.010 | 0.612 ± 0.012 | 1751 / 1586 / 1433 | 3450 |
| la_paz | road | holdout_mexico_pacific | knn | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0 / 0 / 0 | 3880 |
| la_paz | road | holdout_mexico_pacific | logreg | nan | nan | nan | 0 / 0 / 0 | 3880 |
| la_paz | road | holdout_mexico_pacific | mlp | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0 / 0 / 0 | 3880 |
| la_paz | road | none | labels_2018 | nan | nan | nan | 0 / 0 / 0 | 3335 |
| la_paz | road | none | labels_2020 | nan | nan | nan | 0 / 0 / 0 | 3320 |
| la_paz | road | pooled | knn | nan | nan | nan | 0 / 0 / 0 | 3880 |
| la_paz | road | pooled | logreg | nan | nan | nan | 0 / 0 / 0 | 3880 |
| la_paz | road | pooled | mlp | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0 / 0 / 0 | 3880 |
| la_paz | water | holdout_mexico_pacific | knn | 0.004 ± 0.006 | 0.005 ± 0.009 | 0.008 ± 0.014 | 179 / 120 / 83 | 2730 |
| la_paz | water | holdout_mexico_pacific | logreg | 0.017 ± 0.006 | 0.025 ± 0.008 | 0.036 ± 0.012 | 179 / 120 / 83 | 2730 |
| la_paz | water | holdout_mexico_pacific | mlp | 0.034 ± 0.029 | 0.050 ± 0.043 | 0.068 ± 0.059 | 179 / 120 / 83 | 2730 |
| la_paz | water | none | labels_2018 | 0.000 | 0.000 | 0.000 | 117 / 74 / 46 | 2382 |
| la_paz | water | none | labels_2020 | 0.000 | 0.000 | 0.000 | 106 / 64 / 39 | 2369 |
| la_paz | water | pooled | knn | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 179 / 120 / 83 | 2730 |
| la_paz | water | pooled | logreg | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 179 / 120 / 83 | 2730 |
| la_paz | water | pooled | mlp | 0.006 ± 0.010 | 0.008 ± 0.014 | 0.012 ± 0.021 | 179 / 120 / 83 | 2730 |
| puerto_san_carlos | building | holdout_mexico_pacific | knn | 0.100 ± 0.011 | 0.051 ± 0.006 | 0.023 ± 0.004 | 161 / 82 / 38 | 6305 |
| puerto_san_carlos | building | holdout_mexico_pacific | logreg | 0.151 ± 0.007 | 0.084 ± 0.004 | 0.039 ± 0.002 | 161 / 82 / 38 | 6305 |
| puerto_san_carlos | building | holdout_mexico_pacific | mlp | 0.135 ± 0.041 | 0.073 ± 0.026 | 0.035 ± 0.012 | 161 / 82 / 38 | 6305 |
| puerto_san_carlos | building | none | labels_2018 | 0.280 | 0.160 | 0.086 | 160 / 82 / 38 | 5722 |
| puerto_san_carlos | building | none | labels_2020 | 0.282 | 0.161 | 0.087 | 160 / 82 / 38 | 5639 |
| puerto_san_carlos | building | pooled | knn | 0.223 ± 0.022 | 0.131 ± 0.019 | 0.062 ± 0.009 | 161 / 82 / 38 | 6305 |
| puerto_san_carlos | building | pooled | logreg | 0.238 ± 0.009 | 0.146 ± 0.006 | 0.072 ± 0.003 | 161 / 82 / 38 | 6305 |
| puerto_san_carlos | building | pooled | mlp | 0.227 ± 0.017 | 0.135 ± 0.016 | 0.064 ± 0.006 | 161 / 82 / 38 | 6305 |
| puerto_san_carlos | impervious | holdout_mexico_pacific | knn | 0.299 ± 0.017 | 0.200 ± 0.009 | 0.112 ± 0.006 | 859 / 526 / 290 | 6305 |
| puerto_san_carlos | impervious | holdout_mexico_pacific | logreg | 0.304 ± 0.005 | 0.238 ± 0.004 | 0.140 ± 0.004 | 859 / 526 / 290 | 6305 |
| puerto_san_carlos | impervious | holdout_mexico_pacific | mlp | 0.286 ± 0.022 | 0.203 ± 0.008 | 0.115 ± 0.008 | 859 / 526 / 290 | 6305 |
| puerto_san_carlos | impervious | none | labels_2018 | 0.203 | 0.160 | 0.120 | 810 / 494 / 276 | 5722 |
| puerto_san_carlos | impervious | none | labels_2020 | 0.204 | 0.162 | 0.121 | 807 / 491 / 276 | 5639 |
| puerto_san_carlos | impervious | pooled | knn | 0.220 ± 0.017 | 0.182 ± 0.009 | 0.117 ± 0.011 | 859 / 526 / 290 | 6305 |
| puerto_san_carlos | impervious | pooled | logreg | 0.201 ± 0.005 | 0.163 ± 0.006 | 0.103 ± 0.002 | 859 / 526 / 290 | 6305 |
| puerto_san_carlos | impervious | pooled | mlp | 0.222 ± 0.018 | 0.180 ± 0.019 | 0.115 ± 0.026 | 859 / 526 / 290 | 6305 |
| puerto_san_carlos | mangrove | holdout_mexico_pacific | knn | 0.700 ± 0.018 | 0.665 ± 0.021 | 0.618 ± 0.021 | 2121 / 1973 / 1808 | 5943 |
| puerto_san_carlos | mangrove | holdout_mexico_pacific | logreg | 0.730 ± 0.008 | 0.695 ± 0.011 | 0.649 ± 0.013 | 2121 / 1973 / 1808 | 5943 |
| puerto_san_carlos | mangrove | holdout_mexico_pacific | mlp | 0.708 ± 0.036 | 0.679 ± 0.041 | 0.638 ± 0.045 | 2121 / 1973 / 1808 | 5943 |
| puerto_san_carlos | mangrove | none | labels_2018 | 0.738 | 0.698 | 0.647 | 1936 / 1809 / 1667 | 5445 |
| puerto_san_carlos | mangrove | none | labels_2020 | 0.728 | 0.689 | 0.641 | 1858 / 1741 / 1604 | 5361 |
| puerto_san_carlos | mangrove | pooled | knn | 0.699 ± 0.017 | 0.661 ± 0.015 | 0.612 ± 0.014 | 2121 / 1973 / 1808 | 5943 |
| puerto_san_carlos | mangrove | pooled | logreg | 0.702 ± 0.001 | 0.660 ± 0.001 | 0.610 ± 0.000 | 2121 / 1973 / 1808 | 5943 |
| puerto_san_carlos | mangrove | pooled | mlp | 0.730 ± 0.002 | 0.692 ± 0.005 | 0.641 ± 0.005 | 2121 / 1973 / 1808 | 5943 |
| puerto_san_carlos | road | holdout_mexico_pacific | knn | 0.216 ± 0.019 | 0.140 ± 0.013 | 0.080 ± 0.007 | 693 / 417 / 235 | 6305 |
| puerto_san_carlos | road | holdout_mexico_pacific | logreg | 0.211 ± 0.007 | 0.154 ± 0.005 | 0.094 ± 0.005 | 693 / 417 / 235 | 6305 |
| puerto_san_carlos | road | holdout_mexico_pacific | mlp | 0.197 ± 0.028 | 0.129 ± 0.015 | 0.072 ± 0.010 | 693 / 417 / 235 | 6305 |
| puerto_san_carlos | road | none | labels_2018 | 0.088 | 0.063 | 0.047 | 646 / 385 / 221 | 5722 |
| puerto_san_carlos | road | none | labels_2020 | 0.089 | 0.064 | 0.047 | 643 / 382 / 221 | 5639 |
| puerto_san_carlos | road | pooled | knn | 0.122 ± 0.019 | 0.085 ± 0.014 | 0.059 ± 0.006 | 693 / 417 / 235 | 6305 |
| puerto_san_carlos | road | pooled | logreg | 0.104 ± 0.006 | 0.069 ± 0.007 | 0.046 ± 0.001 | 693 / 417 / 235 | 6305 |
| puerto_san_carlos | road | pooled | mlp | 0.126 ± 0.018 | 0.087 ± 0.019 | 0.055 ± 0.019 | 693 / 417 / 235 | 6305 |
| puerto_san_carlos | water | holdout_mexico_pacific | knn | 0.474 ± 0.155 | 0.492 ± 0.162 | 0.504 ± 0.166 | 1224 / 1178 / 1149 | 5642 |
| puerto_san_carlos | water | holdout_mexico_pacific | logreg | 0.795 ± 0.007 | 0.826 ± 0.007 | 0.844 ± 0.007 | 1224 / 1178 / 1149 | 5642 |
| puerto_san_carlos | water | holdout_mexico_pacific | mlp | 0.673 ± 0.204 | 0.699 ± 0.212 | 0.716 ± 0.217 | 1224 / 1178 / 1149 | 5642 |
| puerto_san_carlos | water | none | labels_2018 | 0.848 | 0.877 | 0.892 | 1076 / 1040 / 1020 | 5129 |
| puerto_san_carlos | water | none | labels_2020 | 0.848 | 0.874 | 0.887 | 1093 / 1061 / 1043 | 5060 |
| puerto_san_carlos | water | pooled | knn | 0.489 ± 0.178 | 0.508 ± 0.184 | 0.521 ± 0.189 | 1224 / 1178 / 1149 | 5642 |
| puerto_san_carlos | water | pooled | logreg | 0.670 ± 0.020 | 0.696 ± 0.021 | 0.714 ± 0.021 | 1224 / 1178 / 1149 | 5642 |
| puerto_san_carlos | water | pooled | mlp | 0.432 ± 0.125 | 0.448 ± 0.130 | 0.459 ± 0.134 | 1224 / 1178 / 1149 | 5642 | 

## Mangrove: masks, decisions and embedding year (logreg; IoU at 0.3 / 0.5 / 0.7)

| site | split | model | emb_year | mask | decision | 0.3 | 0.5 | 0.7 |
|---|---|---|---|---|---|---|---|---|
| jamaica | holdout_jamaica | logreg | 2020 | all | argmax | 0.470 | 0.420 | 0.373 |
| jamaica | holdout_jamaica | logreg | 2020 | all | tuned | 0.489 | 0.441 | 0.394 |
| jamaica | holdout_jamaica | logreg | 2020 | stable | argmax | 0.489 | 0.438 | 0.389 |
| jamaica | holdout_jamaica | logreg | 2020 | stable | tuned | 0.505 | 0.455 | 0.407 |
| jamaica | holdout_jamaica | logreg | 2022 | all | argmax | 0.453 | 0.404 | 0.357 |
| jamaica | holdout_jamaica | logreg | 2022 | all | tuned | 0.471 | 0.421 | 0.373 |
| jamaica | holdout_jamaica | logreg | 2022 | stable | argmax | 0.475 | 0.425 | 0.377 |
| jamaica | holdout_jamaica | logreg | 2022 | stable | tuned | 0.485 | 0.434 | 0.386 |
| jamaica | none | labels_2020 | 2020 | all | argmax | 0.442 | 0.401 | 0.359 |
| jamaica | none | labels_2020 | 2020 | stable | argmax | 0.452 | 0.411 | 0.368 |
| jamaica | pooled | logreg | 2020 | all | argmax | 0.482 | 0.433 | 0.385 |
| jamaica | pooled | logreg | 2020 | all | tuned | 0.497 | 0.451 | 0.405 |
| jamaica | pooled | logreg | 2020 | stable | argmax | 0.496 | 0.445 | 0.396 |
| jamaica | pooled | logreg | 2020 | stable | tuned | 0.509 | 0.461 | 0.413 |
| jamaica | pooled | logreg | 2022 | all | argmax | 0.460 | 0.410 | 0.363 |
| jamaica | pooled | logreg | 2022 | all | tuned | 0.476 | 0.426 | 0.379 |
| jamaica | pooled | logreg | 2022 | stable | argmax | 0.479 | 0.428 | 0.380 |
| jamaica | pooled | logreg | 2022 | stable | tuned | 0.486 | 0.435 | 0.387 |
| la_paz | holdout_mexico_pacific | logreg | 2018 | all | argmax | 0.683 | 0.629 | 0.569 |
| la_paz | holdout_mexico_pacific | logreg | 2018 | all | tuned | 0.740 | 0.688 | 0.627 |
| la_paz | holdout_mexico_pacific | logreg | 2018 | stable | argmax | 0.732 | 0.674 | 0.610 |
| la_paz | holdout_mexico_pacific | logreg | 2018 | stable | tuned | 0.762 | 0.707 | 0.645 |
| la_paz | holdout_mexico_pacific | logreg | 2020 | all | argmax | 0.792 | 0.758 | 0.712 |
| la_paz | holdout_mexico_pacific | logreg | 2020 | all | tuned | 0.778 | 0.754 | 0.724 |
| la_paz | holdout_mexico_pacific | logreg | 2020 | stable | argmax | 0.794 | 0.760 | 0.713 |
| la_paz | holdout_mexico_pacific | logreg | 2020 | stable | tuned | 0.779 | 0.755 | 0.724 |
| la_paz | none | labels_2018 | 2018 | all | argmax | 0.595 | 0.547 | 0.504 |
| la_paz | none | labels_2018 | 2018 | stable | argmax | 0.648 | 0.597 | 0.551 |
| la_paz | none | labels_2020 | 2020 | all | argmax | 0.619 | 0.572 | 0.529 |
| la_paz | none | labels_2020 | 2020 | stable | argmax | 0.666 | 0.616 | 0.571 |
| la_paz | pooled | logreg | 2018 | all | argmax | 0.596 | 0.540 | 0.487 |
| la_paz | pooled | logreg | 2018 | all | tuned | 0.639 | 0.580 | 0.523 |
| la_paz | pooled | logreg | 2018 | stable | argmax | 0.678 | 0.614 | 0.555 |
| la_paz | pooled | logreg | 2018 | stable | tuned | 0.688 | 0.623 | 0.563 |
| la_paz | pooled | logreg | 2020 | all | argmax | 0.662 | 0.600 | 0.541 |
| la_paz | pooled | logreg | 2020 | all | tuned | 0.709 | 0.642 | 0.580 |
| la_paz | pooled | logreg | 2020 | stable | argmax | 0.688 | 0.623 | 0.563 |
| la_paz | pooled | logreg | 2020 | stable | tuned | 0.713 | 0.646 | 0.584 |
| puerto_san_carlos | holdout_mexico_pacific | logreg | 2017 | all | argmax | 0.712 | 0.697 | 0.663 |
| puerto_san_carlos | holdout_mexico_pacific | logreg | 2017 | all | tuned | 0.707 | 0.703 | 0.681 |
| puerto_san_carlos | holdout_mexico_pacific | logreg | 2017 | stable | argmax | 0.734 | 0.717 | 0.681 |
| puerto_san_carlos | holdout_mexico_pacific | logreg | 2017 | stable | tuned | 0.723 | 0.716 | 0.692 |
| puerto_san_carlos | holdout_mexico_pacific | logreg | 2018 | all | argmax | 0.708 | 0.676 | 0.633 |
| puerto_san_carlos | holdout_mexico_pacific | logreg | 2018 | all | tuned | 0.720 | 0.698 | 0.660 |
| puerto_san_carlos | holdout_mexico_pacific | logreg | 2018 | stable | argmax | 0.730 | 0.695 | 0.649 |
| puerto_san_carlos | holdout_mexico_pacific | logreg | 2018 | stable | tuned | 0.735 | 0.710 | 0.669 |
| puerto_san_carlos | holdout_mexico_pacific | logreg | 2019 | all | argmax | 0.728 | 0.697 | 0.653 |
| puerto_san_carlos | holdout_mexico_pacific | logreg | 2019 | all | tuned | 0.742 | 0.720 | 0.683 |
| puerto_san_carlos | holdout_mexico_pacific | logreg | 2019 | stable | argmax | 0.743 | 0.709 | 0.663 |
| puerto_san_carlos | holdout_mexico_pacific | logreg | 2019 | stable | tuned | 0.756 | 0.731 | 0.691 |
| puerto_san_carlos | holdout_mexico_pacific | logreg | 2020 | all | argmax | 0.731 | 0.709 | 0.675 |
| puerto_san_carlos | holdout_mexico_pacific | logreg | 2020 | all | tuned | 0.734 | 0.723 | 0.697 |
| puerto_san_carlos | holdout_mexico_pacific | logreg | 2020 | stable | argmax | 0.746 | 0.721 | 0.684 |
| puerto_san_carlos | holdout_mexico_pacific | logreg | 2020 | stable | tuned | 0.749 | 0.735 | 0.706 |
| puerto_san_carlos | none | labels_2018 | 2018 | all | argmax | 0.711 | 0.672 | 0.623 |
| puerto_san_carlos | none | labels_2018 | 2018 | stable | argmax | 0.738 | 0.698 | 0.647 |
| puerto_san_carlos | none | labels_2020 | 2020 | all | argmax | 0.702 | 0.665 | 0.618 |
| puerto_san_carlos | none | labels_2020 | 2020 | stable | argmax | 0.728 | 0.689 | 0.641 |
| puerto_san_carlos | pooled | logreg | 2017 | all | argmax | 0.680 | 0.640 | 0.593 |
| puerto_san_carlos | pooled | logreg | 2017 | all | tuned | 0.702 | 0.665 | 0.618 |
| puerto_san_carlos | pooled | logreg | 2017 | stable | argmax | 0.706 | 0.663 | 0.614 |
| puerto_san_carlos | pooled | logreg | 2017 | stable | tuned | 0.718 | 0.678 | 0.628 |
| puerto_san_carlos | pooled | logreg | 2018 | all | argmax | 0.647 | 0.607 | 0.562 |
| puerto_san_carlos | pooled | logreg | 2018 | all | tuned | 0.674 | 0.634 | 0.588 |
| puerto_san_carlos | pooled | logreg | 2018 | stable | argmax | 0.702 | 0.660 | 0.610 |
| puerto_san_carlos | pooled | logreg | 2018 | stable | tuned | 0.705 | 0.664 | 0.614 |
| puerto_san_carlos | pooled | logreg | 2019 | all | argmax | 0.664 | 0.624 | 0.576 |
| puerto_san_carlos | pooled | logreg | 2019 | all | tuned | 0.684 | 0.646 | 0.599 |
| puerto_san_carlos | pooled | logreg | 2019 | stable | argmax | 0.703 | 0.661 | 0.611 |
| puerto_san_carlos | pooled | logreg | 2019 | stable | tuned | 0.714 | 0.672 | 0.624 |
| puerto_san_carlos | pooled | logreg | 2020 | all | argmax | 0.679 | 0.640 | 0.593 |
| puerto_san_carlos | pooled | logreg | 2020 | all | tuned | 0.700 | 0.663 | 0.618 |
| puerto_san_carlos | pooled | logreg | 2020 | stable | argmax | 0.711 | 0.669 | 0.619 |
| puerto_san_carlos | pooled | logreg | 2020 | stable | tuned | 0.722 | 0.682 | 0.634 | 

## Precision and recall at 0.5 (primary masks, flight year)

| site | target | split | model | iou_mean | precision_mean | recall_mean | balanced_accuracy_mean | n | n_pos |
|---|---|---|---|---|---|---|---|---|---|
| jamaica | building | none | labels_2020 | 0.035 | 0.035 | 0.824 | 0.887 | 16042 | 34 |
| jamaica | impervious | none | labels_2020 | 0.130 | 0.144 | 0.571 | 0.764 | 16042 | 203 |
| jamaica | mangrove | none | labels_2020 | 0.411 | 0.416 | 0.972 | 0.738 | 15171 | 4040 |
| jamaica | road | none | labels_2020 | 0.093 | 0.102 | 0.509 | 0.732 | 16042 | 161 |
| jamaica | water | none | labels_2020 | 0.679 | 0.995 | 0.682 | 0.840 | 13138 | 2967 |
| jamaica | building | holdout_jamaica | knn | 0.075 | 0.091 | 0.324 | 0.659 | 20249 | 34 |
| jamaica | impervious | holdout_jamaica | knn | 0.058 | 0.178 | 0.083 | 0.539 | 20249 | 258 |
| jamaica | mangrove | holdout_jamaica | knn | 0.413 | 0.414 | 0.997 | 0.676 | 19137 | 5997 |
| jamaica | road | holdout_jamaica | knn | 0.019 | 0.055 | 0.031 | 0.512 | 20249 | 216 |
| jamaica | water | holdout_jamaica | knn | 0.396 | 0.993 | 0.397 | 0.698 | 16528 | 3630 |
| jamaica | building | holdout_jamaica | logreg | 0.039 | 0.041 | 0.451 | 0.717 | 20249 | 34 |
| jamaica | impervious | holdout_jamaica | logreg | 0.106 | 0.165 | 0.235 | 0.610 | 20249 | 258 |
| jamaica | mangrove | holdout_jamaica | logreg | 0.425 | 0.428 | 0.982 | 0.692 | 19137 | 5997 |
| jamaica | road | holdout_jamaica | logreg | 0.076 | 0.115 | 0.193 | 0.588 | 20249 | 216 |
| jamaica | water | holdout_jamaica | logreg | 0.525 | 1 | 0.525 | 0.762 | 16528 | 3630 |
| jamaica | building | holdout_jamaica | mlp | 0.067 | 0.135 | 0.382 | 0.685 | 20249 | 34 |
| jamaica | impervious | holdout_jamaica | mlp | 0.061 | 0.193 | 0.160 | 0.575 | 20249 | 258 |
| jamaica | mangrove | holdout_jamaica | mlp | 0.437 | 0.441 | 0.980 | 0.705 | 19137 | 5997 |
| jamaica | road | holdout_jamaica | mlp | 0.031 | 0.043 | 0.116 | 0.552 | 20249 | 216 |
| jamaica | water | holdout_jamaica | mlp | 0.532 | 0.998 | 0.533 | 0.766 | 16528 | 3630 |
| jamaica | building | pooled | knn | 0.031 | 0.031 | 0.716 | 0.839 | 20249 | 34 |
| jamaica | impervious | pooled | knn | 0.118 | 0.141 | 0.443 | 0.704 | 20249 | 258 |
| jamaica | mangrove | pooled | knn | 0.432 | 0.439 | 0.970 | 0.701 | 19137 | 5997 |
| jamaica | road | pooled | knn | 0.087 | 0.102 | 0.389 | 0.676 | 20249 | 216 |
| jamaica | water | pooled | knn | 0.461 | 1 | 0.461 | 0.730 | 16528 | 3630 |
| jamaica | building | pooled | logreg | 0.046 | 0.047 | 0.696 | 0.836 | 20249 | 34 |
| jamaica | impervious | pooled | logreg | 0.128 | 0.172 | 0.340 | 0.659 | 20249 | 258 |
| jamaica | mangrove | pooled | logreg | 0.428 | 0.431 | 0.984 | 0.695 | 19137 | 5997 |
| jamaica | road | pooled | logreg | 0.087 | 0.115 | 0.272 | 0.625 | 20249 | 216 |
| jamaica | water | pooled | logreg | 0.496 | 1 | 0.496 | 0.748 | 16528 | 3630 |
| jamaica | building | pooled | mlp | 0.037 | 0.038 | 0.657 | 0.814 | 20249 | 34 |
| jamaica | impervious | pooled | mlp | 0.143 | 0.180 | 0.406 | 0.691 | 20249 | 258 |
| jamaica | mangrove | pooled | mlp | 0.426 | 0.433 | 0.964 | 0.694 | 19137 | 5997 |
| jamaica | road | pooled | mlp | 0.106 | 0.132 | 0.352 | 0.663 | 20249 | 216 |
| jamaica | water | pooled | mlp | 0.418 | 1.000 | 0.418 | 0.709 | 16528 | 3630 |
| la_paz | building | none | labels_2018 |  |  |  |  | 3335 | 0.000 |
| la_paz | impervious | none | labels_2018 |  |  |  |  | 3335 | 0.000 |
| la_paz | mangrove | none | labels_2018 | 0.597 | 0.598 | 0.999 | 0.738 | 2924 | 1279 |
| la_paz | road | none | labels_2018 |  |  |  |  | 3335 | 0.000 |
| la_paz | water | none | labels_2018 | 0.000 |  | 0.000 | 0.500 | 2382 | 74 |
| la_paz | building | none | labels_2020 |  |  |  |  | 3320 | 0.000 |
| la_paz | impervious | none | labels_2020 |  |  |  |  | 3320 | 0.000 |
| la_paz | mangrove | none | labels_2020 | 0.616 | 0.617 | 0.999 | 0.754 | 2906 | 1283 |
| la_paz | road | none | labels_2020 |  |  |  |  | 3320 | 0.000 |
| la_paz | water | none | labels_2020 | 0.000 |  | 0.000 | 0.500 | 2369 | 64 |
| la_paz | building | holdout_mexico_pacific | knn | 0.000 | 0.000 |  |  | 3880 | 0.000 |
| la_paz | impervious | holdout_mexico_pacific | knn | 0.000 | 0.000 |  |  | 3880 | 0.000 |
| la_paz | mangrove | holdout_mexico_pacific | knn | 0.591 | 0.591 | 0.998 | 0.704 | 3450 | 1586 |
| la_paz | road | holdout_mexico_pacific | knn | 0.000 | 0.000 |  |  | 3880 | 0.000 |
| la_paz | water | holdout_mexico_pacific | knn | 0.005 | 0.222 | 0.006 | 0.502 | 2730 | 120 |
| la_paz | building | holdout_mexico_pacific | logreg |  |  |  |  | 3880 | 0.000 |
| la_paz | impervious | holdout_mexico_pacific | logreg |  |  |  |  | 3880 | 0.000 |
| la_paz | mangrove | holdout_mexico_pacific | logreg | 0.674 | 0.675 | 0.996 | 0.794 | 3450 | 1586 |
| la_paz | road | holdout_mexico_pacific | logreg |  |  |  |  | 3880 | 0.000 |
| la_paz | water | holdout_mexico_pacific | logreg | 0.025 | 1 | 0.025 | 0.512 | 2730 | 120 |
| la_paz | building | holdout_mexico_pacific | mlp | 0.000 | 0.000 |  |  | 3880 | 0.000 |
| la_paz | impervious | holdout_mexico_pacific | mlp | 0.000 | 0.000 |  |  | 3880 | 0.000 |
| la_paz | mangrove | holdout_mexico_pacific | mlp | 0.639 | 0.649 | 0.979 | 0.760 | 3450 | 1586 |
| la_paz | road | holdout_mexico_pacific | mlp | 0.000 | 0.000 |  |  | 3880 | 0.000 |
| la_paz | water | holdout_mexico_pacific | mlp | 0.050 | 1 | 0.050 | 0.525 | 2730 | 120 |
| la_paz | building | pooled | knn |  |  |  |  | 3880 | 0.000 |
| la_paz | impervious | pooled | knn |  |  |  |  | 3880 | 0.000 |
| la_paz | mangrove | pooled | knn | 0.624 | 0.624 | 1.000 | 0.743 | 3450 | 1586 |
| la_paz | road | pooled | knn |  |  |  |  | 3880 | 0.000 |
| la_paz | water | pooled | knn | 0.000 |  | 0.000 | 0.500 | 2730 | 120 |
| la_paz | building | pooled | logreg |  |  |  |  | 3880 | 0.000 |
| la_paz | impervious | pooled | logreg |  |  |  |  | 3880 | 0.000 |
| la_paz | mangrove | pooled | logreg | 0.614 | 0.614 | 1 | 0.733 | 3450 | 1586 |
| la_paz | road | pooled | logreg |  |  |  |  | 3880 | 0.000 |
| la_paz | water | pooled | logreg | 0.000 |  | 0.000 | 0.500 | 2730 | 120 |
| la_paz | building | pooled | mlp | 0.000 | 0.000 |  |  | 3880 | 0.000 |
| la_paz | impervious | pooled | mlp | 0.000 | 0.000 |  |  | 3880 | 0.000 |
| la_paz | mangrove | pooled | mlp | 0.673 | 0.676 | 0.993 | 0.794 | 3450 | 1586 |
| la_paz | road | pooled | mlp | 0.000 | 0.000 |  |  | 3880 | 0.000 |
| la_paz | water | pooled | mlp | 0.008 | 1 | 0.008 | 0.504 | 2730 | 120 |
| puerto_san_carlos | building | none | labels_2018 | 0.160 | 0.171 | 0.707 | 0.829 | 5722 | 82 |
| puerto_san_carlos | impervious | none | labels_2018 | 0.160 | 0.339 | 0.233 | 0.595 | 5722 | 494 |
| puerto_san_carlos | mangrove | none | labels_2018 | 0.698 | 0.702 | 0.992 | 0.891 | 5445 | 1809 |
| puerto_san_carlos | road | none | labels_2018 | 0.063 | 0.127 | 0.112 | 0.528 | 5722 | 385 |
| puerto_san_carlos | water | none | labels_2018 | 0.877 | 1 | 0.877 | 0.939 | 5129 | 1040 |
| puerto_san_carlos | building | none | labels_2020 | 0.161 | 0.173 | 0.707 | 0.829 | 5639 | 82 |
| puerto_san_carlos | impervious | none | labels_2020 | 0.162 | 0.342 | 0.234 | 0.596 | 5639 | 491 |
| puerto_san_carlos | mangrove | none | labels_2020 | 0.689 | 0.696 | 0.985 | 0.889 | 5361 | 1741 |
| puerto_san_carlos | road | none | labels_2020 | 0.064 | 0.128 | 0.113 | 0.528 | 5639 | 382 |
| puerto_san_carlos | water | none | labels_2020 | 0.874 | 1 | 0.874 | 0.937 | 5060 | 1061 |
| puerto_san_carlos | building | holdout_mexico_pacific | knn | 0.051 | 0.052 | 0.923 | 0.849 | 6305 | 82 |
| puerto_san_carlos | impervious | holdout_mexico_pacific | knn | 0.200 | 0.226 | 0.635 | 0.719 | 6305 | 526 |
| puerto_san_carlos | mangrove | holdout_mexico_pacific | knn | 0.665 | 0.684 | 0.961 | 0.870 | 5943 | 1973 |
| puerto_san_carlos | road | holdout_mexico_pacific | knn | 0.140 | 0.157 | 0.559 | 0.674 | 6305 | 417 |
| puerto_san_carlos | water | holdout_mexico_pacific | knn | 0.492 | 0.998 | 0.493 | 0.746 | 5642 | 1178 |
| puerto_san_carlos | building | holdout_mexico_pacific | logreg | 0.084 | 0.086 | 0.805 | 0.846 | 6305 | 82 |
| puerto_san_carlos | impervious | holdout_mexico_pacific | logreg | 0.238 | 0.324 | 0.475 | 0.692 | 6305 | 526 |
| puerto_san_carlos | mangrove | holdout_mexico_pacific | logreg | 0.695 | 0.723 | 0.946 | 0.883 | 5943 | 1973 |
| puerto_san_carlos | road | holdout_mexico_pacific | logreg | 0.154 | 0.206 | 0.381 | 0.639 | 6305 | 417 |
| puerto_san_carlos | water | holdout_mexico_pacific | logreg | 0.826 | 1.000 | 0.826 | 0.913 | 5642 | 1178 |
| puerto_san_carlos | building | holdout_mexico_pacific | mlp | 0.073 | 0.075 | 0.858 | 0.851 | 6305 | 82 |
| puerto_san_carlos | impervious | holdout_mexico_pacific | mlp | 0.203 | 0.265 | 0.502 | 0.684 | 6305 | 526 |
| puerto_san_carlos | mangrove | holdout_mexico_pacific | mlp | 0.679 | 0.713 | 0.935 | 0.873 | 5943 | 1973 |
| puerto_san_carlos | road | holdout_mexico_pacific | mlp | 0.129 | 0.165 | 0.408 | 0.630 | 6305 | 417 |
| puerto_san_carlos | water | holdout_mexico_pacific | mlp | 0.699 | 0.998 | 0.700 | 0.850 | 5642 | 1178 |
| puerto_san_carlos | building | pooled | knn | 0.131 | 0.138 | 0.740 | 0.839 | 6305 | 82 |
| puerto_san_carlos | impervious | pooled | knn | 0.182 | 0.338 | 0.285 | 0.617 | 6305 | 526 |
| puerto_san_carlos | mangrove | pooled | knn | 0.661 | 0.668 | 0.983 | 0.870 | 5943 | 1973 |
| puerto_san_carlos | road | pooled | knn | 0.085 | 0.152 | 0.163 | 0.549 | 6305 | 417 |
| puerto_san_carlos | water | pooled | knn | 0.508 | 1.000 | 0.508 | 0.754 | 5642 | 1178 |
| puerto_san_carlos | building | pooled | logreg | 0.146 | 0.155 | 0.720 | 0.834 | 6305 | 82 |
| puerto_san_carlos | impervious | pooled | logreg | 0.163 | 0.334 | 0.242 | 0.599 | 6305 | 526 |
| puerto_san_carlos | mangrove | pooled | logreg | 0.660 | 0.666 | 0.987 | 0.870 | 5943 | 1973 |
| puerto_san_carlos | road | pooled | logreg | 0.069 | 0.134 | 0.123 | 0.533 | 6305 | 417 |
| puerto_san_carlos | water | pooled | logreg | 0.696 | 1 | 0.696 | 0.848 | 5642 | 1178 |
| puerto_san_carlos | building | pooled | mlp | 0.135 | 0.142 | 0.720 | 0.831 | 6305 | 82 |
| puerto_san_carlos | impervious | pooled | mlp | 0.180 | 0.347 | 0.274 | 0.613 | 6305 | 526 |
| puerto_san_carlos | mangrove | pooled | mlp | 0.692 | 0.704 | 0.976 | 0.886 | 5943 | 1973 |
| puerto_san_carlos | road | pooled | mlp | 0.087 | 0.160 | 0.160 | 0.550 | 6305 | 417 |
| puerto_san_carlos | water | pooled | mlp | 0.448 | 0.995 | 0.449 | 0.724 | 5642 | 1178 | 

## Fraction-cover MAE (primary masks, flight year)

| site | target | split | model | mean_drone_frac_mean | mae_prob_mean | mae_prob_sd | mae_hard_mean | bias_prob_mean | bias_hard_mean | n |
|---|---|---|---|---|---|---|---|---|---|---|
| jamaica | building | none | labels_2020 | 0.004 |  |  | 0.048 |  | 0.046 | 16042 |
| jamaica | impervious | none | labels_2020 | 0.019 |  |  | 0.047 |  | 0.031 | 16042 |
| jamaica | mangrove | none | labels_2020 | 0.266 |  |  | 0.374 |  | 0.356 | 15171 |
| jamaica | road | none | labels_2020 | 0.015 |  |  | 0.049 |  | 0.035 | 16042 |
| jamaica | water | none | labels_2020 | 0.230 |  |  | 0.077 |  | -0.075 | 13138 |
| jamaica | building | holdout_jamaica | knn | 0.003 | 0.007 | 0.002 | 0.008 | 0.003 | 0.003 | 20249 |
| jamaica | impervious | holdout_jamaica | knn | 0.018 | 0.018 | 0.001 | 0.020 | -0.012 | -0.012 | 20249 |
| jamaica | mangrove | holdout_jamaica | knn | 0.314 | 0.409 | 0.006 | 0.444 | 0.404 | 0.441 | 19137 |
| jamaica | road | holdout_jamaica | knn | 0.015 | 0.016 | 0.001 | 0.018 | -0.009 | -0.009 | 20249 |
| jamaica | water | holdout_jamaica | knn | 0.223 | 0.144 | 0.011 | 0.136 | -0.140 | -0.135 | 16528 |
| jamaica | building | holdout_jamaica | logreg | 0.003 | 0.018 | 0.004 | 0.018 | 0.015 | 0.015 | 20249 |
| jamaica | impervious | holdout_jamaica | logreg | 0.018 | 0.020 | 0.002 | 0.026 | 0.001 | 0.000 | 20249 |
| jamaica | mangrove | holdout_jamaica | logreg | 0.314 | 0.389 | 0.001 | 0.416 | 0.376 | 0.404 | 19137 |
| jamaica | road | holdout_jamaica | logreg | 0.015 | 0.021 | 0.002 | 0.026 | 0.004 | 0.003 | 20249 |
| jamaica | water | holdout_jamaica | logreg | 0.223 | 0.117 | 0.002 | 0.108 | -0.116 | -0.107 | 16528 |
| jamaica | building | holdout_jamaica | mlp | 0.003 | 0.014 | 0.015 | 0.014 | 0.010 | 0.010 | 20249 |
| jamaica | impervious | holdout_jamaica | mlp | 0.018 | 0.021 | 0.007 | 0.024 | -0.005 | -0.005 | 20249 |
| jamaica | mangrove | holdout_jamaica | mlp | 0.314 | 0.373 | 0.027 | 0.397 | 0.358 | 0.384 | 19137 |
| jamaica | road | holdout_jamaica | mlp | 0.015 | 0.021 | 0.009 | 0.023 | -0.002 | -0.002 | 20249 |
| jamaica | water | holdout_jamaica | mlp | 0.223 | 0.118 | 0.001 | 0.106 | -0.116 | -0.105 | 16528 |
| jamaica | building | pooled | knn | 0.003 | 0.033 | 0.008 | 0.038 | 0.032 | 0.036 | 20249 |
| jamaica | impervious | pooled | knn | 0.018 | 0.030 | 0.005 | 0.039 | 0.017 | 0.022 | 20249 |
| jamaica | mangrove | pooled | knn | 0.314 | 0.370 | 0.006 | 0.399 | 0.343 | 0.379 | 19137 |
| jamaica | road | pooled | knn | 0.015 | 0.032 | 0.005 | 0.040 | 0.020 | 0.025 | 20249 |
| jamaica | water | pooled | knn | 0.223 | 0.126 | 0.009 | 0.122 | -0.125 | -0.121 | 16528 |
| jamaica | building | pooled | logreg | 0.003 | 0.024 | 0.004 | 0.024 | 0.022 | 0.022 | 20249 |
| jamaica | impervious | pooled | logreg | 0.018 | 0.024 | 0.003 | 0.030 | 0.008 | 0.007 | 20249 |
| jamaica | mangrove | pooled | logreg | 0.314 | 0.386 | 0.005 | 0.411 | 0.372 | 0.402 | 19137 |
| jamaica | road | pooled | logreg | 0.015 | 0.026 | 0.003 | 0.031 | 0.011 | 0.010 | 20249 |
| jamaica | water | pooled | logreg | 0.223 | 0.123 | 0.000 | 0.114 | -0.123 | -0.114 | 16528 |
| jamaica | building | pooled | mlp | 0.003 | 0.026 | 0.005 | 0.029 | 0.024 | 0.026 | 20249 |
| jamaica | impervious | pooled | mlp | 0.018 | 0.026 | 0.005 | 0.032 | 0.009 | 0.011 | 20249 |
| jamaica | mangrove | pooled | mlp | 0.314 | 0.394 | 0.006 | 0.407 | 0.368 | 0.383 | 19137 |
| jamaica | road | pooled | mlp | 0.015 | 0.027 | 0.005 | 0.033 | 0.012 | 0.015 | 20249 |
| jamaica | water | pooled | mlp | 0.223 | 0.135 | 0.013 | 0.131 | -0.135 | -0.131 | 16528 |
| la_paz | building | none | labels_2018 | 0.000 |  |  | 0.000 |  | -0.000 | 3335 |
| la_paz | impervious | none | labels_2018 | 0.000 |  |  | 0.000 |  | -0.000 | 3335 |
| la_paz | mangrove | none | labels_2018 | 0.439 |  |  | 0.297 |  | 0.293 | 2924 |
| la_paz | road | none | labels_2018 | 0.000 |  |  | 0.000 |  | -0.000 | 3335 |
| la_paz | water | none | labels_2018 | 0.039 |  |  | 0.039 |  | -0.039 | 2382 |
| la_paz | building | none | labels_2020 | 0.000 |  |  | 0.000 |  | -0.000 | 3320 |
| la_paz | impervious | none | labels_2020 | 0.000 |  |  | 0.000 |  | -0.000 | 3320 |
| la_paz | mangrove | none | labels_2020 | 0.444 |  |  | 0.277 |  | 0.272 | 2906 |
| la_paz | road | none | labels_2020 | 0.000 |  |  | 0.000 |  | -0.000 | 3320 |
| la_paz | water | none | labels_2020 | 0.035 |  |  | 0.035 |  | -0.035 | 2369 |
| la_paz | building | holdout_mexico_pacific | knn | 0.000 | 0.055 | 0.025 | 0.078 | 0.055 | 0.078 | 3880 |
| la_paz | impervious | holdout_mexico_pacific | knn | 0.000 | 0.055 | 0.025 | 0.078 | 0.055 | 0.078 | 3880 |
| la_paz | mangrove | holdout_mexico_pacific | knn | 0.460 | 0.271 | 0.024 | 0.322 | 0.266 | 0.317 | 3450 |
| la_paz | road | holdout_mexico_pacific | knn | 0.000 | 0.055 | 0.025 | 0.078 | 0.055 | 0.078 | 3880 |
| la_paz | water | holdout_mexico_pacific | knn | 0.052 | 0.052 | 0.001 | 0.052 | -0.049 | -0.051 | 2730 |
| la_paz | building | holdout_mexico_pacific | logreg | 0.000 | 0.004 | 0.001 | 0.000 | 0.004 | -0.000 | 3880 |
| la_paz | impervious | holdout_mexico_pacific | logreg | 0.000 | 0.004 | 0.001 | 0.000 | 0.004 | -0.000 | 3880 |
| la_paz | mangrove | holdout_mexico_pacific | logreg | 0.460 | 0.200 | 0.010 | 0.229 | 0.173 | 0.218 | 3450 |
| la_paz | road | holdout_mexico_pacific | logreg | 0.000 | 0.004 | 0.001 | 0.000 | 0.004 | -0.000 | 3880 |
| la_paz | water | holdout_mexico_pacific | logreg | 0.052 | 0.051 | 0.000 | 0.051 | -0.050 | -0.051 | 2730 |
| la_paz | building | holdout_mexico_pacific | mlp | 0.000 | 0.082 | 0.056 | 0.086 | 0.082 | 0.086 | 3880 |
| la_paz | impervious | holdout_mexico_pacific | mlp | 0.000 | 0.082 | 0.056 | 0.086 | 0.082 | 0.085 | 3880 |
| la_paz | mangrove | holdout_mexico_pacific | mlp | 0.460 | 0.242 | 0.056 | 0.262 | 0.219 | 0.237 | 3450 |
| la_paz | road | holdout_mexico_pacific | mlp | 0.000 | 0.082 | 0.056 | 0.086 | 0.082 | 0.086 | 3880 |
| la_paz | water | holdout_mexico_pacific | mlp | 0.052 | 0.050 | 0.001 | 0.050 | -0.049 | -0.050 | 2730 |
| la_paz | building | pooled | knn | 0.000 | 0.001 | 0.001 | 0.000 | 0.001 | -0.000 | 3880 |
| la_paz | impervious | pooled | knn | 0.000 | 0.001 | 0.001 | 0.000 | 0.001 | -0.000 | 3880 |
| la_paz | mangrove | pooled | knn | 0.460 | 0.247 | 0.017 | 0.279 | 0.245 | 0.277 | 3450 |
| la_paz | road | pooled | knn | 0.000 | 0.001 | 0.001 | 0.000 | 0.001 | -0.000 | 3880 |
| la_paz | water | pooled | knn | 0.052 | 0.052 | 0.000 | 0.052 | -0.052 | -0.052 | 2730 |
| la_paz | building | pooled | logreg | 0.000 | 0.001 | 0.001 | 0.000 | 0.001 | -0.000 | 3880 |
| la_paz | impervious | pooled | logreg | 0.000 | 0.001 | 0.001 | 0.000 | 0.001 | -0.000 | 3880 |
| la_paz | mangrove | pooled | logreg | 0.460 | 0.293 | 0.003 | 0.288 | 0.291 | 0.288 | 3450 |
| la_paz | road | pooled | logreg | 0.000 | 0.001 | 0.001 | 0.000 | 0.001 | -0.000 | 3880 |
| la_paz | water | pooled | logreg | 0.052 | 0.052 | 0.000 | 0.052 | -0.052 | -0.052 | 2730 |
| la_paz | building | pooled | mlp | 0.000 | 0.007 | 0.004 | 0.001 | 0.007 | 0.001 | 3880 |
| la_paz | impervious | pooled | mlp | 0.000 | 0.007 | 0.004 | 0.001 | 0.007 | 0.001 | 3880 |
| la_paz | mangrove | pooled | mlp | 0.460 | 0.207 | 0.017 | 0.227 | 0.198 | 0.215 | 3450 |
| la_paz | road | pooled | mlp | 0.000 | 0.007 | 0.004 | 0.001 | 0.007 | 0.001 | 3880 |
| la_paz | water | pooled | mlp | 0.052 | 0.052 | 0.001 | 0.051 | -0.051 | -0.051 | 2730 |
| puerto_san_carlos | building | none | labels_2018 | 0.021 |  |  | 0.053 |  | 0.038 | 5722 |
| puerto_san_carlos | impervious | none | labels_2018 | 0.100 |  |  | 0.114 |  | -0.041 | 5722 |
| puerto_san_carlos | mangrove | none | labels_2018 | 0.330 |  |  | 0.146 |  | 0.139 | 5445 |
| puerto_san_carlos | road | none | labels_2018 | 0.079 |  |  | 0.120 |  | -0.020 | 5722 |
| puerto_san_carlos | water | none | labels_2018 | 0.205 |  |  | 0.027 |  | -0.027 | 5129 |
| puerto_san_carlos | building | none | labels_2020 | 0.021 |  |  | 0.053 |  | 0.039 | 5639 |
| puerto_san_carlos | impervious | none | labels_2020 | 0.101 |  |  | 0.115 |  | -0.042 | 5639 |
| puerto_san_carlos | mangrove | none | labels_2020 | 0.322 |  |  | 0.148 |  | 0.137 | 5361 |
| puerto_san_carlos | road | none | labels_2020 | 0.080 |  |  | 0.121 |  | -0.021 | 5639 |
| puerto_san_carlos | water | none | labels_2020 | 0.211 |  |  | 0.029 |  | -0.028 | 5060 |
| puerto_san_carlos | building | holdout_mexico_pacific | knn | 0.019 | 0.184 | 0.021 | 0.219 | 0.181 | 0.215 | 6305 |
| puerto_san_carlos | impervious | holdout_mexico_pacific | knn | 0.096 | 0.169 | 0.011 | 0.210 | 0.104 | 0.138 | 6305 |
| puerto_san_carlos | mangrove | holdout_mexico_pacific | knn | 0.330 | 0.147 | 0.007 | 0.166 | 0.109 | 0.137 | 5943 |
| puerto_san_carlos | road | holdout_mexico_pacific | knn | 0.077 | 0.185 | 0.012 | 0.225 | 0.123 | 0.157 | 6305 |
| puerto_san_carlos | water | holdout_mexico_pacific | knn | 0.210 | 0.108 | 0.026 | 0.108 | -0.107 | -0.107 | 5642 |
| puerto_san_carlos | building | holdout_mexico_pacific | logreg | 0.019 | 0.111 | 0.005 | 0.113 | 0.106 | 0.103 | 6305 |
| puerto_san_carlos | impervious | holdout_mexico_pacific | logreg | 0.096 | 0.122 | 0.003 | 0.134 | 0.029 | 0.026 | 6305 |
| puerto_san_carlos | mangrove | holdout_mexico_pacific | logreg | 0.330 | 0.134 | 0.005 | 0.143 | 0.069 | 0.104 | 5943 |
| puerto_san_carlos | road | holdout_mexico_pacific | logreg | 0.077 | 0.135 | 0.003 | 0.144 | 0.048 | 0.045 | 6305 |
| puerto_san_carlos | water | holdout_mexico_pacific | logreg | 0.210 | 0.056 | 0.005 | 0.039 | -0.055 | -0.038 | 5642 |
| puerto_san_carlos | building | holdout_mexico_pacific | mlp | 0.019 | 0.141 | 0.068 | 0.153 | 0.137 | 0.146 | 6305 |
| puerto_san_carlos | impervious | holdout_mexico_pacific | mlp | 0.096 | 0.146 | 0.046 | 0.167 | 0.059 | 0.069 | 6305 |
| puerto_san_carlos | mangrove | holdout_mexico_pacific | mlp | 0.330 | 0.147 | 0.029 | 0.152 | 0.097 | 0.107 | 5943 |
| puerto_san_carlos | road | holdout_mexico_pacific | mlp | 0.077 | 0.159 | 0.049 | 0.179 | 0.078 | 0.088 | 6305 |
| puerto_san_carlos | water | holdout_mexico_pacific | mlp | 0.210 | 0.072 | 0.037 | 0.065 | -0.071 | -0.064 | 5642 |
| puerto_san_carlos | building | pooled | knn | 0.019 | 0.056 | 0.007 | 0.064 | 0.046 | 0.052 | 6305 |
| puerto_san_carlos | impervious | pooled | knn | 0.096 | 0.101 | 0.003 | 0.115 | -0.031 | -0.025 | 6305 |
| puerto_san_carlos | mangrove | pooled | knn | 0.330 | 0.159 | 0.011 | 0.171 | 0.141 | 0.158 | 5943 |
| puerto_san_carlos | road | pooled | knn | 0.077 | 0.109 | 0.004 | 0.122 | -0.012 | -0.006 | 6305 |
| puerto_san_carlos | water | pooled | knn | 0.210 | 0.106 | 0.024 | 0.104 | -0.105 | -0.104 | 5642 |
| puerto_san_carlos | building | pooled | logreg | 0.019 | 0.050 | 0.004 | 0.056 | 0.040 | 0.042 | 6305 |
| puerto_san_carlos | impervious | pooled | logreg | 0.096 | 0.098 | 0.002 | 0.112 | -0.038 | -0.036 | 6305 |
| puerto_san_carlos | mangrove | pooled | logreg | 0.330 | 0.173 | 0.001 | 0.172 | 0.156 | 0.162 | 5943 |
| puerto_san_carlos | road | pooled | logreg | 0.077 | 0.106 | 0.003 | 0.117 | -0.019 | -0.017 | 6305 |
| puerto_san_carlos | water | pooled | logreg | 0.210 | 0.092 | 0.003 | 0.065 | -0.092 | -0.065 | 5642 |
| puerto_san_carlos | building | pooled | mlp | 0.019 | 0.059 | 0.008 | 0.061 | 0.050 | 0.048 | 6305 |
| puerto_san_carlos | impervious | pooled | mlp | 0.096 | 0.099 | 0.003 | 0.113 | -0.028 | -0.030 | 6305 |
| puerto_san_carlos | mangrove | pooled | mlp | 0.330 | 0.146 | 0.002 | 0.149 | 0.127 | 0.130 | 5943 |
| puerto_san_carlos | road | pooled | mlp | 0.077 | 0.107 | 0.005 | 0.118 | -0.009 | -0.011 | 6305 |
| puerto_san_carlos | water | pooled | mlp | 0.210 | 0.114 | 0.016 | 0.117 | -0.113 | -0.116 | 5642 | 

## Narrow vs wide roads: share of pixels mapped built-up (mean over seeds)

| site | split | model | group | min_road_frac | n | mean_road_frac | built_up_rate |
|---|---|---|---|---|---|---|---|
| jamaica | holdout_jamaica | logreg | narrow | 0.100 | 724 | 0.399 | 0.248 |
| jamaica | holdout_jamaica | logreg | narrow | 0.300 | 440 | 0.526 | 0.266 |
| jamaica | holdout_jamaica | logreg | narrow | 0.500 | 212 | 0.668 | 0.197 |
| jamaica | holdout_jamaica | logreg | narrow | 0.700 | 84 | 0.775 | 0.171 |
| jamaica | holdout_jamaica | logreg | no_road_or_building | 0.000 | 19138 | 0.000 | 0.004 |
| jamaica | holdout_jamaica | logreg | wide | 0.100 | 5 | 0.688 | 0.000 |
| jamaica | holdout_jamaica | logreg | wide | 0.300 | 4 | 0.814 | 0.000 |
| jamaica | holdout_jamaica | logreg | wide | 0.500 | 4 | 0.814 | 0.000 |
| jamaica | holdout_jamaica | logreg | wide | 0.700 | 3 | 0.890 | 0.000 |
| jamaica | holdout_jamaica | mlp | narrow | 0.100 | 724 | 0.399 | 0.168 |
| jamaica | holdout_jamaica | mlp | narrow | 0.300 | 440 | 0.526 | 0.174 |
| jamaica | holdout_jamaica | mlp | narrow | 0.500 | 212 | 0.668 | 0.116 |
| jamaica | holdout_jamaica | mlp | narrow | 0.700 | 84 | 0.775 | 0.067 |
| jamaica | holdout_jamaica | mlp | no_road_or_building | 0.000 | 19138 | 0.000 | 0.003 |
| jamaica | holdout_jamaica | mlp | wide | 0.100 | 5 | 0.688 | 0.067 |
| jamaica | holdout_jamaica | mlp | wide | 0.300 | 4 | 0.814 | 0.083 |
| jamaica | holdout_jamaica | mlp | wide | 0.500 | 4 | 0.814 | 0.083 |
| jamaica | holdout_jamaica | mlp | wide | 0.700 | 3 | 0.890 | 0.111 |
| jamaica | none | labels_2020 | narrow | 0.100 | 618 | 0.383 | 0.539 |
| jamaica | none | labels_2020 | narrow | 0.300 | 366 | 0.508 | 0.577 |
| jamaica | none | labels_2020 | narrow | 0.500 | 159 | 0.655 | 0.503 |
| jamaica | none | labels_2020 | narrow | 0.700 | 56 | 0.768 | 0.411 |
| jamaica | none | labels_2020 | no_road_or_building | 0.000 | 15069 | 0.000 | 0.018 |
| jamaica | none | labels_2020 | wide | 0.100 | 3 | 0.692 | 1 |
| jamaica | none | labels_2020 | wide | 0.300 | 2 | 0.943 | 1 |
| jamaica | none | labels_2020 | wide | 0.500 | 2 | 0.943 | 1 |
| jamaica | none | labels_2020 | wide | 0.700 | 2 | 0.943 | 1 |
| jamaica | pooled | logreg | narrow | 0.100 | 724 | 0.399 | 0.314 |
| jamaica | pooled | logreg | narrow | 0.300 | 440 | 0.526 | 0.339 |
| jamaica | pooled | logreg | narrow | 0.500 | 212 | 0.668 | 0.277 |
| jamaica | pooled | logreg | narrow | 0.700 | 84 | 0.775 | 0.218 |
| jamaica | pooled | logreg | no_road_or_building | 0.000 | 19138 | 0.000 | 0.006 |
| jamaica | pooled | logreg | wide | 0.100 | 5 | 0.688 | 0.000 |
| jamaica | pooled | logreg | wide | 0.300 | 4 | 0.814 | 0.000 |
| jamaica | pooled | logreg | wide | 0.500 | 4 | 0.814 | 0.000 |
| jamaica | pooled | logreg | wide | 0.700 | 3 | 0.890 | 0.000 |
| jamaica | pooled | mlp | narrow | 0.100 | 724 | 0.399 | 0.394 |
| jamaica | pooled | mlp | narrow | 0.300 | 440 | 0.526 | 0.427 |
| jamaica | pooled | mlp | narrow | 0.500 | 212 | 0.668 | 0.355 |
| jamaica | pooled | mlp | narrow | 0.700 | 84 | 0.775 | 0.278 |
| jamaica | pooled | mlp | no_road_or_building | 0.000 | 19138 | 0.000 | 0.008 |
| jamaica | pooled | mlp | wide | 0.100 | 5 | 0.688 | 0.200 |
| jamaica | pooled | mlp | wide | 0.300 | 4 | 0.814 | 0.167 |
| jamaica | pooled | mlp | wide | 0.500 | 4 | 0.814 | 0.167 |
| jamaica | pooled | mlp | wide | 0.700 | 3 | 0.890 | 0.222 |
| la_paz | holdout_mexico_pacific | logreg | narrow | 0.100 | 0 |  |  |
| la_paz | holdout_mexico_pacific | logreg | narrow | 0.300 | 0 |  |  |
| la_paz | holdout_mexico_pacific | logreg | narrow | 0.500 | 0 |  |  |
| la_paz | holdout_mexico_pacific | logreg | narrow | 0.700 | 0 |  |  |
| la_paz | holdout_mexico_pacific | logreg | no_road_or_building | 0.000 | 3879 | 0.000 | 0.000 |
| la_paz | holdout_mexico_pacific | logreg | wide | 0.100 | 0 |  |  |
| la_paz | holdout_mexico_pacific | logreg | wide | 0.300 | 0 |  |  |
| la_paz | holdout_mexico_pacific | logreg | wide | 0.500 | 0 |  |  |
| la_paz | holdout_mexico_pacific | logreg | wide | 0.700 | 0 |  |  |
| la_paz | holdout_mexico_pacific | mlp | narrow | 0.100 | 0 |  |  |
| la_paz | holdout_mexico_pacific | mlp | narrow | 0.300 | 0 |  |  |
| la_paz | holdout_mexico_pacific | mlp | narrow | 0.500 | 0 |  |  |
| la_paz | holdout_mexico_pacific | mlp | narrow | 0.700 | 0 |  |  |
| la_paz | holdout_mexico_pacific | mlp | no_road_or_building | 0.000 | 3879 | 0.000 | 0.085 |
| la_paz | holdout_mexico_pacific | mlp | wide | 0.100 | 0 |  |  |
| la_paz | holdout_mexico_pacific | mlp | wide | 0.300 | 0 |  |  |
| la_paz | holdout_mexico_pacific | mlp | wide | 0.500 | 0 |  |  |
| la_paz | holdout_mexico_pacific | mlp | wide | 0.700 | 0 |  |  |
| la_paz | none | labels_2020 | narrow | 0.100 | 0 |  |  |
| la_paz | none | labels_2020 | narrow | 0.300 | 0 |  |  |
| la_paz | none | labels_2020 | narrow | 0.500 | 0 |  |  |
| la_paz | none | labels_2020 | narrow | 0.700 | 0 |  |  |
| la_paz | none | labels_2020 | no_road_or_building | 0.000 | 3319 | 0.000 | 0.000 |
| la_paz | none | labels_2020 | wide | 0.100 | 0 |  |  |
| la_paz | none | labels_2020 | wide | 0.300 | 0 |  |  |
| la_paz | none | labels_2020 | wide | 0.500 | 0 |  |  |
| la_paz | none | labels_2020 | wide | 0.700 | 0 |  |  |
| la_paz | pooled | logreg | narrow | 0.100 | 0 |  |  |
| la_paz | pooled | logreg | narrow | 0.300 | 0 |  |  |
| la_paz | pooled | logreg | narrow | 0.500 | 0 |  |  |
| la_paz | pooled | logreg | narrow | 0.700 | 0 |  |  |
| la_paz | pooled | logreg | no_road_or_building | 0.000 | 3879 | 0.000 | 0.000 |
| la_paz | pooled | logreg | wide | 0.100 | 0 |  |  |
| la_paz | pooled | logreg | wide | 0.300 | 0 |  |  |
| la_paz | pooled | logreg | wide | 0.500 | 0 |  |  |
| la_paz | pooled | logreg | wide | 0.700 | 0 |  |  |
| la_paz | pooled | mlp | narrow | 0.100 | 0 |  |  |
| la_paz | pooled | mlp | narrow | 0.300 | 0 |  |  |
| la_paz | pooled | mlp | narrow | 0.500 | 0 |  |  |
| la_paz | pooled | mlp | narrow | 0.700 | 0 |  |  |
| la_paz | pooled | mlp | no_road_or_building | 0.000 | 3879 | 0.000 | 0.001 |
| la_paz | pooled | mlp | wide | 0.100 | 0 |  |  |
| la_paz | pooled | mlp | wide | 0.300 | 0 |  |  |
| la_paz | pooled | mlp | wide | 0.500 | 0 |  |  |
| la_paz | pooled | mlp | wide | 0.700 | 0 |  |  |
| puerto_san_carlos | holdout_mexico_pacific | logreg | narrow | 0.100 | 590 | 0.399 | 0.264 |
| puerto_san_carlos | holdout_mexico_pacific | logreg | narrow | 0.300 | 373 | 0.513 | 0.260 |
| puerto_san_carlos | holdout_mexico_pacific | logreg | narrow | 0.500 | 166 | 0.660 | 0.241 |
| puerto_san_carlos | holdout_mexico_pacific | logreg | narrow | 0.700 | 53 | 0.782 | 0.170 |
| puerto_san_carlos | holdout_mexico_pacific | logreg | no_road_or_building | 0.000 | 4866 | 0.000 | 0.039 |
| puerto_san_carlos | holdout_mexico_pacific | logreg | wide | 0.100 | 368 | 0.661 | 0.474 |
| puerto_san_carlos | holdout_mexico_pacific | logreg | wide | 0.300 | 320 | 0.729 | 0.496 |
| puerto_san_carlos | holdout_mexico_pacific | logreg | wide | 0.500 | 251 | 0.818 | 0.474 |
| puerto_san_carlos | holdout_mexico_pacific | logreg | wide | 0.700 | 182 | 0.899 | 0.425 |
| puerto_san_carlos | holdout_mexico_pacific | mlp | narrow | 0.100 | 590 | 0.399 | 0.369 |
| puerto_san_carlos | holdout_mexico_pacific | mlp | narrow | 0.300 | 373 | 0.513 | 0.358 |
| puerto_san_carlos | holdout_mexico_pacific | mlp | narrow | 0.500 | 166 | 0.660 | 0.325 |
| puerto_san_carlos | holdout_mexico_pacific | mlp | narrow | 0.700 | 53 | 0.782 | 0.245 |
| puerto_san_carlos | holdout_mexico_pacific | mlp | no_road_or_building | 0.000 | 4866 | 0.000 | 0.074 |
| puerto_san_carlos | holdout_mexico_pacific | mlp | wide | 0.100 | 368 | 0.661 | 0.481 |
| puerto_san_carlos | holdout_mexico_pacific | mlp | wide | 0.300 | 320 | 0.729 | 0.490 |
| puerto_san_carlos | holdout_mexico_pacific | mlp | wide | 0.500 | 251 | 0.818 | 0.462 |
| puerto_san_carlos | holdout_mexico_pacific | mlp | wide | 0.700 | 182 | 0.899 | 0.410 |
| puerto_san_carlos | none | labels_2020 | narrow | 0.100 | 543 | 0.398 | 0.094 |
| puerto_san_carlos | none | labels_2020 | narrow | 0.300 | 344 | 0.512 | 0.105 |
| puerto_san_carlos | none | labels_2020 | narrow | 0.500 | 151 | 0.660 | 0.126 |
| puerto_san_carlos | none | labels_2020 | narrow | 0.700 | 48 | 0.785 | 0.104 |
| puerto_san_carlos | none | labels_2020 | no_road_or_building | 0.000 | 4296 | 0.000 | 0.011 |
| puerto_san_carlos | none | labels_2020 | wide | 0.100 | 346 | 0.659 | 0.150 |
| puerto_san_carlos | none | labels_2020 | wide | 0.300 | 299 | 0.730 | 0.147 |
| puerto_san_carlos | none | labels_2020 | wide | 0.500 | 231 | 0.825 | 0.104 |
| puerto_san_carlos | none | labels_2020 | wide | 0.700 | 173 | 0.900 | 0.116 |
| puerto_san_carlos | pooled | logreg | narrow | 0.100 | 590 | 0.399 | 0.119 |
| puerto_san_carlos | pooled | logreg | narrow | 0.300 | 373 | 0.513 | 0.134 |
| puerto_san_carlos | pooled | logreg | narrow | 0.500 | 166 | 0.660 | 0.122 |
| puerto_san_carlos | pooled | logreg | narrow | 0.700 | 53 | 0.782 | 0.088 |
| puerto_san_carlos | pooled | logreg | no_road_or_building | 0.000 | 4866 | 0.000 | 0.014 |
| puerto_san_carlos | pooled | logreg | wide | 0.100 | 368 | 0.661 | 0.167 |
| puerto_san_carlos | pooled | logreg | wide | 0.300 | 320 | 0.729 | 0.160 |
| puerto_san_carlos | pooled | logreg | wide | 0.500 | 251 | 0.818 | 0.123 |
| puerto_san_carlos | pooled | logreg | wide | 0.700 | 182 | 0.899 | 0.123 |
| puerto_san_carlos | pooled | mlp | narrow | 0.100 | 590 | 0.399 | 0.133 |
| puerto_san_carlos | pooled | mlp | narrow | 0.300 | 373 | 0.513 | 0.140 |
| puerto_san_carlos | pooled | mlp | narrow | 0.500 | 166 | 0.660 | 0.129 |
| puerto_san_carlos | pooled | mlp | narrow | 0.700 | 53 | 0.782 | 0.119 |
| puerto_san_carlos | pooled | mlp | no_road_or_building | 0.000 | 4866 | 0.000 | 0.015 |
| puerto_san_carlos | pooled | mlp | wide | 0.100 | 368 | 0.661 | 0.225 |
| puerto_san_carlos | pooled | mlp | wide | 0.300 | 320 | 0.729 | 0.225 |
| puerto_san_carlos | pooled | mlp | wide | 0.500 | 251 | 0.818 | 0.181 |
| puerto_san_carlos | pooled | mlp | wide | 0.700 | 182 | 0.899 | 0.150 | 

## Mangrove: model error vs label error (pixels where the 2020 label is defined; mean over seeds)

| site | split | model | threshold | n | model_iou_vs_drone | label_iou_vs_drone | model_iou_vs_label | label_false_mangrove | label_missed_mangrove | model_false_mangrove | model_missed_mangrove | label_wrong_model_right_share |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| jamaica | holdout_jamaica | knn | 0.300 | 16042 | 0.399 | 0.442 | 0.765 | 5345 | 218 | 6855.667 | 34.667 | 0.134 |
| jamaica | holdout_jamaica | knn | 0.500 | 16042 | 0.356 | 0.401 | 0.765 | 5783 | 137 | 7357 | 17 | 0.115 |
| jamaica | holdout_jamaica | knn | 0.700 | 16042 | 0.314 | 0.359 | 0.765 | 6219 | 80 | 7840.667 | 7.667 | 0.101 |
| jamaica | holdout_jamaica | logreg | 0.300 | 16042 | 0.414 | 0.442 | 0.830 | 5345 | 218 | 6144.667 | 156 | 0.104 |
| jamaica | holdout_jamaica | logreg | 0.500 | 16042 | 0.370 | 0.401 | 0.830 | 5783 | 137 | 6634 | 126.333 | 0.089 |
| jamaica | holdout_jamaica | logreg | 0.700 | 16042 | 0.327 | 0.359 | 0.830 | 6219 | 80 | 7101 | 100.333 | 0.079 |
| jamaica | holdout_jamaica | mlp | 0.300 | 16042 | 0.426 | 0.442 | 0.765 | 5345 | 218 | 5845.667 | 167.667 | 0.199 |
| jamaica | holdout_jamaica | mlp | 0.500 | 16042 | 0.382 | 0.401 | 0.765 | 5783 | 137 | 6322.667 | 125.667 | 0.180 |
| jamaica | holdout_jamaica | mlp | 0.700 | 16042 | 0.338 | 0.359 | 0.765 | 6219 | 80 | 6790.667 | 100.667 | 0.165 |
| jamaica | pooled | knn | 0.300 | 16042 | 0.425 | 0.442 | 0.857 | 5345 | 218 | 5641.667 | 255 | 0.107 |
| jamaica | pooled | knn | 0.500 | 16042 | 0.383 | 0.401 | 0.857 | 5783 | 137 | 6099.667 | 194 | 0.097 |
| jamaica | pooled | knn | 0.700 | 16042 | 0.340 | 0.359 | 0.857 | 6219 | 80 | 6548 | 149.333 | 0.089 |
| jamaica | pooled | logreg | 0.300 | 16042 | 0.422 | 0.442 | 0.837 | 5345 | 218 | 5983.667 | 143.667 | 0.110 |
| jamaica | pooled | logreg | 0.500 | 16042 | 0.377 | 0.401 | 0.837 | 5783 | 137 | 6473 | 114 | 0.095 |
| jamaica | pooled | logreg | 0.700 | 16042 | 0.334 | 0.359 | 0.837 | 6219 | 80 | 6936 | 84 | 0.085 |
| jamaica | pooled | mlp | 0.300 | 16042 | 0.419 | 0.442 | 0.835 | 5345 | 218 | 5720 | 284 | 0.120 |
| jamaica | pooled | mlp | 0.500 | 16042 | 0.377 | 0.401 | 0.835 | 5783 | 137 | 6178 | 223 | 0.109 |
| jamaica | pooled | mlp | 0.700 | 16042 | 0.335 | 0.359 | 0.835 | 6219 | 80 | 6625.333 | 177.333 | 0.101 |
| la_paz | holdout_mexico_pacific | knn | 0.300 | 3320 | 0.573 | 0.619 | 0.739 | 849 | 8 | 1041.333 | 7 | 0.298 |
| la_paz | holdout_mexico_pacific | knn | 0.500 | 3320 | 0.527 | 0.572 | 0.739 | 960 | 1 | 1155.667 | 3.333 | 0.262 |
| la_paz | holdout_mexico_pacific | knn | 0.700 | 3320 | 0.488 | 0.529 | 0.739 | 1056 | 0.000 | 1251 | 1.667 | 0.239 |
| la_paz | holdout_mexico_pacific | logreg | 0.300 | 3320 | 0.680 | 0.619 | 0.751 | 849 | 8 | 630.333 | 19.667 | 0.475 |
| la_paz | holdout_mexico_pacific | logreg | 0.500 | 3320 | 0.634 | 0.572 | 0.751 | 960 | 1 | 733.667 | 5 | 0.431 |
| la_paz | holdout_mexico_pacific | logreg | 0.700 | 3320 | 0.588 | 0.529 | 0.751 | 1056 | 0.000 | 828.667 | 3 | 0.394 |
| la_paz | holdout_mexico_pacific | mlp | 0.300 | 3320 | 0.646 | 0.619 | 0.712 | 849 | 8 | 749 | 31.667 | 0.474 |
| la_paz | holdout_mexico_pacific | mlp | 0.500 | 3320 | 0.601 | 0.572 | 0.712 | 960 | 1 | 854.667 | 19.333 | 0.428 |
| la_paz | holdout_mexico_pacific | mlp | 0.700 | 3320 | 0.562 | 0.529 | 0.712 | 1056 | 0.000 | 942.333 | 10 | 0.398 |
| la_paz | pooled | knn | 0.300 | 3320 | 0.642 | 0.619 | 0.734 | 849 | 8 | 779 | 5.333 | 0.438 |
| la_paz | pooled | knn | 0.500 | 3320 | 0.591 | 0.572 | 0.734 | 960 | 1 | 892.333 | 0.667 | 0.388 |
| la_paz | pooled | knn | 0.700 | 3320 | 0.547 | 0.529 | 0.734 | 1056 | 0.000 | 988.667 | 0.000 | 0.353 |
| la_paz | pooled | logreg | 0.300 | 3320 | 0.586 | 0.619 | 0.779 | 849 | 8 | 987.667 | 1.667 | 0.259 |
| la_paz | pooled | logreg | 0.500 | 3320 | 0.538 | 0.572 | 0.779 | 960 | 1 | 1104 | 0.000 | 0.225 |
| la_paz | pooled | logreg | 0.700 | 3320 | 0.497 | 0.529 | 0.779 | 1056 | 0.000 | 1201 | 0.000 | 0.204 |
| la_paz | pooled | mlp | 0.300 | 3320 | 0.731 | 0.619 | 0.747 | 849 | 8 | 500.333 | 12.667 | 0.550 |
| la_paz | pooled | mlp | 0.500 | 3320 | 0.676 | 0.572 | 0.747 | 960 | 1 | 610 | 4.333 | 0.492 |
| la_paz | pooled | mlp | 0.700 | 3320 | 0.628 | 0.529 | 0.747 | 1056 | 0.000 | 703.667 | 1 | 0.450 |
| puerto_san_carlos | holdout_mexico_pacific | knn | 0.300 | 5639 | 0.698 | 0.702 | 0.812 | 736 | 45 | 672 | 104 | 0.337 |
| puerto_san_carlos | holdout_mexico_pacific | knn | 0.500 | 5639 | 0.666 | 0.665 | 0.812 | 845 | 29 | 771 | 78 | 0.312 |
| puerto_san_carlos | holdout_mexico_pacific | knn | 0.700 | 5639 | 0.623 | 0.618 | 0.812 | 975 | 17 | 892 | 57 | 0.284 |
| puerto_san_carlos | holdout_mexico_pacific | logreg | 0.300 | 5639 | 0.739 | 0.702 | 0.825 | 736 | 45 | 491.667 | 130.333 | 0.399 |
| puerto_san_carlos | holdout_mexico_pacific | logreg | 0.500 | 5639 | 0.707 | 0.665 | 0.825 | 845 | 29 | 587.667 | 101.333 | 0.371 |
| puerto_san_carlos | holdout_mexico_pacific | logreg | 0.700 | 5639 | 0.664 | 0.618 | 0.825 | 975 | 17 | 704.667 | 76.333 | 0.340 |
| puerto_san_carlos | holdout_mexico_pacific | mlp | 0.300 | 5639 | 0.710 | 0.702 | 0.809 | 736 | 45 | 570.333 | 147.333 | 0.371 |
| puerto_san_carlos | holdout_mexico_pacific | mlp | 0.500 | 5639 | 0.683 | 0.665 | 0.809 | 845 | 29 | 661 | 113 | 0.353 |
| puerto_san_carlos | holdout_mexico_pacific | mlp | 0.700 | 5639 | 0.643 | 0.618 | 0.809 | 975 | 17 | 775.333 | 85.333 | 0.327 |
| puerto_san_carlos | pooled | knn | 0.300 | 5639 | 0.694 | 0.702 | 0.874 | 736 | 45 | 764 | 49.333 | 0.202 |
| puerto_san_carlos | pooled | knn | 0.500 | 5639 | 0.657 | 0.665 | 0.874 | 845 | 29 | 872 | 32.333 | 0.182 |
| puerto_san_carlos | pooled | knn | 0.700 | 5639 | 0.612 | 0.618 | 0.874 | 975 | 17 | 999.667 | 18 | 0.162 |
| puerto_san_carlos | pooled | logreg | 0.300 | 5639 | 0.680 | 0.702 | 0.867 | 736 | 45 | 825 | 42.333 | 0.184 |
| puerto_san_carlos | pooled | logreg | 0.500 | 5639 | 0.641 | 0.665 | 0.867 | 845 | 29 | 938.667 | 31 | 0.159 |
| puerto_san_carlos | pooled | logreg | 0.700 | 5639 | 0.597 | 0.618 | 0.867 | 975 | 17 | 1066.667 | 17 | 0.142 |
| puerto_san_carlos | pooled | mlp | 0.300 | 5639 | 0.736 | 0.702 | 0.875 | 736 | 45 | 586 | 67.333 | 0.294 |
| puerto_san_carlos | pooled | mlp | 0.500 | 5639 | 0.701 | 0.665 | 0.875 | 845 | 29 | 689 | 45.333 | 0.270 |
| puerto_san_carlos | pooled | mlp | 0.700 | 5639 | 0.652 | 0.618 | 0.875 | 975 | 17 | 817 | 31.333 | 0.240 | 

## Registration check: mangrove IoU vs whole-pixel shift of the map (logreg seed 0)

- jamaica, holdout_jamaica: IoU at no shift 0.403; best 0.403 at dx=0, dy=-1 px
- jamaica, pooled: IoU at no shift 0.408; best 0.408 at dx=0, dy=0 px
- la_paz, holdout_mexico_pacific: IoU at no shift 0.620; best 0.622 at dx=-1, dy=0 px
- la_paz, pooled: IoU at no shift 0.537; best 0.540 at dx=-2, dy=-1 px
- puerto_san_carlos, holdout_mexico_pacific: IoU at no shift 0.662; best 0.688 at dx=1, dy=1 px
- puerto_san_carlos, pooled: IoU at no shift 0.606; best 0.626 at dx=1, dy=1 px

## Mangrove IoU per chunk at 0.5 (logreg, mean over seeds; labels_2020)

| site | chunk | holdout_jamaica logreg | holdout_mexico_pacific logreg | none labels_2020 | pooled logreg |
|---|---|---|---|---|---|
| jamaica | Chunk 1 0-0 | 0.215 |  | 0.340 | 0.233 |
| jamaica | Chunk 1 0-2 | 0.423 |  | 0.428 | 0.423 |
| jamaica | Chunk 1 1-0 | 0.062 |  | 0.052 | 0.062 |
| jamaica | Chunk 2 0-1 | 0.584 |  | 0.645 | 0.586 |
| jamaica | Chunk 2 1-1 | 0.472 |  | 0.485 | 0.474 |
| jamaica | Chunk 2 1-2 | 0.370 |  | 0.232 | 0.379 |
| jamaica | Chunk 2 3-1 | 0.494 |  | 0.518 | 0.506 |
| jamaica | Chunk 2 3-2 | 0.502 |  | 0.505 | 0.517 |
| jamaica | Chunk 3 2-0 | 0.578 |  | 0.681 | 0.578 |
| jamaica | Chunk 4 0-0 | 0.529 |  | 0.835 | 0.565 |
| la_paz | Chunk 1 |  | 0.629 | 0.572 | 0.540 |
| puerto_san_carlos | Chunk 1 3-0 |  | 0.618 | 0.748 | 0.495 |
| puerto_san_carlos | Chunk 13 0-0 |  | 0.692 | 0.653 | 0.642 | 

## Scored pixels per mask

| site | mask | n | share | labels_2020_defined | labels_2018_defined |
|---|---|---|---|---|---|
| jamaica | all | 20249 | 1 | 16042 |  |
| jamaica | stable | 19137 | 0.945 | 15171 |  |
| jamaica | no_intertidal | 16528 | 0.816 | 13138 |  |
| la_paz | all | 3880 | 1 | 3320 | 3335 |
| la_paz | stable | 3450 | 0.889 | 2906 | 2924 |
| la_paz | no_intertidal | 2730 | 0.704 | 2369 | 2382 |
| puerto_san_carlos | all | 6305 | 1 | 5639 | 5722 |
| puerto_san_carlos | stable | 5943 | 0.943 | 5361 | 5445 |
| puerto_san_carlos | no_intertidal | 5642 | 0.895 | 5060 | 5129 | 

## 2020-label scores of the fitted models (mangrove IoU on the held-out region's chips)

| split | model | test_on | mean | std |
|---|---|---|---|---|
| holdout_jamaica | knn | jamaica | 0.425 | 0.018 |
| holdout_jamaica | logreg | jamaica | 0.828 | 0.009 |
| holdout_jamaica | mlp | jamaica | 0.766 | 0.029 |
| holdout_mexico_pacific | knn | mexico_pacific | 0.820 | 0.019 |
| holdout_mexico_pacific | logreg | mexico_pacific | 0.871 | 0.013 |
| holdout_mexico_pacific | mlp | mexico_pacific | 0.841 | 0.061 |
| pooled | knn | validation_blocks | 0.931 | 0.015 |
| pooled | logreg | validation_blocks | 0.927 | 0.011 |
| pooled | mlp | validation_blocks | 0.937 | 0.014 | 

