### unseen_all11: mangrove_iou (mean ± std over seeds)

| model | seeds | baja_north | qeshm | nz_northland | saloum |
|---|---|---|---|---|---|
| knn | 3 | 0.844 ± 0.009 | 0.717 ± 0.048 | 0.423 ± 0.006 | 0.855 ± 0.021 |
| logreg | 3 | 0.846 ± 0.015 | 0.803 ± 0.054 | 0.567 ± 0.022 | 0.915 ± 0.018 |
| pixel_mlp | 3 | 0.866 ± 0.021 | 0.576 ± 0.165 | 0.526 ± 0.120 | 0.899 ± 0.041 |
| mlp_h128-64 | 3 | 0.875 ± 0.005 | 0.800 ± 0.021 | 0.601 ± 0.024 | 0.953 ± 0.003 |
| mlp_h128-64_bn_do0.1 | 3 | 0.874 ± 0.008 | 0.748 ± 0.042 | 0.510 ± 0.207 | 0.951 ± 0.008 |
| fcn_rf1 | 3 | 0.873 ± 0.005 | 0.796 ± 0.010 | 0.475 ± 0.058 | 0.934 ± 0.008 |
| fcn_rf63 | 3 | 0.866 ± 0.007 | 0.562 ± 0.419 | 0.326 ± 0.153 | 0.939 ± 0.014 |
| segformer | 3 | 0.862 ± 0.007 | 0.814 ± 0.029 | 0.454 ± 0.121 | 0.957 ± 0.003 |

### unseen_all11: balanced_accuracy (mean ± std over seeds)

| model | seeds | baja_north | qeshm | nz_northland | saloum |
|---|---|---|---|---|---|
| knn | 3 | 0.960 ± 0.002 | 0.933 ± 0.012 | 0.873 ± 0.004 | 0.949 ± 0.008 |
| logreg | 3 | 0.959 ± 0.002 | 0.905 ± 0.029 | 0.787 ± 0.012 | 0.960 ± 0.010 |
| pixel_mlp | 3 | 0.952 ± 0.010 | 0.819 ± 0.089 | 0.837 ± 0.079 | 0.958 ± 0.017 |
| mlp_h128-64 | 3 | 0.954 ± 0.003 | 0.900 ± 0.011 | 0.859 ± 0.041 | 0.982 ± 0.000 |
| mlp_h128-64_bn_do0.1 | 3 | 0.951 ± 0.002 | 0.876 ± 0.022 | 0.762 ± 0.107 | 0.978 ± 0.005 |
| fcn_rf1 | 3 | 0.949 ± 0.005 | 0.905 ± 0.008 | 0.771 ± 0.049 | 0.969 ± 0.006 |
| fcn_rf63 | 3 | 0.942 ± 0.005 | 0.782 ± 0.210 | 0.673 ± 0.093 | 0.975 ± 0.008 |
| segformer | 3 | 0.941 ± 0.004 | 0.908 ± 0.016 | 0.771 ± 0.058 | 0.982 ± 0.001 |

### unseen_no_mexpac: mangrove_iou (mean ± std over seeds)

| model | seeds | baja_north | qeshm | nz_northland | saloum |
|---|---|---|---|---|---|
| logreg | 3 | 0.791 ± 0.012 | 0.258 ± 0.146 | 0.334 ± 0.079 | 0.726 ± 0.129 |
| mlp_h128-64_bn_do0.1 | 3 | 0.766 ± 0.088 | 0.508 ± 0.439 | 0.290 ± 0.210 | 0.886 ± 0.070 |
| fcn_rf1 | 3 | 0.708 ± 0.110 | 0.517 ± 0.442 | 0.376 ± 0.105 | 0.802 ± 0.137 |

### unseen_no_mexpac: balanced_accuracy (mean ± std over seeds)

| model | seeds | baja_north | qeshm | nz_northland | saloum |
|---|---|---|---|---|---|
| logreg | 3 | 0.905 ± 0.005 | 0.629 ± 0.073 | 0.667 ± 0.040 | 0.864 ± 0.066 |
| mlp_h128-64_bn_do0.1 | 3 | 0.891 ± 0.051 | 0.760 ± 0.226 | 0.648 ± 0.106 | 0.944 ± 0.036 |
| fcn_rf1 | 3 | 0.875 ± 0.071 | 0.762 ± 0.224 | 0.704 ± 0.060 | 0.902 ± 0.069 |

### pooled_all11: mangrove_iou (mean ± std over seeds)

| model | seeds | mean of regions | everglades | jamaica | mahakam | matang | mekong | mexico_pacific | niger_delta | papua | para | rufiji | sundarbans |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| knn | 3 | 0.905 ± 0.021 | 0.952 ± 0.007 | 0.806 ± 0.083 | 0.856 ± 0.018 | 0.939 ± 0.050 | 0.857 ± 0.026 | 0.911 ± 0.009 | 0.965 ± 0.012 | 0.914 ± 0.060 | 0.936 ± 0.007 | 0.843 ± 0.106 | 0.974 ± 0.008 |
| logreg | 3 | 0.902 ± 0.021 | 0.939 ± 0.018 | 0.807 ± 0.088 | 0.838 ± 0.028 | 0.960 ± 0.014 | 0.871 ± 0.028 | 0.909 ± 0.010 | 0.969 ± 0.014 | 0.896 ± 0.068 | 0.947 ± 0.007 | 0.818 ± 0.119 | 0.963 ± 0.012 |
| pixel_mlp | 3 | 0.918 ± 0.019 | 0.951 ± 0.006 | 0.826 ± 0.067 | 0.875 ± 0.012 | 0.971 ± 0.009 | 0.882 ± 0.025 | 0.922 ± 0.009 | 0.969 ± 0.011 | 0.930 ± 0.051 | 0.948 ± 0.003 | 0.852 ± 0.102 | 0.976 ± 0.006 |
| mlp_h128-64 | 3 | 0.900 ± 0.023 | 0.943 ± 0.007 | 0.817 ± 0.069 | 0.809 ± 0.025 | 0.966 ± 0.007 | 0.866 ± 0.011 | 0.919 ± 0.004 | 0.973 ± 0.012 | 0.906 ± 0.063 | 0.945 ± 0.010 | 0.789 ± 0.168 | 0.967 ± 0.008 |
| mlp_h128-64_bn_do0.1 | 3 | 0.911 ± 0.024 | 0.952 ± 0.008 | 0.835 ± 0.051 | 0.851 ± 0.014 | 0.976 ± 0.006 | 0.878 ± 0.011 | 0.928 ± 0.007 | 0.973 ± 0.011 | 0.910 ± 0.064 | 0.947 ± 0.010 | 0.796 ± 0.160 | 0.972 ± 0.007 |
| fcn_rf1 | 3 | 0.913 ± 0.023 | 0.953 ± 0.007 | 0.836 ± 0.048 | 0.861 ± 0.017 | 0.975 ± 0.010 | 0.884 ± 0.010 | 0.930 ± 0.005 | 0.973 ± 0.011 | 0.908 ± 0.066 | 0.947 ± 0.007 | 0.800 ± 0.163 | 0.972 ± 0.008 |
| fcn_rf63 | 3 | 0.922 ± 0.017 | 0.957 ± 0.004 | 0.846 ± 0.058 | 0.874 ± 0.022 | 0.978 ± 0.007 | 0.886 ± 0.008 | 0.930 ± 0.007 | 0.974 ± 0.011 | 0.910 ± 0.065 | 0.950 ± 0.008 | 0.858 ± 0.097 | 0.974 ± 0.007 |
| segformer | 3 | 0.916 ± 0.021 | 0.952 ± 0.006 | 0.841 ± 0.059 | 0.868 ± 0.026 | 0.980 ± 0.012 | 0.891 ± 0.013 | 0.929 ± 0.007 | 0.973 ± 0.010 | 0.915 ± 0.063 | 0.952 ± 0.006 | 0.795 ± 0.160 | 0.976 ± 0.004 |

### pooled_all11: balanced_accuracy (mean ± std over seeds)

| model | seeds | mean of regions | everglades | jamaica | mahakam | matang | mekong | mexico_pacific | niger_delta | papua | para | rufiji | sundarbans |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| knn | 3 | 0.958 ± 0.008 | 0.973 ± 0.004 | 0.939 ± 0.018 | 0.950 ± 0.007 | 0.986 ± 0.001 | 0.919 ± 0.013 | 0.975 ± 0.004 | 0.954 ± 0.018 | 0.966 ± 0.013 | 0.970 ± 0.003 | 0.920 ± 0.055 | 0.983 ± 0.004 |
| logreg | 3 | 0.956 ± 0.009 | 0.967 ± 0.007 | 0.946 ± 0.013 | 0.938 ± 0.006 | 0.989 ± 0.005 | 0.930 ± 0.013 | 0.973 ± 0.005 | 0.963 ± 0.017 | 0.952 ± 0.015 | 0.974 ± 0.004 | 0.907 ± 0.060 | 0.975 ± 0.005 |
| pixel_mlp | 3 | 0.963 ± 0.007 | 0.973 ± 0.006 | 0.941 ± 0.015 | 0.957 ± 0.005 | 0.990 ± 0.005 | 0.936 ± 0.012 | 0.974 ± 0.005 | 0.961 ± 0.017 | 0.976 ± 0.011 | 0.975 ± 0.003 | 0.925 ± 0.052 | 0.984 ± 0.004 |
| mlp_h128-64 | 3 | 0.953 ± 0.010 | 0.971 ± 0.006 | 0.937 ± 0.015 | 0.911 ± 0.012 | 0.989 ± 0.005 | 0.931 ± 0.005 | 0.969 ± 0.006 | 0.972 ± 0.014 | 0.959 ± 0.018 | 0.973 ± 0.005 | 0.894 ± 0.084 | 0.982 ± 0.004 |
| mlp_h128-64_bn_do0.1 | 3 | 0.957 ± 0.011 | 0.975 ± 0.006 | 0.931 ± 0.019 | 0.932 ± 0.004 | 0.991 ± 0.004 | 0.937 ± 0.005 | 0.970 ± 0.005 | 0.976 ± 0.013 | 0.959 ± 0.023 | 0.974 ± 0.005 | 0.898 ± 0.080 | 0.984 ± 0.003 |
| fcn_rf1 | 3 | 0.958 ± 0.011 | 0.976 ± 0.006 | 0.932 ± 0.020 | 0.939 ± 0.004 | 0.990 ± 0.004 | 0.940 ± 0.006 | 0.972 ± 0.003 | 0.977 ± 0.011 | 0.955 ± 0.024 | 0.974 ± 0.003 | 0.900 ± 0.081 | 0.984 ± 0.003 |
| fcn_rf63 | 3 | 0.962 ± 0.007 | 0.978 ± 0.004 | 0.938 ± 0.019 | 0.945 ± 0.009 | 0.990 ± 0.003 | 0.940 ± 0.007 | 0.971 ± 0.006 | 0.977 ± 0.011 | 0.958 ± 0.025 | 0.975 ± 0.004 | 0.929 ± 0.048 | 0.984 ± 0.004 |
| segformer | 3 | 0.958 ± 0.009 | 0.975 ± 0.005 | 0.931 ± 0.024 | 0.941 ± 0.009 | 0.990 ± 0.007 | 0.943 ± 0.007 | 0.970 ± 0.004 | 0.976 ± 0.007 | 0.959 ± 0.022 | 0.976 ± 0.003 | 0.897 ± 0.080 | 0.986 ± 0.002 |

### pooled_no_mexpac: mangrove_iou (mean ± std over seeds)

| model | seeds | mean of regions | everglades | jamaica | mahakam | matang | mekong | niger_delta | papua | para | rufiji | sundarbans |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| logreg | 3 | 0.912 ± 0.018 | 0.934 ± 0.021 | 0.815 ± 0.079 | 0.835 ± 0.031 | 0.956 ± 0.019 | 0.873 ± 0.024 | 0.964 ± 0.011 | 0.959 ± 0.014 | 0.952 ± 0.006 | 0.860 ± 0.159 | 0.969 ± 0.015 |
| mlp_h128-64_bn_do0.1 | 3 | 0.924 ± 0.017 | 0.947 ± 0.012 | 0.837 ± 0.063 | 0.855 ± 0.014 | 0.973 ± 0.006 | 0.884 ± 0.009 | 0.969 ± 0.011 | 0.968 ± 0.015 | 0.951 ± 0.003 | 0.880 ± 0.171 | 0.980 ± 0.005 |
| fcn_rf1 | 3 | 0.925 ± 0.015 | 0.955 ± 0.006 | 0.840 ± 0.052 | 0.854 ± 0.027 | 0.978 ± 0.009 | 0.884 ± 0.009 | 0.967 ± 0.008 | 0.969 ± 0.014 | 0.949 ± 0.004 | 0.876 ± 0.174 | 0.980 ± 0.003 |

### pooled_no_mexpac: balanced_accuracy (mean ± std over seeds)

| model | seeds | mean of regions | everglades | jamaica | mahakam | matang | mekong | niger_delta | papua | para | rufiji | sundarbans |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| logreg | 3 | 0.959 ± 0.005 | 0.964 ± 0.008 | 0.945 ± 0.014 | 0.938 ± 0.006 | 0.989 ± 0.005 | 0.931 ± 0.011 | 0.963 ± 0.002 | 0.972 ± 0.003 | 0.975 ± 0.001 | 0.943 ± 0.053 | 0.970 ± 0.009 |
| mlp_h128-64_bn_do0.1 | 3 | 0.963 ± 0.008 | 0.973 ± 0.008 | 0.932 ± 0.021 | 0.936 ± 0.006 | 0.991 ± 0.004 | 0.940 ± 0.005 | 0.977 ± 0.006 | 0.981 ± 0.005 | 0.975 ± 0.001 | 0.942 ± 0.081 | 0.986 ± 0.001 |
| fcn_rf1 | 3 | 0.962 ± 0.006 | 0.976 ± 0.005 | 0.935 ± 0.018 | 0.935 ± 0.011 | 0.990 ± 0.004 | 0.940 ± 0.006 | 0.970 ± 0.009 | 0.980 ± 0.004 | 0.974 ± 0.001 | 0.939 ± 0.085 | 0.984 ± 0.001 |

### unseen_all11, baja_north: what is confused with mangrove (mean over seeds)

fp_rate = share of the class's pixels predicted mangrove; fp_share = share of all false mangrove; fn_share = share of missed mangrove predicted as the class.

**fp_rate**

| model | water | barren | other_land | seasonal_water | tidal_flat | herbaceous_wetland | coastal_forest | built_up | salt_marsh |
|---|---|---|---|---|---|---|---|---|---|
| knn | 0.002 | 0.014 | 0.017 | 0.068 | 0.041 | 0.020 | 0.645 | 0.036 |  |
| logreg | 0.002 | 0.017 | 0.015 | 0.063 | 0.038 | 0.054 | 0.542 | 0.015 | 1.000 |
| pixel_mlp | 0.001 | 0.004 | 0.011 | 0.030 | 0.022 | 0.012 | 0.359 | 0.006 | 0.667 |
| mlp_h128-64 | 0.001 | 0.002 | 0.008 | 0.020 | 0.028 | 0.023 | 0.409 | 0.004 | 0.542 |
| mlp_h128-64_bn_do0.1 | 0.000 | 0.002 | 0.009 | 0.012 | 0.010 | 0.007 | 0.468 | 0.007 | 0.125 |
| fcn_rf1 | 0.000 | 0.002 | 0.008 | 0.011 | 0.008 | 0.007 | 0.466 | 0.003 | 0.167 |
| fcn_rf63 | 0.000 | 0.001 | 0.007 | 0.004 | 0.005 | 0.004 | 0.397 | 0.003 | 0.000 |
| segformer | 0.000 | 0.001 | 0.006 | 0.005 | 0.004 | 0.006 | 0.494 | 0.007 | 0.042 |

**fp_share**

| model | water | barren | other_land | seasonal_water | tidal_flat | herbaceous_wetland | coastal_forest | built_up | salt_marsh |
|---|---|---|---|---|---|---|---|---|---|
| knn | 0.050 | 0.152 | 0.169 | 0.322 | 0.101 | 0.008 | 0.195 | 0.003 | 0.000 |
| logreg | 0.045 | 0.187 | 0.161 | 0.316 | 0.099 | 0.020 | 0.171 | 0.001 | 0.000 |
| pixel_mlp | 0.060 | 0.085 | 0.232 | 0.283 | 0.113 | 0.009 | 0.217 | 0.001 | 0.000 |
| mlp_h128-64 | 0.055 | 0.058 | 0.186 | 0.226 | 0.167 | 0.019 | 0.288 | 0.001 | 0.000 |
| mlp_h128-64_bn_do0.1 | 0.024 | 0.058 | 0.266 | 0.180 | 0.072 | 0.008 | 0.390 | 0.002 | 0.000 |
| fcn_rf1 | 0.020 | 0.068 | 0.261 | 0.156 | 0.061 | 0.008 | 0.425 | 0.001 | 0.000 |
| fcn_rf63 | 0.015 | 0.050 | 0.282 | 0.085 | 0.056 | 0.006 | 0.506 | 0.001 | 0.000 |
| segformer | 0.010 | 0.037 | 0.235 | 0.096 | 0.038 | 0.008 | 0.574 | 0.002 | 0.000 |

**fn_share**

| model | water | barren | other_land | seasonal_water | tidal_flat | herbaceous_wetland | coastal_forest | built_up | salt_marsh | cropland |
|---|---|---|---|---|---|---|---|---|---|---|
| knn | 0.107 | 0.174 | 0.138 | 0.180 | 0.391 | 0.000 | 0.000 | 0.000 | 0.009 | 0.000 |
| logreg | 0.059 | 0.178 | 0.130 | 0.200 | 0.405 | 0.000 | 0.002 | 0.000 | 0.025 | 0.001 |
| pixel_mlp | 0.066 | 0.189 | 0.129 | 0.164 | 0.437 | 0.000 | 0.011 | 0.000 | 0.003 | 0.000 |
| mlp_h128-64 | 0.025 | 0.258 | 0.117 | 0.045 | 0.456 | 0.000 | 0.000 | 0.001 | 0.098 | 0.000 |
| mlp_h128-64_bn_do0.1 | 0.009 | 0.219 | 0.100 | 0.143 | 0.518 | 0.000 | 0.000 | 0.000 | 0.010 | 0.000 |
| fcn_rf1 | 0.009 | 0.189 | 0.096 | 0.169 | 0.497 | 0.000 | 0.001 | 0.000 | 0.038 | 0.000 |
| fcn_rf63 | 0.015 | 0.171 | 0.110 | 0.133 | 0.548 | 0.000 | 0.002 | 0.001 | 0.021 | 0.000 |
| segformer | 0.013 | 0.189 | 0.077 | 0.178 | 0.518 | 0.000 | 0.002 | 0.001 | 0.021 | 0.000 |

label pixels per class (seg models, all chips): water 1,601,057, barren 840,909, other_land 779,611, seasonal_water 376,605, tidal_flat 192,237, herbaceous_wetland 28,305, coastal_forest 23,091, built_up 6,690, salt_marsh 8

### unseen_all11, nz_northland: what is confused with mangrove (mean over seeds)

fp_rate = share of the class's pixels predicted mangrove; fp_share = share of all false mangrove; fn_share = share of missed mangrove predicted as the class.

**fp_rate**

| model | coastal_forest | other_land | water | tidal_flat | built_up | cropland | herbaceous_wetland | salt_marsh | barren | seasonal_water |
|---|---|---|---|---|---|---|---|---|---|---|
| knn | 0.416 | 0.014 | 0.009 | 0.049 | 0.110 | 0.008 | 0.311 | 0.439 | 0.033 | 0.405 |
| logreg | 0.005 | 0.000 | 0.001 | 0.002 | 0.001 | 0.000 | 0.007 | 0.005 | 0.000 | 0.027 |
| pixel_mlp | 0.114 | 0.022 | 0.004 | 0.037 | 0.161 | 0.086 | 0.171 | 0.150 | 0.015 | 0.191 |
| mlp_h128-64 | 0.092 | 0.000 | 0.004 | 0.018 | 0.001 | 0.000 | 0.019 | 0.071 | 0.001 | 0.165 |
| mlp_h128-64_bn_do0.1 | 0.011 | 0.000 | 0.002 | 0.004 | 0.005 | 0.000 | 0.011 | 0.018 | 0.000 | 0.074 |
| fcn_rf1 | 0.068 | 0.004 | 0.004 | 0.012 | 0.046 | 0.000 | 0.067 | 0.050 | 0.017 | 0.201 |
| fcn_rf63 | 0.022 | 0.000 | 0.001 | 0.004 | 0.000 | 0.000 | 0.005 | 0.011 | 0.001 | 0.058 |
| segformer | 0.124 | 0.000 | 0.001 | 0.001 | 0.001 | 0.000 | 0.004 | 0.004 | 0.000 | 0.050 |

**fp_share**

| model | coastal_forest | other_land | water | tidal_flat | built_up | cropland | herbaceous_wetland | salt_marsh | barren | seasonal_water |
|---|---|---|---|---|---|---|---|---|---|---|
| knn | 0.904 | 0.028 | 0.007 | 0.027 | 0.006 | 0.000 | 0.012 | 0.009 | 0.000 | 0.005 |
| logreg | 0.834 | 0.000 | 0.032 | 0.074 | 0.005 | 0.000 | 0.021 | 0.009 | 0.000 | 0.026 |
| pixel_mlp | 0.706 | 0.135 | 0.009 | 0.072 | 0.027 | 0.011 | 0.021 | 0.010 | 0.001 | 0.008 |
| mlp_h128-64 | 0.905 | 0.001 | 0.016 | 0.056 | 0.000 | 0.000 | 0.004 | 0.007 | 0.000 | 0.011 |
| mlp_h128-64_bn_do0.1 | 0.776 | 0.003 | 0.053 | 0.092 | 0.008 | 0.000 | 0.018 | 0.016 | 0.000 | 0.035 |
| fcn_rf1 | 0.869 | 0.022 | 0.024 | 0.039 | 0.010 | 0.000 | 0.012 | 0.006 | 0.001 | 0.017 |
| fcn_rf63 | 0.914 | 0.001 | 0.015 | 0.031 | 0.002 | 0.000 | 0.003 | 0.003 | 0.000 | 0.030 |
| segformer | 0.992 | 0.001 | 0.002 | 0.002 | 0.000 | 0.000 | 0.001 | 0.000 | 0.000 | 0.002 |

**fn_share**

| model | coastal_forest | other_land | water | tidal_flat | built_up | cropland | herbaceous_wetland | salt_marsh | barren | seasonal_water |
|---|---|---|---|---|---|---|---|---|---|---|
| knn | 0.236 | 0.355 | 0.021 | 0.100 | 0.003 | 0.000 | 0.130 | 0.147 | 0.001 | 0.007 |
| logreg | 0.240 | 0.436 | 0.001 | 0.206 | 0.001 | 0.000 | 0.042 | 0.000 | 0.000 | 0.074 |
| pixel_mlp | 0.452 | 0.132 | 0.057 | 0.231 | 0.000 | 0.000 | 0.117 | 0.000 | 0.001 | 0.011 |
| mlp_h128-64 | 0.092 | 0.687 | 0.003 | 0.051 | 0.013 | 0.000 | 0.124 | 0.000 | 0.013 | 0.017 |
| mlp_h128-64_bn_do0.1 | 0.182 | 0.224 | 0.000 | 0.093 | 0.001 | 0.007 | 0.356 | 0.070 | 0.000 | 0.066 |
| fcn_rf1 | 0.122 | 0.091 | 0.001 | 0.062 | 0.001 | 0.001 | 0.629 | 0.039 | 0.001 | 0.055 |
| fcn_rf63 | 0.088 | 0.108 | 0.008 | 0.241 | 0.001 | 0.026 | 0.216 | 0.204 | 0.000 | 0.108 |
| segformer | 0.117 | 0.183 | 0.004 | 0.096 | 0.003 | 0.000 | 0.444 | 0.088 | 0.017 | 0.049 |

label pixels per class (seg models, all chips): coastal_forest 1,507,818, other_land 1,437,609, water 538,337, tidal_flat 388,984, built_up 39,091, cropland 31,757, herbaceous_wetland 27,819, salt_marsh 14,353, barren 8,796, seasonal_water 8,614

### unseen_all11, qeshm: what is confused with mangrove (mean over seeds)

fp_rate = share of the class's pixels predicted mangrove; fp_share = share of all false mangrove; fn_share = share of missed mangrove predicted as the class.

**fp_rate**

| model | barren | water | tidal_flat | seasonal_water | built_up | other_land | coastal_forest | cropland | herbaceous_wetland |
|---|---|---|---|---|---|---|---|---|---|
| knn | 0.115 | 0.010 | 0.066 | 0.331 | 0.001 | 0.017 | 0.210 | 0.128 | 0.000 |
| logreg | 0.000 | 0.002 | 0.007 | 0.005 | 0.000 | 0.000 | 0.055 | 0.010 | 0.000 |
| pixel_mlp | 0.001 | 0.029 | 0.170 | 0.030 | 0.000 | 0.003 | 0.126 | 0.034 | 0.000 |
| mlp_h128-64 | 0.000 | 0.000 | 0.001 | 0.000 | 0.000 | 0.001 | 0.051 | 0.005 | 0.000 |
| mlp_h128-64_bn_do0.1 | 0.000 | 0.001 | 0.004 | 0.003 | 0.000 | 0.000 | 0.063 | 0.012 | 0.000 |
| fcn_rf1 | 0.000 | 0.005 | 0.017 | 0.009 | 0.000 | 0.001 | 0.117 | 0.023 | 0.000 |
| fcn_rf63 | 0.000 | 0.000 | 0.001 | 0.001 | 0.000 | 0.000 | 0.025 | 0.000 | 0.000 |
| segformer | 0.000 | 0.001 | 0.002 | 0.003 | 0.001 | 0.001 | 0.053 | 0.021 | 0.000 |

**fp_share**

| model | barren | water | tidal_flat | seasonal_water | built_up | other_land | coastal_forest | cropland | herbaceous_wetland |
|---|---|---|---|---|---|---|---|---|---|
| knn | 0.574 | 0.039 | 0.190 | 0.197 | 0.000 | 0.001 | 0.000 | 0.000 | 0.000 |
| logreg | 0.002 | 0.242 | 0.648 | 0.103 | 0.000 | 0.000 | 0.004 | 0.001 | 0.000 |
| pixel_mlp | 0.008 | 0.231 | 0.717 | 0.043 | 0.000 | 0.000 | 0.001 | 0.000 | 0.000 |
| mlp_h128-64 | 0.001 | 0.095 | 0.696 | 0.126 | 0.000 | 0.010 | 0.067 | 0.005 | 0.000 |
| mlp_h128-64_bn_do0.1 | 0.002 | 0.137 | 0.712 | 0.117 | 0.000 | 0.002 | 0.026 | 0.004 | 0.000 |
| fcn_rf1 | 0.006 | 0.234 | 0.661 | 0.091 | 0.000 | 0.001 | 0.007 | 0.001 | 0.000 |
| fcn_rf63 | 0.037 | 0.171 | 0.652 | 0.125 | 0.000 | 0.000 | 0.014 | 0.000 | 0.000 |
| segformer | 0.058 | 0.249 | 0.482 | 0.172 | 0.003 | 0.003 | 0.024 | 0.010 | 0.000 |

**fn_share**

| model | barren | water | tidal_flat | seasonal_water | built_up | other_land | coastal_forest | cropland | herbaceous_wetland | salt_marsh |
|---|---|---|---|---|---|---|---|---|---|---|
| knn | 0.418 | 0.017 | 0.175 | 0.390 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| logreg | 0.840 | 0.012 | 0.028 | 0.057 | 0.000 | 0.000 | 0.063 | 0.000 | 0.000 | 0.000 |
| pixel_mlp | 0.622 | 0.003 | 0.004 | 0.010 | 0.000 | 0.247 | 0.113 | 0.000 | 0.000 | 0.000 |
| mlp_h128-64 | 0.714 | 0.006 | 0.140 | 0.139 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| mlp_h128-64_bn_do0.1 | 0.816 | 0.004 | 0.093 | 0.032 | 0.000 | 0.056 | 0.000 | 0.000 | 0.000 | 0.000 |
| fcn_rf1 | 0.890 | 0.001 | 0.055 | 0.021 | 0.000 | 0.034 | 0.000 | 0.000 | 0.000 | 0.000 |
| fcn_rf63 | 0.496 | 0.002 | 0.311 | 0.189 | 0.000 | 0.001 | 0.000 | 0.000 | 0.000 | 0.000 |
| segformer | 0.540 | 0.005 | 0.111 | 0.339 | 0.000 | 0.001 | 0.005 | 0.000 | 0.000 | 0.000 |

label pixels per class (seg models, all chips): barren 1,341,124, water 997,447, tidal_flat 790,861, seasonal_water 166,828, built_up 17,395, other_land 8,055, coastal_forest 592, cropland 487, herbaceous_wetland 3

### unseen_all11, saloum: what is confused with mangrove (mean over seeds)

fp_rate = share of the class's pixels predicted mangrove; fp_share = share of all false mangrove; fn_share = share of missed mangrove predicted as the class.

**fp_rate**

| model | water | other_land | cropland | seasonal_water | coastal_forest | herbaceous_wetland | barren | built_up | tidal_flat | salt_marsh |
|---|---|---|---|---|---|---|---|---|---|---|
| knn | 0.010 | 0.065 | 0.003 | 0.477 | 0.072 | 0.388 | 0.101 | 0.022 | 0.040 | 1.000 |
| logreg | 0.000 | 0.001 | 0.000 | 0.059 | 0.000 | 0.082 | 0.001 | 0.000 | 0.003 | 0.000 |
| pixel_mlp | 0.003 | 0.004 | 0.000 | 0.235 | 0.001 | 0.202 | 0.021 | 0.001 | 0.014 | 0.500 |
| mlp_h128-64 | 0.001 | 0.001 | 0.000 | 0.097 | 0.002 | 0.142 | 0.000 | 0.001 | 0.009 | 0.762 |
| mlp_h128-64_bn_do0.1 | 0.001 | 0.001 | 0.000 | 0.049 | 0.001 | 0.081 | 0.000 | 0.000 | 0.005 | 0.048 |
| fcn_rf1 | 0.000 | 0.001 | 0.000 | 0.035 | 0.001 | 0.046 | 0.001 | 0.000 | 0.003 | 0.190 |
| fcn_rf63 | 0.001 | 0.002 | 0.000 | 0.114 | 0.002 | 0.133 | 0.002 | 0.000 | 0.007 | 0.000 |
| segformer | 0.000 | 0.001 | 0.000 | 0.062 | 0.003 | 0.098 | 0.001 | 0.000 | 0.002 | 0.000 |

**fp_share**

| model | water | other_land | cropland | seasonal_water | coastal_forest | herbaceous_wetland | barren | built_up | tidal_flat | salt_marsh |
|---|---|---|---|---|---|---|---|---|---|---|
| knn | 0.032 | 0.176 | 0.004 | 0.456 | 0.045 | 0.238 | 0.034 | 0.007 | 0.008 | 0.000 |
| logreg | 0.009 | 0.017 | 0.000 | 0.506 | 0.000 | 0.459 | 0.002 | 0.001 | 0.005 | 0.000 |
| pixel_mlp | 0.018 | 0.042 | 0.000 | 0.546 | 0.003 | 0.367 | 0.016 | 0.002 | 0.006 | 0.000 |
| mlp_h128-64 | 0.020 | 0.016 | 0.000 | 0.483 | 0.006 | 0.463 | 0.001 | 0.001 | 0.010 | 0.000 |
| mlp_h128-64_bn_do0.1 | 0.018 | 0.018 | 0.000 | 0.444 | 0.005 | 0.505 | 0.001 | 0.001 | 0.009 | 0.000 |
| fcn_rf1 | 0.025 | 0.041 | 0.000 | 0.465 | 0.009 | 0.444 | 0.002 | 0.001 | 0.013 | 0.000 |
| fcn_rf63 | 0.018 | 0.032 | 0.000 | 0.519 | 0.008 | 0.410 | 0.003 | 0.000 | 0.008 | 0.000 |
| segformer | 0.007 | 0.018 | 0.000 | 0.478 | 0.012 | 0.478 | 0.002 | 0.001 | 0.004 | 0.000 |

**fn_share**

| model | water | other_land | cropland | seasonal_water | coastal_forest | herbaceous_wetland | barren | built_up | tidal_flat | salt_marsh |
|---|---|---|---|---|---|---|---|---|---|---|
| knn | 0.184 | 0.062 | 0.048 | 0.345 | 0.077 | 0.000 | 0.027 | 0.035 | 0.220 | 0.001 |
| logreg | 0.050 | 0.032 | 0.318 | 0.475 | 0.109 | 0.000 | 0.001 | 0.001 | 0.014 | 0.000 |
| pixel_mlp | 0.028 | 0.118 | 0.055 | 0.135 | 0.335 | 0.105 | 0.080 | 0.004 | 0.138 | 0.002 |
| mlp_h128-64 | 0.009 | 0.115 | 0.020 | 0.705 | 0.046 | 0.000 | 0.041 | 0.014 | 0.051 | 0.000 |
| mlp_h128-64_bn_do0.1 | 0.017 | 0.051 | 0.203 | 0.649 | 0.024 | 0.015 | 0.015 | 0.005 | 0.022 | 0.000 |
| fcn_rf1 | 0.015 | 0.027 | 0.233 | 0.622 | 0.044 | 0.026 | 0.009 | 0.002 | 0.021 | 0.000 |
| fcn_rf63 | 0.093 | 0.092 | 0.246 | 0.355 | 0.071 | 0.000 | 0.040 | 0.012 | 0.091 | 0.000 |
| segformer | 0.005 | 0.078 | 0.055 | 0.467 | 0.079 | 0.011 | 0.061 | 0.009 | 0.235 | 0.001 |

label pixels per class (seg models, all chips): water 824,755, other_land 736,938, cropland 417,595, seasonal_water 252,165, coastal_forest 164,012, herbaceous_wetland 161,466, barren 92,120, built_up 85,143, tidal_flat 52,250, salt_marsh 7

### unseen_no_mexpac, baja_north: what is confused with mangrove (mean over seeds)

fp_rate = share of the class's pixels predicted mangrove; fp_share = share of all false mangrove; fn_share = share of missed mangrove predicted as the class.

**fp_rate**

| model | water | barren | other_land | seasonal_water | tidal_flat | herbaceous_wetland | coastal_forest | built_up | salt_marsh |
|---|---|---|---|---|---|---|---|---|---|
| logreg | 0.001 | 0.005 | 0.000 | 0.021 | 0.023 | 0.022 | 0.088 | 0.000 | 0.833 |
| mlp_h128-64_bn_do0.1 | 0.001 | 0.003 | 0.003 | 0.010 | 0.017 | 0.001 | 0.130 | 0.002 | 0.375 |
| fcn_rf1 | 0.001 | 0.029 | 0.014 | 0.019 | 0.026 | 0.003 | 0.101 | 0.002 | 0.625 |

**fp_share**

| model | water | barren | other_land | seasonal_water | tidal_flat | herbaceous_wetland | coastal_forest | built_up | salt_marsh |
|---|---|---|---|---|---|---|---|---|---|
| logreg | 0.145 | 0.108 | 0.015 | 0.244 | 0.327 | 0.028 | 0.131 | 0.000 | 0.001 |
| mlp_h128-64_bn_do0.1 | 0.082 | 0.181 | 0.127 | 0.175 | 0.236 | 0.006 | 0.192 | 0.002 | 0.000 |
| fcn_rf1 | 0.058 | 0.382 | 0.175 | 0.149 | 0.164 | 0.004 | 0.068 | 0.001 | 0.000 |

**fn_share**

| model | water | barren | other_land | seasonal_water | tidal_flat | herbaceous_wetland | coastal_forest | built_up | salt_marsh | cropland |
|---|---|---|---|---|---|---|---|---|---|---|
| logreg | 0.073 | 0.001 | 0.077 | 0.010 | 0.073 | 0.000 | 0.011 | 0.002 | 0.753 | 0.001 |
| mlp_h128-64_bn_do0.1 | 0.014 | 0.021 | 0.039 | 0.006 | 0.186 | 0.000 | 0.002 | 0.032 | 0.699 | 0.000 |
| fcn_rf1 | 0.013 | 0.028 | 0.042 | 0.007 | 0.173 | 0.038 | 0.004 | 0.030 | 0.665 | 0.000 |

label pixels per class (seg models, all chips): water 1,601,057, barren 840,909, other_land 779,611, seasonal_water 376,605, tidal_flat 192,237, herbaceous_wetland 28,305, coastal_forest 23,091, built_up 6,690, salt_marsh 8

### unseen_no_mexpac, nz_northland: what is confused with mangrove (mean over seeds)

fp_rate = share of the class's pixels predicted mangrove; fp_share = share of all false mangrove; fn_share = share of missed mangrove predicted as the class.

**fp_rate**

| model | coastal_forest | other_land | water | tidal_flat | built_up | cropland | herbaceous_wetland | salt_marsh | barren | seasonal_water |
|---|---|---|---|---|---|---|---|---|---|---|
| logreg | 0.001 | 0.000 | 0.000 | 0.001 | 0.000 | 0.000 | 0.002 | 0.001 | 0.000 | 0.011 |
| mlp_h128-64_bn_do0.1 | 0.013 | 0.000 | 0.001 | 0.002 | 0.003 | 0.000 | 0.005 | 0.006 | 0.000 | 0.048 |
| fcn_rf1 | 0.047 | 0.000 | 0.003 | 0.009 | 0.014 | 0.000 | 0.024 | 0.031 | 0.006 | 0.136 |

**fp_share**

| model | coastal_forest | other_land | water | tidal_flat | built_up | cropland | herbaceous_wetland | salt_marsh | barren | seasonal_water |
|---|---|---|---|---|---|---|---|---|---|---|
| logreg | 0.662 | 0.000 | 0.052 | 0.190 | 0.008 | 0.000 | 0.029 | 0.012 | 0.000 | 0.047 |
| mlp_h128-64_bn_do0.1 | 0.817 | 0.001 | 0.050 | 0.061 | 0.013 | 0.000 | 0.015 | 0.008 | 0.000 | 0.035 |
| fcn_rf1 | 0.902 | 0.005 | 0.022 | 0.038 | 0.005 | 0.000 | 0.007 | 0.005 | 0.000 | 0.016 |

**fn_share**

| model | coastal_forest | other_land | water | tidal_flat | built_up | cropland | herbaceous_wetland | salt_marsh | barren | seasonal_water |
|---|---|---|---|---|---|---|---|---|---|---|
| logreg | 0.317 | 0.196 | 0.002 | 0.122 | 0.001 | 0.002 | 0.289 | 0.010 | 0.000 | 0.062 |
| mlp_h128-64_bn_do0.1 | 0.105 | 0.053 | 0.000 | 0.102 | 0.001 | 0.000 | 0.394 | 0.294 | 0.000 | 0.051 |
| fcn_rf1 | 0.045 | 0.131 | 0.001 | 0.056 | 0.001 | 0.000 | 0.613 | 0.142 | 0.002 | 0.009 |

label pixels per class (seg models, all chips): coastal_forest 1,507,818, other_land 1,437,609, water 538,337, tidal_flat 388,984, built_up 39,091, cropland 31,757, herbaceous_wetland 27,819, salt_marsh 14,353, barren 8,796, seasonal_water 8,614

### unseen_no_mexpac, qeshm: what is confused with mangrove (mean over seeds)

fp_rate = share of the class's pixels predicted mangrove; fp_share = share of all false mangrove; fn_share = share of missed mangrove predicted as the class.

**fp_rate**

| model | barren | water | tidal_flat | seasonal_water | built_up | other_land | coastal_forest | cropland | herbaceous_wetland |
|---|---|---|---|---|---|---|---|---|---|
| logreg | 0.000 | 0.000 | 0.002 | 0.002 | 0.000 | 0.000 | 0.009 | 0.000 | 0.000 |
| mlp_h128-64_bn_do0.1 | 0.000 | 0.004 | 0.012 | 0.013 | 0.000 | 0.003 | 0.087 | 0.023 | 0.000 |
| fcn_rf1 | 0.001 | 0.001 | 0.007 | 0.011 | 0.000 | 0.002 | 0.042 | 0.012 | 0.000 |

**fp_share**

| model | barren | water | tidal_flat | seasonal_water | built_up | other_land | coastal_forest | cropland | herbaceous_wetland |
|---|---|---|---|---|---|---|---|---|---|
| logreg | 0.032 | 0.195 | 0.607 | 0.163 | 0.000 | 0.001 | 0.002 | 0.000 | 0.000 |
| mlp_h128-64_bn_do0.1 | 0.012 | 0.096 | 0.453 | 0.095 | 0.000 | 0.002 | 0.006 | 0.003 | 0.000 |
| fcn_rf1 | 0.126 | 0.278 | 0.426 | 0.168 | 0.000 | 0.001 | 0.002 | 0.000 | 0.000 |

**fn_share**

| model | barren | water | tidal_flat | seasonal_water | built_up | other_land | coastal_forest | cropland | herbaceous_wetland | salt_marsh |
|---|---|---|---|---|---|---|---|---|---|---|
| logreg | 0.100 | 0.016 | 0.015 | 0.006 | 0.000 | 0.010 | 0.784 | 0.033 | 0.000 | 0.036 |
| mlp_h128-64_bn_do0.1 | 0.398 | 0.001 | 0.433 | 0.003 | 0.079 | 0.001 | 0.000 | 0.000 | 0.000 | 0.086 |
| fcn_rf1 | 0.286 | 0.008 | 0.199 | 0.018 | 0.148 | 0.010 | 0.003 | 0.001 | 0.063 | 0.264 |

label pixels per class (seg models, all chips): barren 1,341,124, water 997,447, tidal_flat 790,861, seasonal_water 166,828, built_up 17,395, other_land 8,055, coastal_forest 592, cropland 487, herbaceous_wetland 3

### unseen_no_mexpac, saloum: what is confused with mangrove (mean over seeds)

fp_rate = share of the class's pixels predicted mangrove; fp_share = share of all false mangrove; fn_share = share of missed mangrove predicted as the class.

**fp_rate**

| model | water | other_land | cropland | seasonal_water | coastal_forest | herbaceous_wetland | barren | built_up | tidal_flat | salt_marsh |
|---|---|---|---|---|---|---|---|---|---|---|
| logreg | 0.000 | 0.000 | 0.000 | 0.031 | 0.000 | 0.041 | 0.001 | 0.000 | 0.001 | 0.000 |
| mlp_h128-64_bn_do0.1 | 0.000 | 0.000 | 0.000 | 0.020 | 0.000 | 0.031 | 0.000 | 0.000 | 0.003 | 0.286 |
| fcn_rf1 | 0.000 | 0.000 | 0.000 | 0.034 | 0.000 | 0.027 | 0.000 | 0.000 | 0.003 | 0.143 |

**fp_share**

| model | water | other_land | cropland | seasonal_water | coastal_forest | herbaceous_wetland | barren | built_up | tidal_flat | salt_marsh |
|---|---|---|---|---|---|---|---|---|---|---|
| logreg | 0.007 | 0.019 | 0.000 | 0.498 | 0.000 | 0.469 | 0.004 | 0.000 | 0.003 | 0.000 |
| mlp_h128-64_bn_do0.1 | 0.023 | 0.017 | 0.000 | 0.439 | 0.004 | 0.501 | 0.001 | 0.001 | 0.015 | 0.000 |
| fcn_rf1 | 0.039 | 0.008 | 0.000 | 0.597 | 0.003 | 0.304 | 0.002 | 0.001 | 0.044 | 0.001 |

**fn_share**

| model | water | other_land | cropland | seasonal_water | coastal_forest | herbaceous_wetland | barren | built_up | tidal_flat | salt_marsh |
|---|---|---|---|---|---|---|---|---|---|---|
| logreg | 0.021 | 0.008 | 0.406 | 0.358 | 0.204 | 0.000 | 0.000 | 0.000 | 0.002 | 0.000 |
| mlp_h128-64_bn_do0.1 | 0.006 | 0.018 | 0.080 | 0.641 | 0.072 | 0.167 | 0.008 | 0.002 | 0.005 | 0.000 |
| fcn_rf1 | 0.006 | 0.013 | 0.098 | 0.628 | 0.011 | 0.235 | 0.003 | 0.001 | 0.004 | 0.000 |

label pixels per class (seg models, all chips): water 824,755, other_land 736,938, cropland 417,595, seasonal_water 252,165, coastal_forest 164,012, herbaceous_wetland 161,466, barren 92,120, built_up 85,143, tidal_flat 52,250, salt_marsh 7
