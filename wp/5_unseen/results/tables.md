### unseen_all11: mangrove_iou (mean ± std over seeds)

| model | seeds | baja_north | qeshm | nz_northland | saloum |
|---|---|---|---|---|---|
| logreg | 1 | 0.841 | 0.825 | 0.551 | 0.932 |
| pixel_mlp | 1 | 0.844 | 0.423 | 0.397 | 0.937 |
| mlp_h128-64 | 1 | 0.873 | 0.823 | 0.579 | 0.957 |
| mlp_h128-64_bn_do0.1 | 1 | 0.866 | 0.739 | 0.582 | 0.956 |
| fcn_rf1 | 1 | 0.877 | 0.808 | 0.472 | 0.927 |
| fcn_rf63 | 1 | 0.862 | 0.825 | 0.491 | 0.937 |
| segformer | 1 | 0.854 | 0.848 | 0.400 | 0.954 |

### unseen_all11: balanced_accuracy (mean ± std over seeds)

| model | seeds | baja_north | qeshm | nz_northland | saloum |
|---|---|---|---|---|---|
| logreg | 1 | 0.958 | 0.915 | 0.779 | 0.970 |
| pixel_mlp | 1 | 0.941 | 0.722 | 0.760 | 0.977 |
| mlp_h128-64 | 1 | 0.958 | 0.912 | 0.813 | 0.982 |
| mlp_h128-64_bn_do0.1 | 1 | 0.948 | 0.870 | 0.804 | 0.982 |
| fcn_rf1 | 1 | 0.952 | 0.905 | 0.811 | 0.964 |
| fcn_rf63 | 1 | 0.945 | 0.913 | 0.776 | 0.978 |
| segformer | 1 | 0.936 | 0.926 | 0.746 | 0.980 |

### pooled_all11: mangrove_iou (mean ± std over seeds)

| model | seeds | mean of regions | everglades | jamaica | mahakam | matang | mekong | mexico_pacific | niger_delta | papua | para | rufiji | sundarbans |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| logreg | 1 | 0.889 | 0.933 | 0.706 | 0.853 | 0.957 | 0.887 | 0.915 | 0.980 | 0.846 | 0.955 | 0.796 | 0.951 |
| pixel_mlp | 1 | 0.904 | 0.944 | 0.749 | 0.885 | 0.963 | 0.891 | 0.930 | 0.979 | 0.889 | 0.949 | 0.786 | 0.974 |
| mlp_h128-64 | 1 | 0.892 | 0.945 | 0.737 | 0.813 | 0.962 | 0.874 | 0.923 | 0.981 | 0.872 | 0.955 | 0.785 | 0.963 |
| mlp_h128-64_bn_do0.1 | 1 | 0.902 | 0.947 | 0.779 | 0.865 | 0.969 | 0.882 | 0.935 | 0.978 | 0.870 | 0.956 | 0.769 | 0.970 |
| fcn_rf1 | 1 | 0.904 | 0.949 | 0.782 | 0.868 | 0.963 | 0.883 | 0.936 | 0.979 | 0.866 | 0.954 | 0.795 | 0.972 |
| fcn_rf63 | 1 | 0.907 | 0.957 | 0.779 | 0.881 | 0.970 | 0.882 | 0.935 | 0.980 | 0.875 | 0.958 | 0.788 | 0.972 |
| segformer | 1 | 0.903 | 0.947 | 0.774 | 0.879 | 0.968 | 0.895 | 0.937 | 0.979 | 0.862 | 0.959 | 0.767 | 0.973 |

### pooled_all11: balanced_accuracy (mean ± std over seeds)

| model | seeds | mean of regions | everglades | jamaica | mahakam | matang | mekong | mexico_pacific | niger_delta | papua | para | rufiji | sundarbans |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| logreg | 1 | 0.954 | 0.960 | 0.931 | 0.935 | 0.989 | 0.931 | 0.979 | 0.981 | 0.941 | 0.977 | 0.895 | 0.971 |
| pixel_mlp | 1 | 0.958 | 0.968 | 0.925 | 0.951 | 0.986 | 0.934 | 0.979 | 0.980 | 0.965 | 0.975 | 0.889 | 0.985 |
| mlp_h128-64 | 1 | 0.954 | 0.970 | 0.923 | 0.910 | 0.988 | 0.933 | 0.975 | 0.986 | 0.956 | 0.978 | 0.891 | 0.980 |
| mlp_h128-64_bn_do0.1 | 1 | 0.954 | 0.973 | 0.913 | 0.936 | 0.989 | 0.935 | 0.975 | 0.986 | 0.946 | 0.978 | 0.883 | 0.983 |
| fcn_rf1 | 1 | 0.955 | 0.973 | 0.913 | 0.938 | 0.987 | 0.936 | 0.976 | 0.987 | 0.942 | 0.977 | 0.896 | 0.985 |
| fcn_rf63 | 1 | 0.957 | 0.977 | 0.917 | 0.945 | 0.990 | 0.933 | 0.977 | 0.987 | 0.949 | 0.979 | 0.893 | 0.985 |
| segformer | 1 | 0.954 | 0.972 | 0.904 | 0.943 | 0.986 | 0.940 | 0.975 | 0.984 | 0.939 | 0.979 | 0.883 | 0.985 |

### unseen_all11, baja_north: what is confused with mangrove (mean over seeds)

fp_rate = share of the class's pixels predicted mangrove; fp_share = share of all false mangrove; fn_share = share of missed mangrove predicted as the class.

**fp_rate**

| model | water | barren | other_land | seasonal_water | tidal_flat | herbaceous_wetland | coastal_forest | built_up | salt_marsh |
|---|---|---|---|---|---|---|---|---|---|
| logreg | 0.002 | 0.022 | 0.014 | 0.062 | 0.037 | 0.049 | 0.590 | 0.012 | 1.000 |
| pixel_mlp | 0.000 | 0.005 | 0.016 | 0.016 | 0.012 | 0.008 | 0.592 | 0.015 | 1.000 |
| mlp_h128-64 | 0.001 | 0.003 | 0.012 | 0.030 | 0.029 | 0.029 | 0.474 | 0.007 | 0.625 |
| mlp_h128-64_bn_do0.1 | 0.000 | 0.002 | 0.011 | 0.007 | 0.007 | 0.005 | 0.666 | 0.010 | 0.000 |
| fcn_rf1 | 0.000 | 0.002 | 0.009 | 0.012 | 0.011 | 0.009 | 0.477 | 0.001 | 0.000 |
| fcn_rf63 | 0.000 | 0.002 | 0.012 | 0.004 | 0.005 | 0.006 | 0.614 | 0.006 | 0.000 |
| segformer | 0.000 | 0.001 | 0.006 | 0.002 | 0.003 | 0.005 | 0.482 | 0.001 | 0.000 |

**fp_share**

| model | water | barren | other_land | seasonal_water | tidal_flat | herbaceous_wetland | coastal_forest | built_up | salt_marsh |
|---|---|---|---|---|---|---|---|---|---|
| logreg | 0.037 | 0.237 | 0.142 | 0.299 | 0.093 | 0.018 | 0.175 | 0.001 | 0.000 |
| pixel_mlp | 0.019 | 0.099 | 0.319 | 0.153 | 0.058 | 0.006 | 0.343 | 0.003 | 0.000 |
| mlp_h128-64 | 0.042 | 0.066 | 0.219 | 0.264 | 0.130 | 0.020 | 0.258 | 0.001 | 0.000 |
| mlp_h128-64_bn_do0.1 | 0.017 | 0.060 | 0.282 | 0.088 | 0.045 | 0.005 | 0.500 | 0.002 | 0.000 |
| fcn_rf1 | 0.028 | 0.069 | 0.260 | 0.164 | 0.077 | 0.009 | 0.394 | 0.000 | 0.000 |
| fcn_rf63 | 0.007 | 0.053 | 0.338 | 0.059 | 0.034 | 0.006 | 0.501 | 0.001 | 0.000 |
| segformer | 0.009 | 0.036 | 0.255 | 0.047 | 0.032 | 0.008 | 0.614 | 0.000 | 0.000 |

**fn_share**

| model | water | barren | other_land | seasonal_water | tidal_flat | herbaceous_wetland | coastal_forest | built_up | salt_marsh | cropland |
|---|---|---|---|---|---|---|---|---|---|---|
| logreg | 0.061 | 0.165 | 0.125 | 0.200 | 0.441 | 0.000 | 0.002 | 0.000 | 0.004 | 0.001 |
| pixel_mlp | 0.062 | 0.162 | 0.037 | 0.096 | 0.636 | 0.000 | 0.006 | 0.000 | 0.001 | 0.000 |
| mlp_h128-64 | 0.009 | 0.245 | 0.119 | 0.062 | 0.559 | 0.000 | 0.000 | 0.001 | 0.004 | 0.000 |
| mlp_h128-64_bn_do0.1 | 0.003 | 0.168 | 0.079 | 0.124 | 0.617 | 0.000 | 0.001 | 0.001 | 0.008 | 0.000 |
| fcn_rf1 | 0.005 | 0.203 | 0.102 | 0.202 | 0.443 | 0.000 | 0.002 | 0.000 | 0.042 | 0.000 |
| fcn_rf63 | 0.009 | 0.154 | 0.069 | 0.098 | 0.642 | 0.000 | 0.003 | 0.000 | 0.024 | 0.000 |
| segformer | 0.026 | 0.116 | 0.081 | 0.209 | 0.544 | 0.000 | 0.005 | 0.001 | 0.019 | 0.000 |

label pixels per class (seg models, all chips): water 1,601,057, barren 840,909, other_land 779,611, seasonal_water 376,605, tidal_flat 192,237, herbaceous_wetland 28,305, coastal_forest 23,091, built_up 6,690, salt_marsh 8

### unseen_all11, nz_northland: what is confused with mangrove (mean over seeds)

fp_rate = share of the class's pixels predicted mangrove; fp_share = share of all false mangrove; fn_share = share of missed mangrove predicted as the class.

**fp_rate**

| model | coastal_forest | other_land | water | tidal_flat | built_up | cropland | herbaceous_wetland | salt_marsh | barren | seasonal_water |
|---|---|---|---|---|---|---|---|---|---|---|
| logreg | 0.004 | 0.000 | 0.001 | 0.003 | 0.001 | 0.000 | 0.006 | 0.004 | 0.000 | 0.031 |
| pixel_mlp | 0.191 | 0.002 | 0.002 | 0.001 | 0.017 | 0.000 | 0.053 | 0.033 | 0.000 | 0.089 |
| mlp_h128-64 | 0.037 | 0.000 | 0.003 | 0.015 | 0.001 | 0.000 | 0.009 | 0.031 | 0.000 | 0.130 |
| mlp_h128-64_bn_do0.1 | 0.021 | 0.000 | 0.002 | 0.003 | 0.010 | 0.000 | 0.011 | 0.013 | 0.000 | 0.080 |
| fcn_rf1 | 0.152 | 0.011 | 0.008 | 0.028 | 0.127 | 0.001 | 0.171 | 0.115 | 0.049 | 0.414 |
| fcn_rf63 | 0.063 | 0.000 | 0.003 | 0.012 | 0.001 | 0.000 | 0.014 | 0.032 | 0.003 | 0.162 |
| segformer | 0.141 | 0.000 | 0.001 | 0.001 | 0.000 | 0.000 | 0.003 | 0.003 | 0.000 | 0.050 |

**fp_share**

| model | coastal_forest | other_land | water | tidal_flat | built_up | cropland | herbaceous_wetland | salt_marsh | barren | seasonal_water |
|---|---|---|---|---|---|---|---|---|---|---|
| logreg | 0.773 | 0.000 | 0.044 | 0.122 | 0.003 | 0.000 | 0.019 | 0.007 | 0.000 | 0.031 |
| pixel_mlp | 0.976 | 0.008 | 0.003 | 0.002 | 0.002 | 0.000 | 0.005 | 0.002 | 0.000 | 0.003 |
| mlp_h128-64 | 0.853 | 0.000 | 0.028 | 0.091 | 0.000 | 0.000 | 0.004 | 0.007 | 0.000 | 0.017 |
| mlp_h128-64_bn_do0.1 | 0.894 | 0.003 | 0.025 | 0.034 | 0.011 | 0.000 | 0.008 | 0.005 | 0.000 | 0.020 |
| fcn_rf1 | 0.831 | 0.057 | 0.016 | 0.040 | 0.018 | 0.000 | 0.017 | 0.006 | 0.002 | 0.013 |
| fcn_rf63 | 0.917 | 0.001 | 0.014 | 0.046 | 0.000 | 0.000 | 0.004 | 0.004 | 0.000 | 0.013 |
| segformer | 0.992 | 0.002 | 0.002 | 0.002 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.002 |

**fn_share**

| model | coastal_forest | other_land | water | tidal_flat | built_up | cropland | herbaceous_wetland | salt_marsh | barren | seasonal_water |
|---|---|---|---|---|---|---|---|---|---|---|
| logreg | 0.254 | 0.547 | 0.002 | 0.111 | 0.000 | 0.000 | 0.085 | 0.000 | 0.000 | 0.001 |
| pixel_mlp | 0.109 | 0.219 | 0.006 | 0.612 | 0.000 | 0.000 | 0.027 | 0.000 | 0.002 | 0.025 |
| mlp_h128-64 | 0.078 | 0.599 | 0.000 | 0.033 | 0.006 | 0.000 | 0.263 | 0.000 | 0.009 | 0.012 |
| mlp_h128-64_bn_do0.1 | 0.271 | 0.166 | 0.000 | 0.127 | 0.001 | 0.017 | 0.212 | 0.199 | 0.000 | 0.007 |
| fcn_rf1 | 0.152 | 0.066 | 0.003 | 0.059 | 0.001 | 0.000 | 0.656 | 0.064 | 0.000 | 0.000 |
| fcn_rf63 | 0.115 | 0.113 | 0.001 | 0.046 | 0.001 | 0.001 | 0.292 | 0.430 | 0.000 | 0.001 |
| segformer | 0.138 | 0.131 | 0.001 | 0.101 | 0.002 | 0.000 | 0.432 | 0.187 | 0.001 | 0.007 |

label pixels per class (seg models, all chips): coastal_forest 1,507,818, other_land 1,437,609, water 538,337, tidal_flat 388,984, built_up 39,091, cropland 31,757, herbaceous_wetland 27,819, salt_marsh 14,353, barren 8,796, seasonal_water 8,614

### unseen_all11, qeshm: what is confused with mangrove (mean over seeds)

fp_rate = share of the class's pixels predicted mangrove; fp_share = share of all false mangrove; fn_share = share of missed mangrove predicted as the class.

**fp_rate**

| model | barren | water | tidal_flat | seasonal_water | built_up | other_land | coastal_forest | cropland | herbaceous_wetland |
|---|---|---|---|---|---|---|---|---|---|
| logreg | 0.000 | 0.001 | 0.005 | 0.003 | 0.000 | 0.001 | 0.088 | 0.015 | 0.000 |
| pixel_mlp | 0.000 | 0.029 | 0.095 | 0.018 | 0.000 | 0.001 | 0.059 | 0.000 | 0.000 |
| mlp_h128-64 | 0.000 | 0.000 | 0.001 | 0.001 | 0.000 | 0.001 | 0.061 | 0.008 | 0.000 |
| mlp_h128-64_bn_do0.1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.057 | 0.010 | 0.000 |
| fcn_rf1 | 0.000 | 0.001 | 0.004 | 0.003 | 0.000 | 0.001 | 0.105 | 0.010 | 0.000 |
| fcn_rf63 | 0.000 | 0.000 | 0.001 | 0.001 | 0.000 | 0.000 | 0.039 | 0.000 | 0.000 |
| segformer | 0.000 | 0.002 | 0.005 | 0.006 | 0.003 | 0.001 | 0.095 | 0.033 | 0.000 |

**fp_share**

| model | barren | water | tidal_flat | seasonal_water | built_up | other_land | coastal_forest | cropland | herbaceous_wetland |
|---|---|---|---|---|---|---|---|---|---|
| logreg | 0.005 | 0.221 | 0.670 | 0.092 | 0.000 | 0.001 | 0.008 | 0.001 | 0.000 |
| pixel_mlp | 0.002 | 0.267 | 0.702 | 0.028 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| mlp_h128-64 | 0.004 | 0.126 | 0.701 | 0.127 | 0.000 | 0.006 | 0.031 | 0.003 | 0.000 |
| mlp_h128-64_bn_do0.1 | 0.004 | 0.045 | 0.714 | 0.157 | 0.000 | 0.006 | 0.064 | 0.009 | 0.000 |
| fcn_rf1 | 0.013 | 0.164 | 0.701 | 0.107 | 0.000 | 0.002 | 0.013 | 0.001 | 0.000 |
| fcn_rf63 | 0.097 | 0.068 | 0.686 | 0.134 | 0.000 | 0.001 | 0.014 | 0.000 | 0.000 |
| segformer | 0.050 | 0.237 | 0.546 | 0.146 | 0.008 | 0.001 | 0.008 | 0.002 | 0.000 |

**fn_share**

| model | barren | water | tidal_flat | seasonal_water | built_up | other_land | coastal_forest | cropland | herbaceous_wetland | salt_marsh |
|---|---|---|---|---|---|---|---|---|---|---|
| logreg | 0.854 | 0.012 | 0.029 | 0.092 | 0.000 | 0.000 | 0.014 | 0.000 | 0.000 | 0.000 |
| pixel_mlp | 0.250 | 0.001 | 0.001 | 0.007 | 0.000 | 0.742 | 0.000 | 0.000 | 0.000 | 0.000 |
| mlp_h128-64 | 0.769 | 0.004 | 0.115 | 0.112 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| mlp_h128-64_bn_do0.1 | 0.739 | 0.000 | 0.246 | 0.012 | 0.000 | 0.002 | 0.000 | 0.000 | 0.000 | 0.000 |
| fcn_rf1 | 0.857 | 0.000 | 0.090 | 0.020 | 0.000 | 0.032 | 0.000 | 0.000 | 0.000 | 0.000 |
| fcn_rf63 | 0.717 | 0.001 | 0.142 | 0.137 | 0.000 | 0.003 | 0.000 | 0.000 | 0.000 | 0.000 |
| segformer | 0.459 | 0.005 | 0.058 | 0.463 | 0.000 | 0.002 | 0.013 | 0.000 | 0.000 | 0.000 |

label pixels per class (seg models, all chips): barren 1,341,124, water 997,447, tidal_flat 790,861, seasonal_water 166,828, built_up 17,395, other_land 8,055, coastal_forest 592, cropland 487, herbaceous_wetland 3

### unseen_all11, saloum: what is confused with mangrove (mean over seeds)

fp_rate = share of the class's pixels predicted mangrove; fp_share = share of all false mangrove; fn_share = share of missed mangrove predicted as the class.

**fp_rate**

| model | water | other_land | cropland | seasonal_water | coastal_forest | herbaceous_wetland | barren | built_up | tidal_flat | salt_marsh |
|---|---|---|---|---|---|---|---|---|---|---|
| logreg | 0.001 | 0.001 | 0.000 | 0.079 | 0.000 | 0.097 | 0.001 | 0.000 | 0.004 |  |
| pixel_mlp | 0.003 | 0.006 | 0.000 | 0.166 | 0.003 | 0.183 | 0.005 | 0.003 | 0.015 |  |
| mlp_h128-64 | 0.001 | 0.001 | 0.000 | 0.064 | 0.001 | 0.108 | 0.000 | 0.000 | 0.008 | 0.714 |
| mlp_h128-64_bn_do0.1 | 0.001 | 0.001 | 0.000 | 0.078 | 0.002 | 0.099 | 0.000 | 0.001 | 0.009 | 0.000 |
| fcn_rf1 | 0.000 | 0.000 | 0.000 | 0.014 | 0.000 | 0.022 | 0.000 | 0.000 | 0.001 | 0.000 |
| fcn_rf63 | 0.003 | 0.003 | 0.000 | 0.211 | 0.003 | 0.223 | 0.003 | 0.001 | 0.012 | 0.000 |
| segformer | 0.000 | 0.001 | 0.000 | 0.056 | 0.002 | 0.104 | 0.001 | 0.000 | 0.002 | 0.000 |

**fp_share**

| model | water | other_land | cropland | seasonal_water | coastal_forest | herbaceous_wetland | barren | built_up | tidal_flat | salt_marsh |
|---|---|---|---|---|---|---|---|---|---|---|
| logreg | 0.011 | 0.014 | 0.000 | 0.538 | 0.000 | 0.428 | 0.002 | 0.001 | 0.005 | 0.000 |
| pixel_mlp | 0.026 | 0.052 | 0.000 | 0.520 | 0.006 | 0.377 | 0.006 | 0.004 | 0.010 | 0.000 |
| mlp_h128-64 | 0.019 | 0.011 | 0.000 | 0.458 | 0.004 | 0.495 | 0.001 | 0.001 | 0.011 | 0.000 |
| mlp_h128-64_bn_do0.1 | 0.028 | 0.026 | 0.000 | 0.508 | 0.010 | 0.414 | 0.001 | 0.001 | 0.012 | 0.000 |
| fcn_rf1 | 0.017 | 0.033 | 0.000 | 0.476 | 0.006 | 0.459 | 0.001 | 0.001 | 0.008 | 0.000 |
| fcn_rf63 | 0.022 | 0.023 | 0.000 | 0.559 | 0.005 | 0.379 | 0.003 | 0.001 | 0.007 | 0.000 |
| segformer | 0.004 | 0.013 | 0.000 | 0.445 | 0.008 | 0.523 | 0.004 | 0.000 | 0.002 | 0.000 |

**fn_share**

| model | water | other_land | cropland | seasonal_water | coastal_forest | herbaceous_wetland | barren | built_up | tidal_flat | salt_marsh |
|---|---|---|---|---|---|---|---|---|---|---|
| logreg | 0.072 | 0.039 | 0.083 | 0.619 | 0.173 | 0.000 | 0.001 | 0.002 | 0.012 | 0.000 |
| pixel_mlp | 0.047 | 0.250 | 0.008 | 0.055 | 0.118 | 0.005 | 0.136 | 0.005 | 0.375 | 0.000 |
| mlp_h128-64 | 0.000 | 0.135 | 0.038 | 0.719 | 0.033 | 0.000 | 0.029 | 0.011 | 0.035 | 0.000 |
| mlp_h128-64_bn_do0.1 | 0.007 | 0.030 | 0.184 | 0.713 | 0.026 | 0.000 | 0.016 | 0.007 | 0.017 | 0.000 |
| fcn_rf1 | 0.038 | 0.025 | 0.028 | 0.852 | 0.010 | 0.000 | 0.006 | 0.002 | 0.039 | 0.000 |
| fcn_rf63 | 0.019 | 0.140 | 0.003 | 0.484 | 0.100 | 0.000 | 0.072 | 0.026 | 0.157 | 0.000 |
| segformer | 0.011 | 0.106 | 0.003 | 0.414 | 0.085 | 0.031 | 0.019 | 0.008 | 0.321 | 0.002 |

label pixels per class (seg models, all chips): water 824,755, other_land 736,938, cropland 417,595, seasonal_water 252,165, coastal_forest 164,012, herbaceous_wetland 161,466, barren 92,120, built_up 85,143, tidal_flat 52,250, salt_marsh 7
