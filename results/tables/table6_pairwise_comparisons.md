**Pairwise comparisons of the models on each test set**

| Dataset | Comparison | Δ Macro-F1 [95% CI] | p (Holm) | Δ Macro AUROC [95% CI] | p (Holm) |
|---|---|---|---|---|---|
| MITDB | ResNet − ResNet + Transformer | -0.026 [-0.094, 0.026] | 1.000 | +0.019 [-0.034, 0.045] | 1.000 |
|  | ResNet − CNN + BiGRU | -0.041 [-0.100, 0.014] | 0.864 | +0.080 [-0.021, 0.136] | 1.000 |
|  | ResNet − ECGFounder | -0.028 [-0.120, 0.041] | 1.000 | -0.043 [-0.082, -0.013] | 0.048 |
|  | ResNet − CLEF | +0.087 [-0.007, 0.217] | 0.462 | +0.068 [-0.005, 0.152] | 0.355 |
|  | ResNet + Transformer − CNN + BiGRU | -0.015 [-0.076, 0.044] | 1.000 | +0.061 [0.002, 0.104] | 0.180 |
|  | ResNet + Transformer − ECGFounder | -0.001 [-0.087, 0.069] | 1.000 | -0.061 [-0.101, -0.005] | 0.084 |
|  | ResNet + Transformer − CLEF | +0.114 [0.022, 0.253] | 0.090 | +0.049 [-0.015, 0.150] | 0.500 |
|  | CNN + BiGRU − ECGFounder | +0.014 [-0.085, 0.102] | 1.000 | -0.123 [-0.192, -0.019] | < 0.001 |
|  | CNN + BiGRU − CLEF | +0.129 [0.048, 0.248] | < 0.001 | -0.012 [-0.094, 0.127] | 1.000 |
|  | ECGFounder − CLEF | +0.115 [0.002, 0.258] | 0.384 | +0.110 [0.057, 0.181] | < 0.001 |
| SVDB | ResNet − ResNet + Transformer | +0.005 [-0.039, 0.058] | 1.000 | +0.002 [-0.008, 0.021] | 1.000 |
|  | ResNet − CNN + BiGRU | +0.042 [-0.014, 0.100] | 1.000 | -0.001 [-0.009, 0.018] | 1.000 |
|  | ResNet − ECGFounder | +0.043 [-0.024, 0.182] | 1.000 | +0.033 [-0.002, 0.096] | 0.400 |
|  | ResNet − CLEF | +0.169 [0.031, 0.282] | 0.020 | +0.059 [0.013, 0.146] | 0.056 |
|  | ResNet + Transformer − CNN + BiGRU | +0.037 [-0.005, 0.070] | 0.408 | -0.003 [-0.010, 0.007] | 1.000 |
|  | ResNet + Transformer − ECGFounder | +0.037 [-0.032, 0.174] | 1.000 | +0.030 [-0.001, 0.085] | 0.390 |
|  | ResNet + Transformer − CLEF | +0.163 [0.038, 0.287] | 0.027 | +0.057 [0.013, 0.137] | 0.045 |
|  | CNN + BiGRU − ECGFounder | +0.001 [-0.059, 0.131] | 1.000 | +0.033 [-0.000, 0.085] | 0.371 |
|  | CNN + BiGRU − CLEF | +0.127 [0.021, 0.242] | 0.098 | +0.059 [0.018, 0.135] | 0.010 |
|  | ECGFounder − CLEF | +0.126 [0.016, 0.208] | 0.072 | +0.026 [-0.005, 0.081] | 0.412 |
| AFDB | ResNet − ResNet + Transformer | -0.108 | n/a | -0.062 | n/a |
|  | ResNet − CNN + BiGRU | -0.062 | n/a | -0.050 | n/a |
|  | ResNet − ECGFounder | -0.268 | n/a | -0.087 | n/a |
|  | ResNet − CLEF | +0.099 | n/a | +0.230 | n/a |
|  | ResNet + Transformer − CNN + BiGRU | +0.046 | n/a | +0.012 | n/a |
|  | ResNet + Transformer − ECGFounder | -0.161 | n/a | -0.025 | n/a |
|  | ResNet + Transformer − CLEF | +0.206 | n/a | +0.291 | n/a |
|  | CNN + BiGRU − ECGFounder | -0.206 | n/a | -0.037 | n/a |
|  | CNN + BiGRU − CLEF | +0.161 | n/a | +0.280 | n/a |
|  | ECGFounder − CLEF | +0.367 | n/a | +0.316 | n/a |
| LTAFDB | ResNet − ResNet + Transformer | +0.009 [-0.040, 0.066] | 1.000 | -0.007 [-0.034, 0.010] | 1.000 |
|  | ResNet − CNN + BiGRU | +0.042 [-0.010, 0.098] | 0.840 | +0.001 [-0.024, 0.029] | 1.000 |
|  | ResNet − ECGFounder | -0.049 [-0.121, -0.002] | 0.175 | -0.026 [-0.069, -0.003] | 0.020 |
|  | ResNet − CLEF | +0.042 [-0.068, 0.186] | 1.000 | +0.022 [-0.050, 0.116] | 1.000 |
|  | ResNet + Transformer − CNN + BiGRU | +0.032 [-0.008, 0.082] | 0.840 | +0.008 [-0.018, 0.037] | 1.000 |
|  | ResNet + Transformer − ECGFounder | -0.058 [-0.121, -0.011] | 0.009 | -0.019 [-0.040, -0.002] | 0.063 |
|  | ResNet + Transformer − CLEF | +0.033 [-0.090, 0.176] | 1.000 | +0.029 [-0.041, 0.118] | 1.000 |
|  | CNN + BiGRU − ECGFounder | -0.090 [-0.177, -0.026] | < 0.001 | -0.027 [-0.067, -0.002] | 0.224 |
|  | CNN + BiGRU − CLEF | +0.000 [-0.140, 0.148] | 1.000 | +0.021 [-0.043, 0.101] | 1.000 |
|  | ECGFounder − CLEF | +0.091 [0.004, 0.224] | 0.168 | +0.048 [-0.013, 0.130] | 1.000 |
| Icentia11k | ResNet − ResNet + Transformer | +0.032 [-0.021, 0.097] | 0.648 | +0.003 [-0.006, 0.014] | 0.658 |
|  | ResNet − CNN + BiGRU | -0.056 [-0.147, 0.017] | 0.584 | -0.009 [-0.032, 0.004] | 0.658 |
|  | ResNet − ECGFounder | -0.107 [-0.213, -0.040] | < 0.001 | -0.012 [-0.038, 0.001] | 0.428 |
|  | ResNet − CLEF | +0.039 [-0.027, 0.128] | 0.648 | +0.022 [0.002, 0.051] | 0.088 |
|  | ResNet + Transformer − CNN + BiGRU | -0.089 [-0.203, 0.008] | 0.375 | -0.012 [-0.033, 0.000] | 0.255 |
|  | ResNet + Transformer − ECGFounder | -0.139 [-0.253, -0.059] | < 0.001 | -0.016 [-0.039, -0.003] | < 0.001 |
|  | ResNet + Transformer − CLEF | +0.006 [-0.096, 0.124] | 0.893 | +0.018 [-0.003, 0.050] | 0.428 |
|  | CNN + BiGRU − ECGFounder | -0.050 [-0.109, -0.019] | < 0.001 | -0.004 [-0.010, -0.000] | 0.063 |
|  | CNN + BiGRU − CLEF | +0.095 [0.009, 0.203] | 0.216 | +0.030 [0.002, 0.071] | 0.174 |
|  | ECGFounder − CLEF | +0.145 [0.064, 0.271] | < 0.001 | +0.034 [0.004, 0.078] | 0.133 |
| CinC 2017 | ResNet − ResNet + Transformer | -0.035 [-0.058, -0.011] | 0.054 | -0.017 [-0.025, -0.009] | < 0.001 |
|  | ResNet − CNN + BiGRU | -0.036 [-0.061, -0.014] | 0.054 | -0.029 [-0.037, -0.021] | < 0.001 |
|  | ResNet − ECGFounder | +0.005 [-0.025, 0.034] | 1.000 | -0.023 [-0.032, -0.014] | < 0.001 |
|  | ResNet − CLEF | +0.001 [-0.027, 0.031] | 1.000 | -0.003 [-0.012, 0.006] | 0.491 |
|  | ResNet + Transformer − CNN + BiGRU | -0.002 [-0.025, 0.021] | 1.000 | -0.012 [-0.019, -0.005] | < 0.001 |
|  | ResNet + Transformer − ECGFounder | +0.039 [0.009, 0.071] | 0.084 | -0.007 [-0.016, 0.002] | 0.302 |
|  | ResNet + Transformer − CLEF | +0.035 [0.005, 0.068] | 0.120 | +0.014 [0.004, 0.023] | 0.016 |
|  | CNN + BiGRU − ECGFounder | +0.041 [0.015, 0.068] | 0.020 | +0.005 [-0.001, 0.012] | 0.285 |
|  | CNN + BiGRU − CLEF | +0.037 [0.009, 0.067] | 0.063 | +0.026 [0.018, 0.034] | < 0.001 |
|  | ECGFounder − CLEF | -0.004 [-0.033, 0.027] | 1.000 | +0.020 [0.011, 0.029] | < 0.001 |

Difference of seed-mean test metrics (first model minus second) over the seeds both models have; 95% CI and two-sided p-value from the paired subject-level bootstrap, Holm-adjusted over the 10 pairs of a dataset and metric. Unadjusted p-values and accuracy differences: `tables/table6_pairwise_comparisons.csv`.
