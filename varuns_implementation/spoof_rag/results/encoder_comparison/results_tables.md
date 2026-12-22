# Spoof-RAG result tables (auto-generated)

Data counts (uncoded clips): {'r_bank': 249024, 'r_val': 74283, 't_support': 85393, 't_test': 86209}

Best clean encoder (chosen on r_val): **hidden_ae_asv5train**. † = encoder trained on dev (r_val) attacks; its r_val numbers are in-distribution.

## Table 1 - kNN score fusion, pooled t_test EER (%) by support clips per T attack (mean ± sd over 3 support draws)

| encoder | lambda_ | r_val_selection_eer | restricted | K1 | K5 | K20 | K100 | Kall | bona_only | spoof_only_all | Kall_knn_only |
|---|---|---|---|---|---|---|---|---|---|---|---|
| spec_stats | 0.125 | 10.7 | 12.45 | 11.78 ±0.01 | 11.74 ±0.02 | 11.67 ±0.01 | 11.35 ±0.01 | 9.35 | 11.794 | 9.786 | 31.184 |
| spec_ae_la19 | 0 | 11.31 | 10.12 | 10.12 ±0.00 | 10.12 ±0.00 | 10.12 ±0.00 | 10.12 ±0.00 | 10.12 | 10.118 | 10.118 | 29.815 |
| hidden_ae_la19 | 0.125 | 10.44 | 12.67 | 12.27 ±0.00 | 12.25 ±0.00 | 12.10 ±0.02 | 11.72 ±0.04 | 9.94 | 12.287 | 10.163 | 12.912 |
| spec_ae_asv5train | 0 | 11.31 | 10.12 | 10.12 ±0.00 | 10.12 ±0.00 | 10.12 ±0.00 | 10.12 ±0.00 | 10.12 | 10.118 | 10.118 | 38.583 |
| hidden_ae_asv5train | 1 | 3.07 | 7.94 | 8.78 ±0.03 | 8.64 ±0.05 | 7.94 ±0.06 | 6.35 ±0.06 | 4.89 | 8.78 | 5.428 | 5.115 |
| spec_ae_asv5 † | 0.5 | 7.26 | 12.72 | 11.07 ±0.01 | 10.95 ±0.06 | 10.66 ±0.08 | 10.99 ±0.15 | 7.39 | 11.128 | 8.011 | 13.993 |
| hidden_ae_asv5 † | 2 | 1.14 | 6.33 | 6.36 ±0.06 | 5.95 ±0.07 | 5.46 ±0.03 | 4.50 ±0.04 | 3.23 | 6.545 | 3.52 | 3.133 |
| detector | 1 | 7.29 | 11.59 | 11.33 ±0.06 | 10.56 ±0.04 | 9.21 ±0.05 | 7.49 ±0.06 | 6.04 | 11.566 | 7.467 | 6.418 |
| w2v_base | 0.25 | 7.51 | 15.00 | 13.02 ±0.36 | 9.52 ±0.15 | 7.19 ±0.03 | 6.08 ±0.01 | 5.27 | 15.247 | 5.762 | 7.291 |

Frozen detector alone: 10.12%

## Table 2 - cross-attention branch (t_test pooled EER %)

**hidden_ae_asv5** - selected epochs/gates: retrieved ep1 gate=-0.020 sel=3.20, random ep1 gate=0.026 sel=1.40, retrieved ep2 gate=-0.020 sel=1.87, random ep2 gate=0.038 sel=1.27, retrieved ep3 gate=-0.021 sel=2.10, random ep3 gate=0.046 sel=0.60, retrieved ep4 gate=-0.021 sel=2.07, random ep4 gate=0.047 sel=0.53

| condition | pooled_eer |
|---|---|
| restricted | 7.777 |
| random_twin_Kall | 7.74 |
| retrieved_random_nb_Kall | 83.604 |
| K1 | 7.855 |
| K5 | 7.485 |
| K20 | 6.83 |
| K100 | 5.179 |
| Kall | 3.666 |
| detector | 10.118 |

**hidden_ae_asv5train** - selected epochs/gates: retrieved ep1 gate=-0.022 sel=1.73, random ep1 gate=0.026 sel=3.14, retrieved ep2 gate=-0.024 sel=1.47, random ep2 gate=0.037 sel=2.00, retrieved ep3 gate=-0.024 sel=1.34, random ep3 gate=0.041 sel=1.40, retrieved ep4 gate=-0.026 sel=1.37, random ep4 gate=0.043 sel=1.27

| condition | pooled_eer |
|---|---|
| restricted | 6.741 |
| random_twin_Kall | 5.837 |
| retrieved_random_nb_Kall | 15.715 |
| K1 | 7.759 |
| K5 | 7.583 |
| K20 | 7.028 |
| K100 | 5.631 |
| Kall | 3.92 |
| detector | 10.118 |

## Table 3 - LoRA retraining comparator

| arm | pooled_eer | selected_epoch | train_seconds | trainable_parameters | pool_size |
|---|---|---|---|---|---|
| R | 4.755 | 3 | 241.1 | 886031 | 249024 |
| R+B | 7.278 | 1 | 240.4 | 886031 | 266235 |
| R+K100 | 0.272 | 4 | 240.4 | 886031 | 267835 |
| R+K5 | 1.567 | 3 | 240.1 | 886031 | 266315 |
| R+Kall | 0.206 | 2 | 240.3 | 886031 | 334417 |

RAG update cost (embed all 85393 support clips with the frozen detector): 110.2 s

## Table 4 - speaker-cluster bootstrap (200 reps), pooled t_test EER (%)

| method | pooled_eer | ci95_low | ci95_high | diff_vs_detector | diff_ci95_low | diff_ci95_high |
|---|---|---|---|---|---|---|
| detector | 10.118 | 9.372 | 10.821 | 0.0 | 0.0 | 0.0 |
| fusion[detector] restricted | 11.592 | 10.884 | 12.235 | 1.474 | 0.883 | 2.18 |
| fusion[detector] Kall | 6.045 | 5.208 | 6.54 | -4.073 | -4.693 | -3.513 |
| fusion[hidden_ae_asv5] restricted | 6.331 | 5.881 | 6.795 | -3.788 | -4.192 | -3.395 |
| fusion[hidden_ae_asv5] Kall | 3.228 | 2.82 | 3.504 | -6.89 | -7.543 | -6.238 |
| fusion[hidden_ae_asv5train] restricted | 7.94 | 7.467 | 8.557 | -2.178 | -2.923 | -1.379 |
| fusion[hidden_ae_asv5train] Kall | 4.889 | 4.443 | 5.386 | -5.229 | -5.939 | -4.566 |
| branch[hidden_ae_asv5] restricted | 7.777 | 7.333 | 8.143 | -2.341 | -2.94 | -1.785 |
| branch[hidden_ae_asv5] Kall | 3.666 | 3.269 | 3.99 | -6.452 | -7.208 | -5.741 |
| branch[hidden_ae_asv5] random-twin | 7.74 | 7.284 | 8.049 | -2.378 | -3.173 | -1.742 |
| branch[hidden_ae_asv5train] restricted | 6.741 | 6.393 | 7.107 | -3.377 | -4.126 | -2.735 |
| branch[hidden_ae_asv5train] Kall | 3.92 | 3.603 | 4.284 | -6.199 | -6.838 | -5.531 |
| branch[hidden_ae_asv5train] random-twin | 5.837 | 5.393 | 6.283 | -4.281 | -4.916 | -3.633 |
| LoRA R | 4.755 | 4.442 | 5.074 | -5.363 | -6.175 | -4.711 |
| LoRA R+B | 7.278 | 6.769 | 7.772 | -2.84 | -3.809 | -1.963 |
| LoRA R+K100 | 0.272 | 0.198 | 0.333 | -9.846 | -10.562 | -9.133 |
| LoRA R+K5 | 1.567 | 1.411 | 1.724 | -8.552 | -9.289 | -7.841 |
| LoRA R+Kall | 0.206 | 0.148 | 0.268 | -9.912 | -10.613 | -9.178 |
