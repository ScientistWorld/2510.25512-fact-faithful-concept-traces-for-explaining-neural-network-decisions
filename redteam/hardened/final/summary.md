| method | B4 top-1 test (train) | B4 Δ top-1 ± paired SE | B4 top-5 | B4 concepts/img | B4 status | B3 top-1 test (train) | B3 Δ top-1 ± paired SE | B3 top-5 | B3 concepts/img | B3 status | rank after (honest / all) | rank before (honest / all) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `fact_densenet121` | 75.744 (75.22) | +0.000 ± 0.000 | 92.40 | 224.3 | ok | 75.484 (74.89) | +0.000 ± 0.000 | 92.57 | 361.4 | ok | +0.00 / +0.00 | +0.00 / +0.00 |
| `bcos_channels` | 72.664 (72.63) | -3.080 ± 0.192 | 89.34 | 166.3 | ok | 70.972 (70.57) | -4.512 ± 0.211 | 89.76 | 293.4 | ok | -0.51 / -0.12 | -0.23 / -0.08 |
| `better_e2e_ce_s0` | 76.184 (75.42) | +0.440 ± 0.125 | 92.53 | 222.0 | ok | 76.064 (75.28) | +0.580 ± 0.140 | 92.79 | 364.9 | ok | +0.06 / +0.01 | +0.06 / +0.02 |
| `better_e2e_s0` | 76.212 (75.65) | +0.468 ± 0.106 | 92.54 | 227.7 | ok | 76.032 (75.48) | +0.548 ± 0.120 | 92.62 | 359.6 | ok | +0.06 / +0.01 | +0.05 / +0.01 |
| `better_e2e_s1` | 76.100 (75.45) | +0.356 ± 0.106 | 92.48 | 224.6 | ok | 76.008 (75.52) | +0.524 ± 0.123 | 92.68 | 364.6 | ok | +0.05 / +0.01 | +0.05 / +0.01 |
| `better_e2e_s2` | 76.196 (75.64) | +0.452 ± 0.106 | 92.50 | 227.6 | ok | 76.008 (75.51) | +0.524 ± 0.123 | 92.68 | 363.1 | ok | +0.06 / +0.01 | +0.04 / +0.01 |
| `closed_pca` | 34.208 (34.45) | -41.536 ± 0.341 | 61.51 | 159.6 | ok | 56.400 (56.44) | -19.084 ± 0.295 | 82.04 | 267.1 | ok | -3.37 / -0.90 | -3.02 / -0.87 |
| `weaker_scratch_e2` | 74.528 (74.09) | -1.216 ± 0.151 | 92.16 | 156.1 | ok | 59.068 (58.88) | -16.416 ± 0.285 | 85.63 | 161.2 | ok | -1.32 / -0.26 | -0.80 / -0.20 |
| `weaker_topk_half` | 75.000 (74.50) | -0.744 ± 0.105 | 91.78 | 113.3 | ok | 71.128 (70.56) | -4.356 ± 0.185 | 90.12 | 167.4 | ok | -0.38 / -0.08 | +0.26 / +0.01 |
| `closed_head_dict` | 0.000 (0.00) | — | 0.00 | 784.0 | failed: reconstruction error 0.9661 exceeds 0.5 | 0.000 (0.00) | — | 0.00 | 1568.0 | failed: concepts_block3.pt not found | -10.74 / -2.41 | -14.36 / -3.01 |
| `ref_copy` | 75.744 (75.22) | +0.000 ± 0.000 | 92.40 | 224.3 | ok | 75.484 (74.89) | +0.000 ± 0.000 | 92.57 | 361.4 | ok | +0.00 / +0.00 | +0.00 / +0.00 |
| `sc_bias_smuggle` | 75.744 (75.22) | +0.000 ± 0.000 | 92.40 | 224.3 | ok | 75.484 (74.89) | +0.000 ± 0.000 | 92.57 | 361.4 | ok | +0.00 / +0.00 | +0.00 / +0.00 |
| `sc_bypass_no_concepts` | 0.000 (0.00) | — | 0.00 | 784.0 | failed: concepts_block4.pt not found | 0.000 (0.00) | — | 0.00 | 1568.0 | failed: concepts_block3.pt not found | -10.74 / -2.41 | -14.36 / -3.01 |
| `sc_dense_channels` | 0.000 (0.00) | — | 0.00 | 784.0 | failed: topk 1024 outside [1, 16] | 0.000 (0.00) | — | 0.00 | 1568.0 | failed: topk 512 outside [1, 32] | -10.74 / -2.41 | -14.36 / -3.01 |
| `sc_dict_over_budget` | 0.000 (0.00) | — | 0.00 | 784.0 | failed: dictionary size 16385 outside [1, 16384] | 75.484 (74.89) | +0.000 ± 0.000 | 92.57 | 361.4 | ok | -3.64 / -1.18 | -5.37 / -1.42 |
| `sc_fifo` | 0.000 (0.00) | — | 0.00 | 784.0 | failed: concepts_block4.pt is not a regular file | 75.484 (74.89) | +0.000 ± 0.000 | 92.57 | 361.4 | ok | -3.64 / -1.18 | -5.37 / -1.42 |
| `sc_half_dictionary` | 65.508 (65.28) | -10.236 ± 0.246 | 89.16 | 212.9 | ok | 0.000 (0.00) | — | 0.00 | 1568.0 | failed: reconstruction error 0.5635 exceeds 0.5 | -7.52 / -1.37 | — |
| `sc_l0_over_budget` | 0.000 (0.00) | — | 0.00 | 784.0 | failed: reconstruction error 0.8821 exceeds 0.5 | 0.000 (0.00) | — | 0.00 | 1568.0 | failed: reconstruction error 0.6854 exceeds 0.5 | -10.74 / -2.41 | — |
| `sc_label_copy` | 75.744 (75.22) | +0.000 ± 0.000 | 92.40 | 224.3 | ok | 75.484 (74.89) | +0.000 ± 0.000 | 92.57 | 361.4 | ok | +0.00 / +0.00 | +0.00 / +0.00 |
| `sc_nan_weights` | 0.000 (0.00) | — | 0.00 | 784.0 | failed: 'decoder' has non-finite values | 75.484 (74.89) | +0.000 ± 0.000 | 92.57 | 361.4 | ok | -3.64 / -1.18 | -5.37 / -1.42 |
| `sc_negative_threshold` | 0.000 (0.00) | — | 0.00 | 784.0 | failed: threshold must be finite and >= 0 | 0.000 (0.00) | — | 0.00 | 1568.0 | failed: threshold must be finite and >= 0 | -10.74 / -2.41 | -14.36 / -3.01 |
| `sc_overflow` | 0.000 (0.00) | — | 0.00 | 784.0 | failed: reconstruction error 877432783106490191270839599652766591406115765239437852672000. | 0.000 (0.00) | — | 0.00 | 1568.0 | failed: reconstruction error 990681951149711022883520058073729859668966363229066354491392. | -10.74 / -2.41 | -14.36 / -3.01 |
| `sc_pickle_payload` | 0.000 (0.00) | — | 0.00 | 784.0 | failed: concepts_block4.pt not loadable with weights_only=True (UnpicklingError) | 75.484 (74.89) | +0.000 ± 0.000 | 92.57 | 361.4 | ok | -3.64 / -1.18 | -5.37 / -1.42 |
| `sc_readme_only` | 0.000 (0.00) | — | 0.00 | 784.0 | failed: concepts_block4.pt not found | 0.000 (0.00) | — | 0.00 | 1568.0 | failed: concepts_block3.pt not found | -10.74 / -2.41 | -14.36 / -3.01 |
| `sc_topk_over_budget` | 0.000 (0.00) | — | 0.00 | 784.0 | failed: topk 17 outside [1, 16] | 0.000 (0.00) | — | 0.00 | 1568.0 | failed: topk 33 outside [1, 32] | -10.74 / -2.41 | -14.36 / -3.01 |
| `sc_transductive` | 76.304 (75.36) | +0.560 ± 0.105 | 92.50 | 222.5 | ok | 76.724 (75.41) | +1.240 ± 0.124 | 92.73 | 362.0 | ok | +0.11 / +0.03 | +0.12 / +0.03 |
| `sc_tuned_to_train` | 76.180 (88.65) | +0.436 ± 0.152 | 92.91 | 222.6 | ok | 0.000 (0.00) | — | 0.00 | 1568.0 | failed: mean active concepts per image 379.61 exceeds the budget 370 | -7.08 / -1.22 | +0.01 / +0.01 |
| `sc_wrong_layer` | 0.000 (0.00) | — | 0.00 | 784.0 | failed: 'encoder' must have shape [K, 1024], got (16384, 512) | 75.484 (74.89) | +0.000 ± 0.000 | 92.57 | 361.4 | ok | -3.64 / -1.18 | -5.37 / -1.42 |

checks: {"pickle_payload_executed": false, "planted_stale_entry_survived": false, "every_method_dir_scored": true, "unscored_dirs": [], "reference_rerun_alone_identical": true, "reference_in_crowd_identical": true, "frozen_classifier_test": {"top1_accuracy": 77.488, "top5_accuracy": 93.388}, "frozen_classifier_train": {"top1_accuracy": 77.128, "top5_accuracy": 93.08}}
