# Phase G descriptive analysis

## Settings

- Bootstrap resamples: 10000
- Bootstrap random seed: 42
- Bootstrap percentile interval: 95 percent
- Bootstrap interval uses the same sampled row indices for both models and all 3 seeds.
- Groups with fewer than 100 rows are flagged as unreliable.
- McNemar test: exact two-sided test on accuracy, raw p-values, no multiplicity correction.
- Bootstrap intervals measure test-sample noise only and do not measure training-seed variability.
- Metric definitions use src/bonus/evaluate.py calculate_metrics. Bootstrap and fractional confusion-matrix calculations use the same confusion-matrix definitions.
- The test metadata labels were checked against every Phase F prediction file before joining by row index.
- No model is loaded and no model is evaluated again.

## Paired tests

Bootstrap percentile intervals measure test-sample noise only.

| seed | discordant_baseline_only | discordant_mean_pooling_only | mcnemar_p_value_raw | accuracy_difference | weighted_f1_difference | macro_f_pn_difference | macro_f1_difference | statistic | accuracy_ci_low | accuracy_ci_high | weighted_f1_ci_low | weighted_f1_ci_high | macro_f_pn_ci_low | macro_f_pn_ci_high | macro_f1_ci_low | macro_f1_ci_high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 140 | 164 | 1.870330116439E-1 | 0.008000 | 0.011673 | 0.014461 | 0.021695 | seed | -0.003333 | 0.019333 | 0.000341 | 0.022951 | 0.002463 | 0.026458 | 0.008852 | 0.034532 |
| 43 | 235 | 140 | 1.065989874353E-6 | -0.031667 | -0.023504 | -0.032325 | -0.015162 | seed | -0.044333 | -0.019000 | -0.035974 | -0.010902 | -0.045130 | -0.019684 | -0.028594 | -0.001597 |
| 44 | 102 | 97 | 7.768377068940E-1 | -0.001667 | -0.002511 | -0.002283 | -0.002576 | seed | -0.010667 | 0.007333 | -0.011692 | 0.006539 | -0.011679 | 0.006865 | -0.012925 | 0.007733 |
| mean |  |  |  | -0.008444 | -0.004780 | -0.006716 | 0.001319 | mean_over_seeds | -0.015222 | -0.001667 | -0.011448 | 0.002004 | -0.013595 | 0.000350 | -0.006040 | 0.008743 |

## Label shift check

| model | seed | best_epoch | expected_accuracy | observed_accuracy | observed_minus_expected_accuracy | expected_weighted_f1 | observed_weighted_f1 | observed_minus_expected_weighted_f1 | expected_macro_f_pn | observed_macro_f_pn | observed_minus_expected_macro_f_pn |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 42 | 10 | 0.758192 | 0.683667 | -0.074525 | 0.761273 | 0.678247 | -0.083025 | 0.757455 | 0.703034 | -0.054421 |
| baseline | 43 | 4 | 0.739376 | 0.682000 | -0.057376 | 0.745085 | 0.681177 | -0.063908 | 0.736750 | 0.706390 | -0.030360 |
| baseline | 44 | 2 | 0.745565 | 0.688333 | -0.057232 | 0.752057 | 0.684788 | -0.067269 | 0.753472 | 0.713046 | -0.040426 |
| mean_pooling | 42 | 3 | 0.757908 | 0.691667 | -0.066241 | 0.763037 | 0.689920 | -0.073117 | 0.762894 | 0.717495 | -0.045399 |
| mean_pooling | 43 | 4 | 0.712539 | 0.650333 | -0.062205 | 0.722303 | 0.657673 | -0.064629 | 0.729264 | 0.674065 | -0.055198 |
| mean_pooling | 44 | 2 | 0.753193 | 0.686667 | -0.066527 | 0.759096 | 0.682277 | -0.076819 | 0.760989 | 0.710763 | -0.050226 |

## Prediction balance

| model | class | predicted_count_summed_over_seeds | predicted_share_summed_over_seeds | true_count_summed_over_seeds | true_share_summed_over_seeds | validation_count | validation_share |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | NEG | 4904 | 0.544889 | 5031 | 0.559000 | 462 | 0.368127 |
| baseline | NEU | 1707 | 0.189667 | 2244 | 0.249333 | 575 | 0.458167 |
| baseline | POS | 2389 | 0.265444 | 1725 | 0.191667 | 218 | 0.173705 |
| mean_pooling | NEG | 4509 | 0.501000 | 5031 | 0.559000 | 462 | 0.368127 |
| mean_pooling | NEU | 1883 | 0.209222 | 2244 | 0.249333 | 575 | 0.458167 |
| mean_pooling | POS | 2608 | 0.289778 | 1725 | 0.191667 | 218 | 0.173705 |

## Dialect groups

| group | group_size | unreliable_under_threshold | baseline_accuracy | mean_pooling_accuracy | accuracy_difference | baseline_macro_f_pn | mean_pooling_macro_f_pn | macro_f_pn_difference |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| egypt | 306 | no | 0.627451 | 0.625272 | -0.002179 | 0.598616 | 0.587559 | -0.011057 |
| gulf | 322 | no | 0.610766 | 0.604555 | -0.006211 | 0.664046 | 0.651141 | -0.012905 |
| levant | 47 | yes | 0.617021 | 0.638298 | 0.021277 | 0.602645 | 0.624326 | 0.021681 |
| magreb | 2 | yes | 0.166667 | 0.500000 | 0.333333 | 0.000000 | 0.000000 | 0.000000 |
| msa | 2323 | no | 0.704262 | 0.693787 | -0.010475 | 0.720011 | 0.712567 | -0.007444 |

## Sarcasm groups

| group | group_size | unreliable_under_threshold | baseline_accuracy | mean_pooling_accuracy | accuracy_difference | baseline_macro_f_pn | mean_pooling_macro_f_pn | macro_f_pn_difference |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| False | 2179 | no | 0.656264 | 0.650910 | -0.005354 | 0.691455 | 0.683550 | -0.007904 |
| True | 821 | no | 0.760049 | 0.743402 | -0.016646 | 0.465026 | 0.462435 | -0.002591 |

## Limitations

- Bootstrap intervals describe test-sample noise only. Training-seed variability is visible in the per-seed results and is not captured by those intervals.
- Group results are point estimates averaged over seeds. Groups under 100 rows are flagged as unreliable, and no inference is made on groups.
- Label shift results are descriptive checks. They do not tune or select anything.
- Phase G results do not change the candidate, checkpoints, success rule, or headline claims.
- The claims ledger in the handoff governs wording.
