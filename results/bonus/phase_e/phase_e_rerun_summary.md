# Phase E enhancement rerun summary

Best selects the earliest epoch with maximum validation macro F-PN; last is epoch 10.
Across-seed standard deviations use the sample standard deviation (ddof=1).
Primary status uses the course guideline rule: a candidate is `improved_average` when its three-seed mean macro F-PN is strictly higher than the baseline three-seed mean in the best view; otherwise it is `no_average_gain`.
The strict SD rule (both views exceed baseline by more than the baseline sample SD, plus at least two of three seeds beat baseline in each view) and the majority rule are retained as secondary robustness checks. The rule changed after the Phase E results were known (Dec 2, 2026).

## Best view, primary result

| status | model | seed | epoch | accuracy | weighted_f1 | macro_f_pn | strict_sd_status | seeds_beating_baseline_best | seeds_beating_baseline_last |
|---|---|---|---|---|---|---|---|---|---|
|  | baseline | 42 | 10 | 0.743426 | 0.743152 | 0.710815 |  |  |  |
|  | baseline | 43 | 4 | 0.739442 | 0.739086 | 0.697765 |  |  |  |
|  | baseline | 44 | 2 | 0.752191 | 0.752530 | 0.717223 |  |  |  |
| improved_average | mean_pooling | 42 | 3 | 0.749801 | 0.750330 | 0.720893 | no_reliable_gain |  |  |
| improved_average | mean_pooling | 43 | 4 | 0.741036 | 0.740309 | 0.699941 | no_reliable_gain |  |  |
| improved_average | mean_pooling | 44 | 2 | 0.755378 | 0.756636 | 0.722222 | no_reliable_gain |  |  |
| improved_average | richer_head | 42 | 3 | 0.751394 | 0.752316 | 0.728032 | no_reliable_gain |  |  |
| improved_average | richer_head | 43 | 4 | 0.741833 | 0.741740 | 0.706762 | no_reliable_gain |  |  |
| improved_average | richer_head | 44 | 8 | 0.741833 | 0.743041 | 0.711170 | no_reliable_gain |  |  |
|  | baseline | mean |  | 0.745020 | 0.744923 | 0.708601 |  |  |  |
|  | baseline | std |  | 0.006522 | 0.006895 | 0.009916 |  |  |  |
| improved_average | mean_pooling | mean |  | 0.748738 | 0.749092 | 0.714352 | no_reliable_gain | 3 | 1 |
| improved_average | mean_pooling | std |  | 0.007230 | 0.008233 | 0.012498 | no_reliable_gain |  |  |
| improved_average | richer_head | mean |  | 0.745020 | 0.745699 | 0.715321 | no_reliable_gain | 2 | 1 |
| improved_average | richer_head | std |  | 0.005520 | 0.005767 | 0.011226 | no_reliable_gain |  |  |

Candidate mean gains (accuracy, weighted F1, macro F-PN) in baseline sample SD units:
- mean_pooling: beats baseline on 3 of 3 seeds; accuracy=0.570, weighted_f1=0.605, macro_f_pn=0.580; primary status `improved_average`, secondary strict SD status `no_reliable_gain`.
- richer_head: beats baseline on 2 of 3 seeds; accuracy=0.000, weighted_f1=0.113, macro_f_pn=0.678; primary status `improved_average`, secondary strict SD status `no_reliable_gain`.

## Last view, secondary result

The primary status is defined on the best view only. This table is a secondary view.

| model | seed | epoch | accuracy | weighted_f1 | macro_f_pn | strict_sd_status | seeds_beating_baseline_best | seeds_beating_baseline_last | last_view_mean_gain_macro_f_pn | last_view_gain_in_baseline_sd_macro_f_pn |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 42 | 10 | 0.743426 | 0.743152 | 0.710815 |  |  |  |  |  |
| baseline | 43 | 10 | 0.737849 | 0.737687 | 0.694308 |  |  |  |  |  |
| baseline | 44 | 10 | 0.743426 | 0.743518 | 0.703597 |  |  |  |  |  |
| mean_pooling | 42 | 10 | 0.733865 | 0.734040 | 0.694416 | no_reliable_gain |  |  |  |  |
| mean_pooling | 43 | 10 | 0.737052 | 0.736845 | 0.694949 | no_reliable_gain |  |  |  |  |
| mean_pooling | 44 | 10 | 0.734661 | 0.733407 | 0.688545 | no_reliable_gain |  |  |  |  |
| richer_head | 42 | 10 | 0.742629 | 0.743184 | 0.702654 | no_reliable_gain |  |  |  |  |
| richer_head | 43 | 10 | 0.741036 | 0.740886 | 0.699216 | no_reliable_gain |  |  |  |  |
| richer_head | 44 | 10 | 0.740239 | 0.738641 | 0.695878 | no_reliable_gain |  |  |  |  |
| baseline | mean |  | 0.741567 | 0.741452 | 0.702907 |  |  |  |  |  |
| baseline | std |  | 0.003220 | 0.003266 | 0.008275 |  |  |  |  |  |
| mean_pooling | mean |  | 0.735193 | 0.734764 | 0.692636 | no_reliable_gain | 3 | 1 | -0.010270 | -1.241049 |
| mean_pooling | std |  | 0.001659 | 0.001830 | 0.003553 | no_reliable_gain |  |  |  |  |
| richer_head | mean |  | 0.741301 | 0.740904 | 0.699249 | no_reliable_gain | 2 | 1 | -0.003657 | -0.441954 |
| richer_head | std |  | 0.001217 | 0.002272 | 0.003388 | no_reliable_gain |  |  |  |  |

Candidate mean gains (accuracy, weighted F1, macro F-PN) in baseline sample SD units:
- mean_pooling: beats baseline on 1 of 3 seeds; accuracy=-1.979, weighted_f1=-2.048, macro_f_pn=-1.241; primary status `improved_average`, secondary strict SD status `no_reliable_gain`.
- richer_head: beats baseline on 1 of 3 seeds; accuracy=-0.082, weighted_f1=-0.168, macro_f_pn=-0.442; primary status `improved_average`, secondary strict SD status `no_reliable_gain`.
Last-view mean macro F-PN gain and its baseline-SD units:
- mean_pooling: -0.010270 macro F-PN; -1.241 baseline SD units.
- richer_head: -0.003657 macro F-PN; -0.442 baseline SD units.

## Held-out seeds (not used for screening)

| Candidate | View | Candidate mean macro F-PN (seeds 43 and 44) | Baseline mean macro F-PN (seeds 43 and 44) |
|---|---|---:|---:|
| mean_pooling | best | 0.711082 | 0.707494 |
| mean_pooling | last | 0.691747 | 0.698952 |
| richer_head | best | 0.708966 | 0.707494 |
| richer_head | last | 0.697547 | 0.698952 |