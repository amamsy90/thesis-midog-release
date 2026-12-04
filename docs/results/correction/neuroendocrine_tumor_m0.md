# Correction model M next to B0 / B1 / B2 / B3 on the neuroendocrine_tumor case split (M0 detector)

Status: preliminary. Ran before supervisor feedback; not to be extended until agreed.

Test set: 30 cases, 308 mitoses. Labels come only from the K pool cases of each draw.
M: the M0 detector is frozen. M re-scores M0's own candidate detections with new_logit = logit(s) + g(x), where x is the 1024-d box-head feature of the box plus logit(s), and g is a small MLP whose last layer starts at zero (so untrained M = M0).

Settings fixed in advance (before any M result was seen), same for every K and draw:

- Candidates: M0 class-1 detections, score >= 0.05 (model box_score_thresh), per-tile + global NMS as M0. Candidate set checked against the saved M0 detections on 100 cases: 0 differ. Candidates: {'target': 10077, 'source_val': 5464, 'source_train': 46013}.
- Features: 1024-d box-head (TwoMLPHead) feature of the final box + logit(s), standardised on source-train candidates.
- g: Linear(1025,64)-ReLU-Linear(64,1), last layer zero-initialised.
- Training labels: one-to-one match to ground truth at 30 px (evaluator rule), for both reported radii.
- Loss: BCE(logit(s)+g) on labelled target candidates + lam*mean(g^2) on source-train candidates, lambda = 1.0, source batch 4096 candidates per step.
- Anchor cases: all source-training cases of the LODO fold (not the 45 source-validation cases).
- Optimiser: Adam (L2 weight decay), full batch on target candidates, lr 0.001, weight decay 0.0001, 300 steps, seed 0, cpu.
- K = 1 and zero-mitosis label sets are not trained (M = M0, so these rows equal B1 / B0).
- Variant a: threshold re-picked on the same K cases after the update (in-sample). Variant b: M0 source-validation threshold.

Caveats: one training seed per (K, draw); 5 draws; sd is over draws (ddof=1); no confidence intervals. Oracle (test-tuned) thresholds are diagnostic only. B2/B3 numbers are read from their own result files.

## Radius 30 px (primary)

F1 on the 30 test cases (mean ± sd over 5 draws):

| K | B0 | B1 | B2a | B2b | B3a | B3b | Ma | Mb |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.611 | 0.501 ± 0.164 | 0.501 ± 0.164 | 0.611 ± 0.000 | 0.501 ± 0.164 | 0.611 ± 0.000 | 0.501 ± 0.164 | 0.611 ± 0.000 |
| 2 | 0.611 | 0.504 ± 0.160 | 0.504 ± 0.161 | 0.607 ± 0.017 | 0.509 ± 0.122 | 0.608 ± 0.053 | 0.560 ± 0.137 | 0.623 ± 0.008 |
| 5 | 0.611 | 0.627 ± 0.003 | 0.627 ± 0.005 | 0.614 ± 0.008 | 0.633 ± 0.037 | 0.632 ± 0.011 | 0.626 ± 0.028 | 0.630 ± 0.004 |
| 10 | 0.611 | 0.629 ± 0.005 | 0.631 ± 0.009 | 0.609 ± 0.005 | 0.651 ± 0.030 | 0.627 ± 0.013 | 0.618 ± 0.023 | 0.635 ± 0.005 |

M detail:

| Variant | K | P | R | F1 | Threshold | AP (test) | Updated draws |
|---|---|---|---|---|---|---|---|
| Ma | 1 | 0.849 ± 0.169 | 0.405 ± 0.202 | 0.501 ± 0.164 | 0.898 ± 0.102 | 0.661 ± 0.000 | 0/5 |
| Ma | 2 | 0.761 ± 0.178 | 0.499 ± 0.184 | 0.560 ± 0.137 | 0.820 ± 0.128 | 0.661 ± 0.006 | 4/5 |
| Ma | 5 | 0.688 ± 0.105 | 0.586 ± 0.046 | 0.626 ± 0.028 | 0.752 ± 0.080 | 0.661 ± 0.004 | 5/5 |
| Ma | 10 | 0.635 ± 0.097 | 0.613 ± 0.043 | 0.618 ± 0.023 | 0.696 ± 0.087 | 0.668 ± 0.002 | 5/5 |
| Mb | 1 | 0.591 ± 0.000 | 0.633 ± 0.000 | 0.611 ± 0.000 | 0.735 | 0.661 ± 0.000 | 0/5 |
| Mb | 2 | 0.632 ± 0.027 | 0.614 ± 0.014 | 0.623 ± 0.008 | 0.735 | 0.661 ± 0.006 | 4/5 |
| Mb | 5 | 0.666 ± 0.017 | 0.598 ± 0.010 | 0.630 ± 0.004 | 0.735 | 0.661 ± 0.004 | 5/5 |
| Mb | 10 | 0.678 ± 0.019 | 0.598 ± 0.008 | 0.635 ± 0.005 | 0.735 | 0.668 ± 0.002 | 5/5 |

AP on the test cases (mean ± sd over draws):

| K | M0 (B0, B1) | B2 | B3 | M |
|---|---|---|---|---|
| 1 | 0.661 | 0.661 ± 0.000 | 0.661 ± 0.000 | 0.661 ± 0.000 |
| 2 | 0.661 | 0.664 ± 0.004 | 0.668 ± 0.022 | 0.661 ± 0.006 |
| 5 | 0.661 | 0.663 ± 0.003 | 0.682 ± 0.010 | 0.661 ± 0.004 |
| 10 | 0.661 | 0.664 ± 0.001 | 0.687 ± 0.009 | 0.668 ± 0.002 |

Diagnostic only, not a result: oracle threshold on the test cases gives M0 F1 0.646; M K=1 0.646 ± 0.000, K=2 0.649 ± 0.004, K=5 0.647 ± 0.005, K=10 0.651 ± 0.003.

Source drift: M0 on the 45 source-validation cases has F1 0.748 and AP 0.825 at threshold 0.735. M is applied to these cases too. Change after the update (mean ± sd over draws):

| K | B2 dF1 | B2 dAP | B3 dF1 | B3 dAP | M dF1 | M dAP |
|---|---|---|---|---|---|---|
| 1 | +0.000 ± 0.000 | +0.000 ± 0.000 | +0.000 ± 0.000 | +0.000 ± 0.000 | +0.000 ± 0.000 | +0.000 ± 0.000 |
| 2 | -0.001 ± 0.003 | +0.001 ± 0.002 | -0.047 ± 0.038 | -0.020 ± 0.019 | -0.005 ± 0.004 | -0.001 ± 0.001 |
| 5 | -0.004 ± 0.006 | +0.001 ± 0.001 | -0.027 ± 0.007 | -0.017 ± 0.008 | -0.009 ± 0.003 | -0.002 ± 0.002 |
| 10 | -0.002 ± 0.002 | +0.001 ± 0.001 | -0.024 ± 0.010 | -0.013 ± 0.008 | -0.009 ± 0.004 | -0.001 ± 0.001 |

Worst single source F1 drift: M K=5 draw 3, dF1 -0.013, dAP -0.004; B3 K=2 draw 2, dF1 -0.091.

Per draw (M):

| K | Draw | Lab. mitoses | Updated | Thr a | F1 a | F1 b | AP | Oracle F1 (diag.) | dF1 src | dAP src | Note |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0 | 4 | no | 0.984 | 0.326 | 0.611 | 0.661 | 0.646 | +0.000 | +0.000 | k1_threshold_only |
| 1 | 1 | 5 | no | 0.901 | 0.623 | 0.611 | 0.661 | 0.646 | +0.000 | +0.000 | k1_threshold_only |
| 1 | 2 | 1 | no | 0.985 | 0.317 | 0.611 | 0.661 | 0.646 | +0.000 | +0.000 | k1_threshold_only |
| 1 | 3 | 0 | no | 0.735 | 0.611 | 0.611 | 0.661 | 0.646 | +0.000 | +0.000 | fallback_no_mitoses |
| 1 | 4 | 4 | no | 0.887 | 0.628 | 0.611 | 0.661 | 0.646 | +0.000 | +0.000 | k1_threshold_only |
| 2 | 0 | 8 | yes | 0.810 | 0.644 | 0.625 | 0.664 | 0.653 | -0.007 | -0.001 |  |
| 2 | 1 | 5 | yes | 0.904 | 0.621 | 0.617 | 0.662 | 0.647 | -0.003 | -0.000 |  |
| 2 | 2 | 5 | yes | 0.985 | 0.317 | 0.627 | 0.666 | 0.653 | -0.005 | -0.001 |  |
| 2 | 3 | 0 | no | 0.735 | 0.611 | 0.611 | 0.661 | 0.646 | +0.000 | +0.000 | fallback_no_mitoses |
| 2 | 4 | 19 | yes | 0.665 | 0.608 | 0.632 | 0.651 | 0.648 | -0.010 | -0.001 |  |
| 5 | 0 | 18 | yes | 0.778 | 0.642 | 0.633 | 0.664 | 0.654 | -0.009 | -0.001 |  |
| 5 | 1 | 27 | yes | 0.777 | 0.637 | 0.632 | 0.665 | 0.645 | -0.008 | -0.002 |  |
| 5 | 2 | 22 | yes | 0.792 | 0.630 | 0.628 | 0.663 | 0.649 | -0.005 | +0.000 |  |
| 5 | 3 | 29 | yes | 0.611 | 0.576 | 0.625 | 0.658 | 0.641 | -0.013 | -0.004 |  |
| 5 | 4 | 87 | yes | 0.804 | 0.644 | 0.633 | 0.656 | 0.646 | -0.011 | -0.002 |  |
| 10 | 0 | 69 | yes | 0.776 | 0.639 | 0.637 | 0.667 | 0.649 | -0.005 | +0.001 |  |
| 10 | 1 | 151 | yes | 0.607 | 0.600 | 0.637 | 0.666 | 0.649 | -0.012 | -0.001 |  |
| 10 | 2 | 54 | yes | 0.802 | 0.646 | 0.626 | 0.669 | 0.653 | -0.004 | -0.000 |  |
| 10 | 3 | 207 | yes | 0.644 | 0.601 | 0.635 | 0.670 | 0.649 | -0.012 | -0.002 |  |
| 10 | 4 | 208 | yes | 0.648 | 0.603 | 0.640 | 0.666 | 0.654 | -0.011 | -0.001 |  |

## Radius 25 px

F1 on the 30 test cases (mean ± sd over 5 draws):

| K | B0 | B1 | B2a | B2b | B3a | B3b | Ma | Mb |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.611 | 0.501 ± 0.164 | 0.501 ± 0.164 | 0.611 ± 0.000 | 0.501 ± 0.164 | 0.611 ± 0.000 | 0.501 ± 0.164 | 0.611 ± 0.000 |
| 2 | 0.611 | 0.504 ± 0.160 | 0.504 ± 0.161 | 0.607 ± 0.017 | 0.509 ± 0.122 | 0.608 ± 0.053 | 0.560 ± 0.137 | 0.623 ± 0.008 |
| 5 | 0.611 | 0.627 ± 0.003 | 0.627 ± 0.005 | 0.614 ± 0.008 | 0.632 ± 0.037 | 0.631 ± 0.011 | 0.626 ± 0.028 | 0.630 ± 0.004 |
| 10 | 0.611 | 0.629 ± 0.005 | 0.631 ± 0.009 | 0.609 ± 0.005 | 0.651 ± 0.030 | 0.627 ± 0.013 | 0.618 ± 0.023 | 0.635 ± 0.005 |

M detail:

| Variant | K | P | R | F1 | Threshold | AP (test) | Updated draws |
|---|---|---|---|---|---|---|---|
| Ma | 1 | 0.849 ± 0.169 | 0.405 ± 0.202 | 0.501 ± 0.164 | 0.898 ± 0.102 | 0.661 ± 0.000 | 0/5 |
| Ma | 2 | 0.761 ± 0.178 | 0.499 ± 0.184 | 0.560 ± 0.137 | 0.820 ± 0.128 | 0.661 ± 0.006 | 4/5 |
| Ma | 5 | 0.688 ± 0.105 | 0.586 ± 0.046 | 0.626 ± 0.028 | 0.752 ± 0.080 | 0.661 ± 0.004 | 5/5 |
| Ma | 10 | 0.635 ± 0.097 | 0.613 ± 0.043 | 0.618 ± 0.023 | 0.696 ± 0.087 | 0.668 ± 0.002 | 5/5 |
| Mb | 1 | 0.591 ± 0.000 | 0.633 ± 0.000 | 0.611 ± 0.000 | 0.735 | 0.661 ± 0.000 | 0/5 |
| Mb | 2 | 0.632 ± 0.027 | 0.614 ± 0.014 | 0.623 ± 0.008 | 0.735 | 0.661 ± 0.006 | 4/5 |
| Mb | 5 | 0.666 ± 0.017 | 0.598 ± 0.010 | 0.630 ± 0.004 | 0.735 | 0.661 ± 0.004 | 5/5 |
| Mb | 10 | 0.678 ± 0.019 | 0.598 ± 0.008 | 0.635 ± 0.005 | 0.735 | 0.668 ± 0.002 | 5/5 |

AP on the test cases (mean ± sd over draws):

| K | M0 (B0, B1) | B2 | B3 | M |
|---|---|---|---|---|
| 1 | 0.661 | 0.661 ± 0.000 | 0.661 ± 0.000 | 0.661 ± 0.000 |
| 2 | 0.661 | 0.664 ± 0.004 | 0.667 ± 0.022 | 0.661 ± 0.006 |
| 5 | 0.661 | 0.663 ± 0.003 | 0.681 ± 0.010 | 0.661 ± 0.004 |
| 10 | 0.661 | 0.664 ± 0.001 | 0.687 ± 0.009 | 0.668 ± 0.002 |

Diagnostic only, not a result: oracle threshold on the test cases gives M0 F1 0.646; M K=1 0.646 ± 0.000, K=2 0.649 ± 0.004, K=5 0.647 ± 0.005, K=10 0.651 ± 0.003.

Source drift: M0 on the 45 source-validation cases has F1 0.746 and AP 0.823 at threshold 0.735. M is applied to these cases too. Change after the update (mean ± sd over draws):

| K | B2 dF1 | B2 dAP | B3 dF1 | B3 dAP | M dF1 | M dAP |
|---|---|---|---|---|---|---|
| 1 | +0.000 ± 0.000 | +0.000 ± 0.000 | +0.000 ± 0.000 | +0.000 ± 0.000 | +0.000 ± 0.000 | +0.000 ± 0.000 |
| 2 | -0.001 ± 0.003 | +0.002 ± 0.003 | -0.046 ± 0.037 | -0.019 ± 0.018 | -0.005 ± 0.004 | -0.001 ± 0.001 |
| 5 | -0.004 ± 0.006 | +0.001 ± 0.001 | -0.026 ± 0.006 | -0.015 ± 0.008 | -0.009 ± 0.003 | -0.002 ± 0.001 |
| 10 | -0.001 ± 0.002 | +0.001 ± 0.001 | -0.023 ± 0.010 | -0.012 ± 0.008 | -0.009 ± 0.004 | -0.001 ± 0.001 |

Worst single source F1 drift: M K=5 draw 3, dF1 -0.014, dAP -0.004; B3 K=2 draw 2, dF1 -0.089.

Per draw (M):

| K | Draw | Lab. mitoses | Updated | Thr a | F1 a | F1 b | AP | Oracle F1 (diag.) | dF1 src | dAP src | Note |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0 | 4 | no | 0.984 | 0.326 | 0.611 | 0.661 | 0.646 | +0.000 | +0.000 | k1_threshold_only |
| 1 | 1 | 5 | no | 0.901 | 0.623 | 0.611 | 0.661 | 0.646 | +0.000 | +0.000 | k1_threshold_only |
| 1 | 2 | 1 | no | 0.985 | 0.317 | 0.611 | 0.661 | 0.646 | +0.000 | +0.000 | k1_threshold_only |
| 1 | 3 | 0 | no | 0.735 | 0.611 | 0.611 | 0.661 | 0.646 | +0.000 | +0.000 | fallback_no_mitoses |
| 1 | 4 | 4 | no | 0.887 | 0.628 | 0.611 | 0.661 | 0.646 | +0.000 | +0.000 | k1_threshold_only |
| 2 | 0 | 8 | yes | 0.810 | 0.644 | 0.625 | 0.664 | 0.653 | -0.007 | -0.001 |  |
| 2 | 1 | 5 | yes | 0.904 | 0.621 | 0.617 | 0.662 | 0.647 | -0.003 | -0.000 |  |
| 2 | 2 | 5 | yes | 0.985 | 0.317 | 0.627 | 0.666 | 0.653 | -0.005 | -0.001 |  |
| 2 | 3 | 0 | no | 0.735 | 0.611 | 0.611 | 0.661 | 0.646 | +0.000 | +0.000 | fallback_no_mitoses |
| 2 | 4 | 19 | yes | 0.665 | 0.608 | 0.632 | 0.651 | 0.648 | -0.010 | -0.001 |  |
| 5 | 0 | 18 | yes | 0.778 | 0.642 | 0.633 | 0.664 | 0.654 | -0.009 | -0.001 |  |
| 5 | 1 | 27 | yes | 0.777 | 0.637 | 0.632 | 0.665 | 0.645 | -0.008 | -0.003 |  |
| 5 | 2 | 22 | yes | 0.792 | 0.630 | 0.628 | 0.663 | 0.649 | -0.005 | +0.000 |  |
| 5 | 3 | 29 | yes | 0.611 | 0.576 | 0.625 | 0.658 | 0.641 | -0.014 | -0.004 |  |
| 5 | 4 | 87 | yes | 0.804 | 0.644 | 0.633 | 0.656 | 0.646 | -0.011 | -0.003 |  |
| 10 | 0 | 69 | yes | 0.776 | 0.639 | 0.637 | 0.667 | 0.649 | -0.005 | +0.000 |  |
| 10 | 1 | 151 | yes | 0.607 | 0.600 | 0.637 | 0.666 | 0.649 | -0.012 | -0.002 |  |
| 10 | 2 | 54 | yes | 0.802 | 0.646 | 0.626 | 0.669 | 0.653 | -0.004 | -0.001 |  |
| 10 | 3 | 207 | yes | 0.644 | 0.601 | 0.635 | 0.670 | 0.649 | -0.012 | -0.002 |  |
| 10 | 4 | 208 | yes | 0.648 | 0.603 | 0.640 | 0.666 | 0.654 | -0.011 | -0.001 |  |

Timing (s): {"candidate_cache_s": 1111, "K2_d0_train_s": 4, "K5_d0_train_s": 2, "K10_d0_train_s": 3, "K2_d1_train_s": 1, "K5_d1_train_s": 2, "K10_d1_train_s": 2, "K2_d2_train_s": 1, "K5_d2_train_s": 2, "K10_d2_train_s": 2, "K5_d3_train_s": 1, "K10_d3_train_s": 2, "K2_d4_train_s": 1, "K5_d4_train_s": 1, "K10_d4_train_s": 2, "total_s_this_invocation": 1139}. git commit 1dcc96a.
