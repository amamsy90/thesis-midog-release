# Verified M0 baseline, seven held-out domains

Status: verified. Full runs only: every fold trained for 8000 iterations, batch 8, lr 0.01, seed 0, on all source-training cases, and was tested on every case of the held-out domain (`max_val_cases = 0`, `max_test_cases = 0`, no tag). No debug or smoke run is in this table.

Detector: M0, torchvision Faster R-CNN ResNet-50-FPN v2, source-only leave-one-domain-out (`data/splits/lodo_<domain>.json`). One seed, no confidence intervals.

Operating threshold: the score that maximises F1 on the pooled source-validation cases (other six domains, about 10% of each), picked again at each matching radius. No target label is used. The oracle column is tuned on the test cases and is a diagnostic only. It is not used to choose a method or a threshold.

Matching: one-to-one, highest score first, centre distance at most the radius (`src/midog_thesis/det_eval.py`). 30 px is the MIDOG++ reference distance (7.5 um at 0.25 um/px) and is the primary result. 25 px was the Week 3 default and is shown as a secondary result. AP is the all-point interpolated average precision of the pooled ranking.

Source files (numbers copied, not recomputed):

- `docs/week9/reeval_radius.json` (made by `docs/week9/reeval_radius.py` from the saved Week 3 detections): test and validation numbers at 25 px and 30 px.
- `docs/results/m0_<domain>.json`: run config (8000 iterations, seed 0, full case sets) and source-validation case counts.
- `docs/week9/official_eval/official_style_results.json`: official-style check at 30 px (evalutils matching, torchmetrics AP, grid threshold 0.50 to 0.99).

## 30 px (primary)

| Held-out domain | Test cases | Mitoses | Precision | Recall | F1 | AP | Source-val threshold | Source-val cases | Oracle F1 (diagnostic) |
|---|---|---|---|---|---|---|---|---|---|
| breast_carcinoma | 150 | 1721 | 0.762 | 0.764 | 0.763 | 0.831 | 0.760 | 36 | 0.765 |
| cutaneous_mast_cell_tumor | 50 | 2327 | 0.933 | 0.667 | 0.778 | 0.895 | 0.816 | 46 | 0.836 |
| lung_carcinoma | 44 | 855 | 0.756 | 0.559 | 0.643 | 0.716 | 0.800 | 47 | 0.669 |
| lymphosarcoma | 55 | 3959 | 0.889 | 0.574 | 0.698 | 0.812 | 0.728 | 45 | 0.752 |
| melanoma | 49 | 1150 | 0.845 | 0.788 | 0.815 | 0.891 | 0.751 | 46 | 0.816 |
| neuroendocrine_tumor | 55 | 639 | 0.623 | 0.671 | 0.646 | 0.706 | 0.735 | 45 | 0.666 |
| soft_tissue_sarcoma | 100 | 1286 | 0.747 | 0.839 | 0.790 | 0.878 | 0.679 | 41 | 0.800 |
| Macro mean (7 domains; cases and mitoses are totals) | 503 | 11937 | 0.794 | 0.694 | 0.733 | 0.819 | | | |

## 25 px (secondary)

| Held-out domain | Test cases | Mitoses | Precision | Recall | F1 | AP | Source-val threshold | Source-val cases | Oracle F1 (diagnostic) |
|---|---|---|---|---|---|---|---|---|---|
| breast_carcinoma | 150 | 1721 | 0.761 | 0.762 | 0.762 | 0.830 | 0.760 | 36 | 0.764 |
| cutaneous_mast_cell_tumor | 50 | 2327 | 0.933 | 0.666 | 0.777 | 0.894 | 0.816 | 46 | 0.836 |
| lung_carcinoma | 44 | 855 | 0.756 | 0.559 | 0.643 | 0.716 | 0.800 | 47 | 0.669 |
| lymphosarcoma | 55 | 3959 | 0.887 | 0.573 | 0.696 | 0.811 | 0.728 | 45 | 0.751 |
| melanoma | 49 | 1150 | 0.847 | 0.777 | 0.811 | 0.885 | 0.763 | 46 | 0.812 |
| neuroendocrine_tumor | 55 | 639 | 0.623 | 0.671 | 0.646 | 0.706 | 0.735 | 45 | 0.666 |
| soft_tissue_sarcoma | 100 | 1286 | 0.745 | 0.837 | 0.788 | 0.877 | 0.679 | 41 | 0.798 |
| Macro mean (7 domains; cases and mitoses are totals) | 503 | 11937 | 0.793 | 0.692 | 0.732 | 0.817 | | | |

## Official-style check at 30 px

The same saved detections scored with the official MIDOG matching code (evalutils `score_detection`) and torchmetrics AP, with the official threshold rule (grid 0.50 to 0.99 in steps of 0.01 on source validation, keep score > threshold). Matching gave the same true positives as `det_eval.py` at a fixed threshold in all seven domains. Differences come from the threshold rule (F1) and the AP method (AP).

| Held-out domain | Official-style F1 | Official-style AP | Official-style threshold | F1 (this repo) | AP (this repo) |
|---|---|---|---|---|---|
| breast_carcinoma | 0.763 | 0.826 | 0.76 | 0.763 | 0.831 |
| cutaneous_mast_cell_tumor | 0.776 | 0.889 | 0.82 | 0.778 | 0.895 |
| lung_carcinoma | 0.643 | 0.713 | 0.80 | 0.643 | 0.716 |
| lymphosarcoma | 0.692 | 0.806 | 0.74 | 0.698 | 0.812 |
| melanoma | 0.815 | 0.883 | 0.76 | 0.815 | 0.891 |
| neuroendocrine_tumor | 0.647 | 0.703 | 0.73 | 0.646 | 0.706 |
| soft_tissue_sarcoma | 0.789 | 0.872 | 0.67 | 0.790 | 0.878 |
| Macro mean | 0.732 | 0.813 | | 0.733 | 0.819 |

The 0.23 um/px setting (32.61 px) and the per-domain matching check are in `docs/week9/official_eval/official_style_results.md`. Per-case pixel size could not be checked on the laptop, so 30 px is applied to every domain.
