## Setting R30_0.25um: 0.25 um/px, radius 30.00 px, AP box half side 45.00 px

| Domain | test cases | Official P | Official R | Official F1 | Official AP | Official thr | Hers P | Hers R | Hers F1 | Hers AP | Hers thr | dF1 (hers-off) | dAP (hers-off) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| breast_carcinoma | 150 | 0.762 | 0.764 | 0.763 | 0.826 | 0.76 | 0.762 | 0.764 | 0.763 | 0.831 | 0.760 | -0.000 | +0.005 |
| cutaneous_mast_cell_tumor | 50 | 0.935 | 0.664 | 0.776 | 0.889 | 0.82 | 0.933 | 0.667 | 0.778 | 0.895 | 0.816 | +0.001 | +0.006 |
| lung_carcinoma | 44 | 0.756 | 0.559 | 0.643 | 0.713 | 0.80 | 0.756 | 0.559 | 0.643 | 0.716 | 0.800 | -0.000 | +0.003 |
| lymphosarcoma | 55 | 0.895 | 0.564 | 0.692 | 0.806 | 0.74 | 0.889 | 0.574 | 0.698 | 0.812 | 0.728 | +0.006 | +0.006 |
| melanoma | 49 | 0.848 | 0.785 | 0.815 | 0.883 | 0.76 | 0.845 | 0.788 | 0.815 | 0.891 | 0.751 | +0.000 | +0.009 |
| neuroendocrine_tumor | 55 | 0.619 | 0.678 | 0.647 | 0.703 | 0.73 | 0.623 | 0.671 | 0.646 | 0.706 | 0.735 | -0.001 | +0.003 |
| soft_tissue_sarcoma | 100 | 0.742 | 0.844 | 0.789 | 0.872 | 0.67 | 0.747 | 0.839 | 0.790 | 0.878 | 0.679 | +0.001 | +0.006 |
| **macro mean** | | 0.794 | 0.694 | 0.732 | 0.813 | | 0.794 | 0.694 | 0.733 | 0.819 | | +0.001 | +0.005 |

Same threshold, different matching (F1 on test): official matching at her threshold / her matching at the official threshold

| Domain | official matching, her thr | her matching, official thr | official F1 (own thr) | her F1 (own thr) |
|---|---|---|---|---|
| breast_carcinoma | 0.763 | 0.763 | 0.763 | 0.763 |
| cutaneous_mast_cell_tumor | 0.778 | 0.776 | 0.776 | 0.778 |
| lung_carcinoma | 0.643 | 0.643 | 0.643 | 0.643 |
| lymphosarcoma | 0.698 | 0.692 | 0.692 | 0.698 |
| melanoma | 0.815 | 0.815 | 0.815 | 0.815 |
| neuroendocrine_tumor | 0.646 | 0.647 | 0.647 | 0.646 |
| soft_tissue_sarcoma | 0.790 | 0.789 | 0.789 | 0.790 |

## Setting R32.61_0.23um: 0.23 um/px, radius 32.61 px, AP box half side 48.91 px

| Domain | test cases | Official P | Official R | Official F1 | Official AP | Official thr | Hers P | Hers R | Hers F1 | Hers AP | Hers thr | dF1 (hers-off) | dAP (hers-off) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| breast_carcinoma | 150 | 0.763 | 0.764 | 0.763 | 0.828 | 0.76 | 0.763 | 0.764 | 0.763 | 0.832 | 0.760 | -0.000 | +0.005 |
| cutaneous_mast_cell_tumor | 50 | 0.935 | 0.664 | 0.776 | 0.890 | 0.82 | 0.933 | 0.667 | 0.778 | 0.896 | 0.816 | +0.001 | +0.006 |
| lung_carcinoma | 44 | 0.756 | 0.559 | 0.643 | 0.713 | 0.80 | 0.756 | 0.559 | 0.643 | 0.716 | 0.800 | -0.000 | +0.002 |
| lymphosarcoma | 55 | 0.895 | 0.564 | 0.692 | 0.807 | 0.74 | 0.889 | 0.574 | 0.698 | 0.813 | 0.728 | +0.006 | +0.005 |
| melanoma | 49 | 0.848 | 0.785 | 0.815 | 0.884 | 0.76 | 0.845 | 0.788 | 0.815 | 0.893 | 0.751 | +0.000 | +0.009 |
| neuroendocrine_tumor | 55 | 0.619 | 0.678 | 0.647 | 0.704 | 0.73 | 0.541 | 0.718 | 0.617 | 0.706 | 0.658 | -0.030 | +0.002 |
| soft_tissue_sarcoma | 100 | 0.742 | 0.844 | 0.789 | 0.873 | 0.67 | 0.747 | 0.839 | 0.790 | 0.878 | 0.679 | +0.001 | +0.005 |
| **macro mean** | | 0.794 | 0.694 | 0.732 | 0.814 | | 0.782 | 0.701 | 0.729 | 0.819 | | -0.003 | +0.005 |

Same threshold, different matching (F1 on test): official matching at her threshold / her matching at the official threshold

| Domain | official matching, her thr | her matching, official thr | official F1 (own thr) | her F1 (own thr) |
|---|---|---|---|---|
| breast_carcinoma | 0.763 | 0.763 | 0.763 | 0.763 |
| cutaneous_mast_cell_tumor | 0.778 | 0.776 | 0.776 | 0.778 |
| lung_carcinoma | 0.643 | 0.643 | 0.643 | 0.643 |
| lymphosarcoma | 0.698 | 0.692 | 0.692 | 0.698 |
| melanoma | 0.815 | 0.815 | 0.815 | 0.815 |
| neuroendocrine_tumor | 0.617 | 0.647 | 0.647 | 0.617 |
| soft_tissue_sarcoma | 0.790 | 0.789 | 0.789 | 0.790 |

Versions used: {'torch': '2.14.1+cpu', 'torchmetrics': '1.9.0', 'numpy': '2.3.5', 'cuda_available': False}

## Reading (plain English)

Matching is not the source of any difference. On the saved detections the official matching code (evalutils score_detection, run as in evaluate.py) and her matching give the same true-positive count in all seven domains at a fixed threshold. F1 differs only through the threshold. Her threshold is any score value that maximises validation F1; the official rule searches the grid 0.50 to 0.99 in steps of 0.01 and keeps score > thr. At 30 px the two F1 values are within 0.006 in every domain (macro 0.732 official-style, 0.733 hers). AP is where the two differ: her distance-matched AP is higher in every domain, by 0.003 to 0.009 (macro 0.819 against 0.813). No domain differs by more than 0.01 in AP. At the 0.23 um/px setting (32.61 px) the only difference above 0.01 is neuroendocrine F1: 0.647 official-style against 0.617 hers. This comes from the threshold. The validation F1 curve is almost flat there (0.7486 at her threshold 0.658 against 0.7485 at the grid threshold 0.73 on 45 validation cases), so a tiny change moves the chosen threshold a lot and the test F1 with it. AP does not depend on the threshold and is the same to 0.002 at both radii. The per-case pixel size is not known on this laptop, so the 32.61 px setting is a sensitivity run applied to all domains, not an exact per-case result.
