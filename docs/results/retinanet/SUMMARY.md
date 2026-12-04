# Own RetinaNet baseline, seven held-out domains

Status: verified full runs of my own training. This is not the official MIDOG++ reference model. It is a second detector next to M0, trained with the same LODO splits, sampler, schedule (8000 iterations, batch 8, SGD lr 0.01, 300 warm-up, cosine), tiled inference, evaluator and threshold rule as M0. Seed 0, one run per fold, no confidence intervals.

Model: torchvision `retinanet_resnet50_fpn_v2` from COCO weights, anchors halved, tile 512 px. Details are in the docstring of `scripts/run_retinanet_fold.py`.

Train all folds: `bash scripts/run_retinanet_all.sh` (log `outputs/retinanet/all.log`). One fold: `python scripts/run_retinanet_fold.py --domain neuroendocrine_tumor --seed 0 --iters 8000 --bs 8 --lr 0.01 --workers 10`.

Source files: `docs/results/retinanet/<domain>_seed0.json` (`by_radius`). Threshold = F1-maximising score on the pooled source-validation cases, picked again at each radius. Oracle F1 is tuned on the test cases and is diagnostic only.

## 30 px (primary)

| Held-out domain | Test cases | Mitoses | Precision | Recall | F1 | AP | Source-val threshold | M0 F1 | M0 AP |
|---|---|---|---|---|---|---|---|---|---|
| breast_carcinoma | 150 | 1721 | 0.792 | 0.700 | 0.743 | 0.827 | 0.461 | 0.763 | 0.831 |
| cutaneous_mast_cell_tumor | 50 | 2327 | 0.930 | 0.689 | 0.792 | 0.897 | 0.461 | 0.778 | 0.895 |
| lung_carcinoma | 44 | 855 | 0.714 | 0.680 | 0.696 | 0.740 | 0.422 | 0.643 | 0.716 |
| lymphosarcoma | 55 | 3959 | 0.852 | 0.629 | 0.724 | 0.812 | 0.418 | 0.698 | 0.812 |
| melanoma | 49 | 1150 | 0.871 | 0.788 | 0.827 | 0.898 | 0.469 | 0.815 | 0.891 |
| neuroendocrine_tumor | 55 | 639 | 0.735 | 0.664 | 0.697 | 0.749 | 0.453 | 0.646 | 0.706 |
| soft_tissue_sarcoma | 100 | 1286 | 0.822 | 0.774 | 0.797 | 0.872 | 0.410 | 0.790 | 0.878 |
| Macro mean | | | | | 0.754 | 0.828 | | 0.733 | 0.819 |

## 25 px (secondary)

| Held-out domain | Test cases | Mitoses | Precision | Recall | F1 | AP | Source-val threshold | M0 F1 | M0 AP |
|---|---|---|---|---|---|---|---|---|---|
| breast_carcinoma | 150 | 1721 | 0.789 | 0.697 | 0.740 | 0.819 | 0.461 | 0.762 | 0.830 |
| cutaneous_mast_cell_tumor | 50 | 2327 | 0.930 | 0.688 | 0.791 | 0.897 | 0.461 | 0.777 | 0.894 |
| lung_carcinoma | 44 | 855 | 0.713 | 0.678 | 0.695 | 0.739 | 0.422 | 0.643 | 0.716 |
| lymphosarcoma | 55 | 3959 | 0.852 | 0.629 | 0.724 | 0.811 | 0.418 | 0.696 | 0.811 |
| melanoma | 49 | 1150 | 0.866 | 0.783 | 0.823 | 0.892 | 0.469 | 0.811 | 0.885 |
| neuroendocrine_tumor | 55 | 639 | 0.735 | 0.664 | 0.697 | 0.749 | 0.453 | 0.646 | 0.706 |
| soft_tissue_sarcoma | 100 | 1286 | 0.819 | 0.771 | 0.795 | 0.869 | 0.410 | 0.788 | 0.877 |
| Macro mean | | | | | 0.752 | 0.825 | | 0.732 | 0.817 |

M0 columns are copied from `docs/results/BASELINE_TABLE.md` for comparison. The RetinaNet B0/B1 results on the neuroendocrine case split are in `docs/results/b0_b1/neuroendocrine_tumor_retinanet.md`.
Debug and smoke runs (`outputs/retinanet_smoke/`) are not in this table and not in the submission package.
