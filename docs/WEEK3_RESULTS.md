# Week 3 results: M0 leave-one-domain-out detector baseline

**What this is:** the M0 mitotic-figure detector under leave-one-domain-out (LODO) on MIDOG++. Backbone is Faster R-CNN R50-FPN-v2 initialised from the default torchvision COCO-pretrained weights (not UNI features). Protocol: hold out one tissue domain for test; train on the other six; pick the detection score threshold that maximises F1 on a *source-domain* validation split only (no target-domain tuning). Eval uses centre-distance matching on whole ROIs with sliding-window inference. Scripts: `scripts/run_m0_fold.py`, `scripts/run_m0_all.sh` / `scripts/run_m0_rest.sh`, `scripts/summarize_m0.py`. Per-fold JSON: `docs/results/m0_<domain>.json`; aggregate: `docs/results/m0_summary.{json,md}`.

**Caveats (read before citing):** single seed (seed 0); no confidence intervals; threshold chosen on source-domain val only (oracle-thr F1 on test is diagnostic only, not a method); wall-clock times from `timing_s.total_s` (neuroendocrine_tumor resumed mid-training at iter 7000, so its reported train time undercounts full 8000 iters). Checkpoints and raw detections stay on the author's NVIDIA laptop under `outputs/m0/<domain>/` (gitignored; not in this repo).

**Matching radius:** centre distance, 25 px (`det_eval.RADIUS`). The MIDOG++ reference distance is 30 px. These numbers were computed at 25 px. The JSON files do not store the radius because that field was added later; they were not rewritten. New runs record `match_radius_px` and write to `outputs/m0/<domain>/<config>_seed<S>/` instead of reusing `outputs/m0/<domain>/`.

**Summary script:** `python scripts/summarize_m0.py --write-historical` rebuilds `m0_summary.md` from these seven files only. With no arguments the script lists runs and writes nothing.

Config (all folds): 8000 iters, batch 8, lr 0.01, 10 workers, seed 0, full val/test cases.

## Per-held-out-domain test metrics

| held-out domain | test ROIs | GT MF | F1 | precision | recall | AP | val thr | val F1 (source) | oracle-thr F1 (test, diagnostic) | time (min) |
|---|---|---|---|---|---|---|---|---|---|---|
| breast_carcinoma | 150 | 1721 | 0.762 | 0.761 | 0.762 | 0.830 | 0.760 | 0.819 | 0.764 | 34 |
| cutaneous_mast_cell_tumor | 50 | 2327 | 0.777 | 0.933 | 0.666 | 0.894 | 0.816 | 0.812 | 0.836 | 31 |
| lung_carcinoma | 44 | 855 | 0.643 | 0.756 | 0.559 | 0.716 | 0.800 | 0.808 | 0.669 | 31 |
| lymphosarcoma | 55 | 3959 | 0.696 | 0.887 | 0.573 | 0.811 | 0.728 | 0.795 | 0.751 | 31 |
| melanoma | 49 | 1150 | 0.811 | 0.847 | 0.777 | 0.885 | 0.763 | 0.819 | 0.812 | 31 |
| neuroendocrine_tumor | 55 | 639 | 0.646 | 0.623 | 0.671 | 0.706 | 0.735 | 0.746 | 0.666 | 18 |
| soft_tissue_sarcoma | 100 | 1286 | 0.788 | 0.745 | 0.837 | 0.877 | 0.679 | 0.779 | 0.798 | 38 |
| **macro mean (domains)** | | | 0.732 | 0.793 | 0.692 | 0.817 | | | | |
| **micro (pooled counts)** | | 11937 | 0.738 | 0.820 | 0.671 | | | | | |

## Per-fold runtime (from `timing_s`)

| held-out domain | train (min) | val infer (min) | test infer (min) | total (min) | notes |
|---|---|---|---|---|---|
| breast_carcinoma | 27.5 | 1.2 | 5.3 | 34.0 | |
| cutaneous_mast_cell_tumor | 28.0 | 1.5 | 1.6 | 31.1 | |
| lung_carcinoma | 28.1 | 1.5 | 1.3 | 31.0 | |
| lymphosarcoma | 27.8 | 1.5 | 1.6 | 30.9 | |
| melanoma | 27.4 | 1.4 | 1.7 | 30.5 | |
| neuroendocrine_tumor | 8.2 | 4.3 | 5.6 | 18.1 | resumed at iter 7000; train_s is residual only |
| soft_tissue_sarcoma | 33.3 | 1.4 | 3.3 | 38.0 | |

## Observations (from the numbers above)

- Macro test F1 is 0.732 (AP 0.817). Hardest held-out domains by F1/AP: lung_carcinoma (F1 0.643, AP 0.716) and neuroendocrine_tumor (F1 0.646, AP 0.706). Easiest: melanoma (F1 0.811, AP 0.885) and soft_tissue_sarcoma (F1 0.788, AP 0.877).
- Source-val F1 is higher than held-out test F1 on every fold (gap ~0.01–0.17), consistent with domain shift. The largest val→test F1 drops are lung_carcinoma (0.808→0.643) and lymphosarcoma (0.795→0.696).
- Oracle threshold on test (diagnostic only) lifts F1 most on lymphosarcoma (0.696→0.751) and cutaneous_mast_cell_tumor (0.777→0.836), i.e. part of the gap is threshold miscalibration under shift, not only ranking failure.
- Mast-cell fold has high precision (0.933) but low recall (0.666); lymphoma similarly precision-heavy (0.887 / 0.573). Soft-tissue sarcoma is the opposite (recall 0.837 > precision 0.745).
- This M0 detector F1 is *not* comparable to Week 2 frozen patch-classification F1 (different task, candidate-centred patches vs full-ROI detection).

## Next

Few-shot adaptation on the held-out domain, compared against this M0 LODO baseline. (Update: adaptation now uses the case-level protocol in `docs/PROTOCOL.md`, K = 1, 2, 5, 10 whole cases.)
