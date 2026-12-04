# Evidence for the conference paper and Thesis I proposal (3 Dec 2026)

This branch adds the Step 2 fair re-run code and the evaluation evidence behind the neuroendocrine pilot
(Tables II–IV of the conference paper).

| Item | Where | Notes |
|---|---|---|
| Step 2 code (shared label manifests, B2/B3/M fair and control runs, evaluator) | `scripts/step2/`, `src/midog_thesis/step2_labels.py`, `run_step2.sh` | From `step2_scripts.zip` (1 Dec 2026, SHA-256 `21cfc08f…5b49`) |
| Description of the fair re-run and the change log | `docs/step2/README_step2.md`, `docs/step2/step2_vs_original.diff` | |
| Fixes of 1 Dec 2026 (tied-score threshold, ROIAlign float32 cast) | `docs/step2/FIX_1dec.md`, `src/midog_thesis/detection.py`, `tests/test_tied_score.py` | `python tests/test_tied_score.py` → 0 failures |
| Evaluation outputs: JSON/CSV results, per-case counts, run logs, label manifests | `evidence/step2_3dec/` | Contents of `C07_evidence_3dec.zip` (3 Dec 2026, 98 files, SHA-256 `62c0635e…19f3f`) |
| Tie re-check of Table IV (84 runs, unchanged) | `evidence/tie_check_3dec/` | |
| Software environment | `evidence/ENVIRONMENT.md` | |

## Rules recorded in `docs/PROTOCOL.md`

- K = 1: the single labelled case only chooses the threshold; no model is updated. Described by the supervisor as acceptable on 2 November 2026 (written confirmation pending); no model training takes place.
- Zero-mitosis draws (draw 3 at K = 1 and K = 2): the source threshold is kept and no model is updated.

## ROIAlign float32 cast

The cast removes a Float/Double ROIAlign error that occurred only in the synthetic smoke test, where float64 boxes reached
`box_roi_pool` under bf16 autocast. The reported runs pass boxes as float32 (`scripts/step2/run_step2_m.py`, line 50).
A dtype mismatch in ROIAlign stops the run with an error rather than changing numbers, and the cast does nothing to float32 input.
No reported run needed repeating.

## Not in this repository

- Model checkpoints and per-run detection caches are too large for git and are listed in the run manifests.
- The MIDOG++ images and annotations must be downloaded separately (see `scripts/download_midogpp.md`).
- The training runs were made from local commit `1407720` on the training laptop. This branch re-adds the Step 2 code from the archived package,
  so file contents match the package, not that commit's full history.
