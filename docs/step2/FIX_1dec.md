# Step-2 evaluator fixes — 1 Dec 2026 (instructor comments C06 / C07)

## C06 — tied-score threshold bug in `scripts/step2/eval_step2.py` (`fp_at_tp`)

Old code returned the FP count at the index where cumulative TP first reaches the target, plus the score at that index as the threshold. When several detections share that score, applying the threshold keeps the **whole tied group**, so the reported FP was too small.

Instructor's counter-example: scores `[0.9, 0.8, 0.8]`, TP flags `[0, 1, 0]`, target TP = 1.
- Old: FP = 1, threshold 0.8 — but applying 0.8 keeps all three detections and gives **FP = 2**.
- New: the complete tied group is included (`keep = (s >= thr).sum()`), so FP = 2.

The same fix was applied to all three copies of the function:
- `1_Experiment/week11/step2/step2_scripts.zip` → `scripts/step2/eval_step2.py` (this package)
- `1_Experiment/matched_fp/matched_sensitivity_fp.py`
- `1_Experiment/week11_shared_labels/files/week11/week11_matched_fp.py`

Regression test `tests/test_tied_score.py` covers 8 cases per file (instructor's example, no-tie cases, tie at the boundary, whole-list tie, unreachable target recall, target = 0): **24/24 PASS** across the three files.

## C07 — Float/Double ROIAlign mismatch in the synthetic smoke test

`src/midog_thesis/detection.py` (`gt_box_features`) built the proposal tensor without a dtype, so NumPy float64 boxes reached `box_roi_pool` under bf16 autocast and raised a Float/Double ROIAlign mismatch in the synthetic pipeline. Now the proposal tensor is explicitly `dtype=torch.float32`, and the class-1 detection boxes/scores in `_tile_forward` are cast with `.float()` before `box_roi_pool`.

This is a dtype cast only — **it changes no reported number**. It makes the synthetic smoke test pass in environments that hit the mismatch; the reported patient results were produced on the laptop where the runs already completed (the 17-check diagnostic copy passed with the same cast).

## What still has to be recomputed on the laptop (not on this machine)

`step2_eval_r30.json` (Table IV matched-sensitivity FP) was produced before the tie fix. Exact recomputation needs `data/raw/annotations/MIDOG++.json`, `data/manifest.csv`, the split JSONs and the M0 / per-run detection caches, which are not in this package. On the laptop, from the repository root:

```
.venv/bin/python scripts/step2/eval_step2.py --out-root results_step2
```

Compare `eval/step2_eval_r30.json` before/after: only rows whose matched threshold lands inside a tied-score group can change; all other values are identical by construction. Any changed row must be mirrored into Table IV of the conference paper and the proposal (tab_matched_fp).
