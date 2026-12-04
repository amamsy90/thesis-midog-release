# Tie check for Dr. Gilani's comment C06 (3 Dec 2026)

Input: the training-laptop results archive `thesis_results_20261203.tar.gz` (SHA-256 fc9fdcb2…1661, matches SHA256.txt), extracted.
Data used: per-run detections (`results_step2/{b2,b3}/…/dets.pkl`; M = M0 reference points from `outputs/b2/neuroendocrine_tumor/m0_reference_seed0/dets.pkl` with `results_step2/correction/…/scores.pkl`), the neuroendocrine ground truth (`docs/week9/official_eval/gc_neuroendocrine_tumor/ground_truth/ground_truth.json`, mm at 0.25 um/px → ×4000 px), and the 30 test cases from `step2_per_case_r30.csv`.

Method: an independent matcher (30 px, one-to-one, highest score first). The matched-sensitivity point is computed two ways for every trained run: the old rule (crossing index) and the tie-safe rule (whole tied-score group at that threshold).

Results (`tie_check_output.txt`):
- The matcher reproduces the reported TP and FP of all 168 run–threshold pairs in `step2_eval_r30.json`, and B0 (195 TP, 135 FP; matched point 0.739 → 132 FP = 4.40 per case).
- **The tie rule changes the matched point in 0 of 84 trained runs** (B2, B3, M; fair and control; K = 2, 5, 10). No run has an unreachable B0 recall.
- Mean matched FP/case equals Table IV. At K = 2 the table's means include draw 3, which is untrained and equals B0 (4.40): for example B2, (4 × 4.26 + 4.40) / 5 = 4.29.

Conclusion: Table IV is unchanged under the tie-safe rule, so no table needs regenerating. The C07 evidence package should still contain the fixed `eval_step2.py` from `step2_scripts.zip`.
