# Revised protocol (Week 10)

This replaces the earlier split protocol. Verified parts are marked "verified". Parts that ran before the supervisor feedback are marked "preliminary" and will not be extended until agreed. On 2 November 2026 the supervisor (Dr. Gilani) described the K = 1 rule as acceptable; written confirmation, requested on 24 November 2026, is pending.

## 1. Source-only baseline (verified)

- Split: leave-one-domain-out (LODO), `scripts/make_splits.py` writes `data/splits/lodo_<domain>.json`, seed 42.
- Test = every case of the held-out domain. Validation = a seeded 10% (at least 1) of the cases of each other domain. Train = the other source cases. No target label is used.
- Detector: M0, Faster R-CNN ResNet-50-FPN v2 (`scripts/run_m0_fold.py`), 8000 iterations, batch 8, lr 0.01, seed 0. A second detector, my own RetinaNet (`scripts/run_retinanet_fold.py`), uses the same split, schedule and evaluator.
- Operating threshold: the score that maximises F1 on the pooled source-validation cases.
- Results: `docs/results/BASELINE_TABLE.md` (M0, seven domains, full runs only) and `docs/results/retinanet/SUMMARY.md`.

## 2. Target split for adaptation (verified)

- Target domain: neuroendocrine tumor, 55 cases. `scripts/make_target_split.py` writes `data/splits/target_neuroendocrine_case_split.json`, seed 42.
- The unit is the whole case. 30 test cases (308 mitoses) and 25 adaptation-pool cases (331 mitoses). Test and pool are disjoint.
- Budgets K = 1, 2, 5 and 10 labelled cases. Five draws. In each draw the pool is shuffled once and the K cases are the first K of that order, so the budgets are nested.
- The minimum-mitoses selection option (`--min-mitoses-first`) is off (0). Cases are drawn at random.
- Labels for adaptation and for threshold choice come only from the K cases of the draw. Test labels are used only for the final score.
- The split was tested on the real manifest. Counts: `docs/results/target_split_check.md`.

The earlier annotation-level few-shot sets (Weeks 4 to 6) took labelled mitoses from cases that stayed in the test set (case leakage). That sampler, those split files and the code that used them were removed from the package. They remain only in git history (commit 2d025d7 and earlier). Their results are not used to choose a method.

## 3. Adaptation and threshold choice within each K

Detector in all methods: the M0 neuroendocrine-fold model, trained only on the six source domains.

- B0 (verified): no target labels. Keep the source-validation threshold, 0.735 at 30 px.
- B1 (verified): no model update. The threshold is the score that maximises F1 on the pooled detections of the K labelled cases (keep score >= threshold, `det_eval.best_f1_threshold`). There is no fixed grid: every detection score on those cases is a candidate. The official-style check uses the official grid 0.50 to 0.99 in steps of 0.01 (keep score > threshold).
- K = 1 (described by the supervisor as acceptable on 2 November 2026, written confirmation pending; no model training takes place): the single case is used only to choose the threshold. No model is updated. Reason: one case holds 0 to 5 mitoses in the five draws (4, 5, 1, 0, 4), too few to both train and choose a threshold; a trained method would only re-choose the threshold.
- Zero-mitosis draws: if the K labelled cases have no mitoses (draw 3 at K = 1 and K = 2), F1 is undefined there. The source threshold is kept and no model is updated. The draw is not replaced.
- B2, B3 and M (preliminary): settings were fixed before any result was seen and are the same for every K and draw. Seed 0. K = 1 and zero-mitosis draws are not trained.
  - B2: only the classification layer (`roi_heads.box_predictor.cls_score`) is trained. 300 iterations, batch 8, SGD lr 0.001, 20 warm-up, cosine.
  - B3: full fine-tuning of every layer from M0. 500 iterations, batch 8, SGD lr 0.001, 50 warm-up, cosine, gradient clip 10.
  - M: correction model. M0 is frozen. A small network (1025 to 64 to 1, last layer starts at zero) adds a correction to the M0 score logit, using the 1024-d box-head feature of each candidate plus the logit. Loss: BCE on labelled target candidates plus 1.0 times mean(g squared) on source-training candidates. Adam, lr 0.001, 300 steps.
  - Variant a: threshold picked again on the same K cases after the update (in-sample). Variant b: keep the M0 source-validation threshold 0.735.

## 4. Evaluation

- Test set: the 30 neuroendocrine test cases, the same for every method, K and draw.
- Matching: one-to-one, highest score first, centre distance. 30 px is primary (MIDOG++ reference 7.5 um at 0.25 um/px). 25 px is secondary.
- Metrics: precision, recall and F1 at the chosen threshold, and AP. AP in result files is the all-point AP from `det_eval.py`. The official-style check (evalutils matching, torchmetrics AP) gave the same matches and AP within 0.01 in all seven domains (`docs/week9/official_eval/`).
- Report the mean and sd over the five draws.
- Oracle thresholds tuned on the test cases are diagnostic only. They are never used to choose a method or an operating threshold.
- Source drift (B2, B3, M): change in F1 and AP on the 45 source-validation cases of the neuroendocrine LODO fold, at threshold 0.735.

## 5. Inspected cases and independence

- Which target cases and results were already looked at, and when: `docs/week9/inspected_target_cases.md`. All 55 neuroendocrine cases were evaluated with M0 in Week 3, before the split was fixed. The split uses only per-case mitosis counts and the seed, not any model result.
- Patient independence cannot be verified. The MIDOG++ metadata have no patient ID, so each case is treated as one patient. This assumption is written in the split file.

## 6. Run folders and checkpoints

- Each configuration and seed writes its own folder, `outputs/<experiment>/<domain>/<config>_seed<S>/`, with `run_manifest.json`. A folder whose settings do not match is refused, not reused.
- Checkpoints are not in the package. `CHECKPOINTS.md` lists them.
