# Step 2: fair re-run of the neuroendocrine pilot

These files add a fair re-run of B2, B3 and M with one shared label set, plus no-label control runs.
They do not change any existing file. Everything new is written to `results_step2/`.

## What was unfair before

- All three methods used the same K labelled pool cases of each draw (run_b2_head.py:57, run_b3_finetune.py:51, run_correction_model.py:113).
- B2 and B3 trained on crops from `detection.CropSampler` with the full MIDOG++ annotations of those cases (run_b2_head.py:45 and 71, b2.py:54; run_b3_finetune.py:45 and 66, b3.py:36).
- That sampler gives every mitosis box as class 1 and every imposter (hard negative) box as class 2 (detection.py:36, 113-114).
- It also centres 25% of the crops on an imposter (p_hn = 0.25, detection.py:97-98).
- M got labels only through `correction.candidate_labels` (run_correction_model.py:125, correction.py:96-102).
- A candidate counted as 1 only if it matched a mitosis within 30 px. Everything else counted as 0.
- M never read the imposter boxes ("hn"), so imposters carried no information for M.
- M also never saw labelled mitoses that M0 had missed (no candidate within 30 px). B2 and B3 did see them.
- Small point: b3.py:36 does not pass p_mf and p_hn, so it uses the CropSampler defaults (0.5 and 0.25). These equal the B3 schedule, so the result is the same.

## What changed

- `build_label_manifests.py` writes one label file (manifest) per mode, K and draw, as JSON and CSV.
- A fair manifest holds every mitosis box and every imposter box of the K pool cases.
- B2, B3 and M all read the same manifest file, and each run records the manifest hash.
- B2 and B3 now build their crop annotations only from the manifest. In fair mode these are the same boxes as before, so their training is unchanged.
- M now trains on all M0 candidates of the K cases, labelled as before.
- M also gets one extra example per manifest box, taken from the frozen M0 box head on that box. Mitosis boxes are 1 and imposter boxes are 0.
- This mirrors B2 and B3, because torchvision adds the labelled boxes to the ROI-head proposals during training.
- All other M settings (g, features, loss, source anchor, 300 steps, seed 0) are imported unchanged from run_correction_model.py.
- The B2 and B3 schedules are imported unchanged from run_b2_head.py and run_b3_finetune.py.
- The K = 1 rule and the zero-mitosis rule are unchanged.

## What control means

- A control run uses the same cases, start model, steps, seed, crops, augmentation and schedule as the fair run.
- It uses no human target label.
- Its "mitosis" boxes are M0's own detections with score 0.735 or higher, as 50 x 50 px boxes. Every MIDOG++ box is 50 x 50 px.
- It has no imposter boxes.
- These labels hold nothing M0 does not already know, so any change in a control run comes from extra training on the target images, not from labels.
- Fair minus control on the same draws therefore shows the effect of the labels.
- Control rows use the same skip list as fair rows, so the two can be paired draw by draw.
- I chose this over shuffled labels because shuffled labels add wrong information, which would make the labels look more useful than they are.
- One difference is built in: control runs have no imposters, so B2 and B3 take random tissue crops in place of imposter-centred crops.

## Safety checks in the code

- The split file must be the seed 42 pilot split (sha256 1b587b7c...), with 30 test cases (308 mitoses) and 25 pool cases (331).
- The source threshold is recomputed from the source-validation detections, and the run stops if it is not 0.7352 (0.735).
- The fair counts in every manifest must equal the counts stored in the split file.
- No test case may appear in any manifest or training set. Every runner checks this again.
- A manifest that was edited by hand fails its hash check.
- Nothing is written to `outputs/` or `docs/`. A finished run is never overwritten.

## Files

- `run_step2.sh`: runs everything in order.
- `scripts/step2/common.py`: shared setup and checks.
- `src/midog_thesis/step2_labels.py`: the shared label builder and the guards.
- `scripts/step2/build_label_manifests.py`: writes the manifests.
- `scripts/step2/run_step2_m.py`, `run_step2_b2.py`, `run_step2_b3.py`: one runner per method, each with `--mode fair` or `--mode control`.
- `scripts/step2/eval_step2.py`: the evaluation.
- `scripts/step2/smoke_step2.py`: the smoke test on fake data.
- `tests/test_step2_labels.py`: the unit tests.

## Commands

Run these from the repository folder:

```bash
cd ~/thesis-midog
.venv/bin/python -m pytest -q tests/test_step2_labels.py
.venv/bin/python scripts/step2/smoke_step2.py
bash run_step2.sh m      # manifests, M legacy check, M fair, M control, evaluation
bash run_step2.sh b2     # B2 fair and control, evaluation
bash run_step2.sh b3     # B3 fair and control, evaluation
bash run_step2.sh        # or everything at once
```

- `run_step2_m.py --mode fair --legacy-labels` re-runs M with the old labels and compares it with the saved M scores. The difference should be 0, which shows the new code matches the old run.
- If a step stops, run the same command again. Finished runs are skipped.

## Expected outputs

- `results_step2/manifests/{fair,control}/K<K>_d<draw>.json` and `.csv`, plus `summary.csv`.
- `results_step2/correction/neuroendocrine_tumor/m_{fair,control,legacy}_K<K>_d<draw>_seed0/` with g.pt, scores.pkl, train.log and train_info.json.
- `results_step2/b2/neuroendocrine_tumor/b2_{fair,control}_K<K>_d<draw>_seed0/` with cls_score.pt and dets.pkl.
- `results_step2/b3/neuroendocrine_tumor/b3_{fair,control}_K<K>_d<draw>_seed0/` with model.pt (about 173 MB each) and dets.pkl.
- `results_step2/eval/step2_summary_r30.csv` gives one row per method, variant and K, with:
  - F1, its 95% interval, and the paired difference against B0, against B1 and against the control;
  - false positives per test case at the method's threshold (variant b is 0.735);
  - false positives per test case at matched sensitivity, with paired intervals.
- `step2_eval_r30.json` holds every row. `step2_per_case_r30.csv` holds the per-case counts.
- `results_step2/logs/` holds one log per step.
- Variant a re-picks the threshold on the K labelled cases. Variant b keeps 0.735.
- The interval method is the same as before: 2000 case resamples of the 30 test cases, seed 0, percentile 2.5 and 97.5.
- As a check, B0 should come out as F1 0.611 with interval [0.315, 0.739], as in the earlier results.
- B2 fair and B3 fair use the same labels as the original runs, so they should be close to the old results. GPU training may not be bit-identical.

## Runtime

These times come from the earlier pilot run logs (run_logs in the code zip):

- B2: about 25 to 28 s of training per run, 14 runs, plus about 6 min of inference. That is about 13 min per mode.
- B3: about 100 to 110 s of training plus 160 to 180 s of inference per run, 14 runs. That is about 65 min per mode.
- M: 1 to 4 s of training per run. The candidate cache took about 18 min, but it is reused read-only from `outputs/correction/`.
- The new M box-feature step has never run on the real data, so its time is unknown. It is one detector pass per labelled box.
- The smoke test has not been timed on the GPU laptop. On a CPU-only machine it took about 6 min.
- B3 saves 28 models of about 173 MB each, about 4.9 GB in total.
