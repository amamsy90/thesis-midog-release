# Checkpoints and caches: Step 2 fair re-run (neuroendocrine tumor pilot)

Release: https://github.com/amamsy90/thesis-midog-release/releases/tag/checkpoints-2026-12-06
(tag `checkpoints-2026-12-06`, released 6 Dec 2026)

This is a technical inventory of the model weights, detection caches and run outputs that are too large for git.
It replaces the older `CHECKPOINTS.md` of the submission zip, which lists the earlier `outputs/` pilot checkpoints and not these runs.

## Files in the release

Download all five zip parts plus `SHA256SUMS.txt`. Every part is under 1.9 GB.

| Asset | Size (bytes) | Files | SHA-256 |
|---|---:|---:|---|
| `m0_and_small.zip` | 179,628,530 | 464 | `149a7f24db3a85d160430a5ffb35c958f4315c8a72380244f9d5118a0cbdf5c1` |
| `b3_part1.zip` | 1,616,418,004 | 50 | `17bb4597c086f272f9f796537502e3da8f2d0bd886a454bf150d32f3273da6a1` |
| `b3_part2.zip` | 1,616,645,961 | 50 | `a7d900c4a1ce6cbd655fea48d8f0f7a471c972ac59f6773ea387040f5ab14977` |
| `b3_part3.zip` | 1,293,259,728 | 40 | `b1e6b63172f5d5e33713fe704de8cab8ddbc99106c1933a1d0216a6b41701395` |
| `m0_candidates_eval.zip` | 7,885,442 | 4 | `e2b9cd5c6b8d2e294927cf97a92d2a4b115968c45c6793747c484d07479b651f` |

Total: 4,713,837,665 bytes (about 4.39 GiB) in 608 files; 5,088,524,548 bytes (about 4.74 GiB) uncompressed.
`SHA256SUMS.txt` and this file are attached to the release as well.

## Contents of each part

All paths are relative to the repository root.

### `m0_and_small.zip`

| Path | Files | Bytes | What it is |
|---|---:|---:|---|
| `outputs/m0/neuroendocrine_tumor/model.pt` | 1 | 173,402,275 | Source-only M0 detector for the neuroendocrine tumor fold (start model of every Step 2 run). SHA-256 `60a65f8c31e1f209de3c744f64c33f2eafb431f187e9513db85e41a2a25e02e1`, equal to `start_model_sha256` in every run manifest |
| `outputs/m0/neuroendocrine_tumor/test_dets.pkl` | 1 | 125,619 | M0 detections on 55 target-domain images (SHA-256 `8cf20909fd4563216f8435a78c94f387b9dc0fc79ff1a2887179f4c9d9afac3d`) |
| `outputs/m0/neuroendocrine_tumor/val_dets.pkl` | 1 | 69,379 | M0 detections on 45 source-validation images (SHA-256 `a5d6643d403b768ced14b32a0fffcb0dd304f5981033f58bb47acc532e9444ae`) |
| `results_step2/b2/neuroendocrine_tumor/` | 142 | 5,806,405 | B2 (classifier head) runs: 14 fair + 14 control, each with `cls_score.pt`, `dets.pkl`, `run_manifest.json`, `train_info.json`; plus `timing_b2_*.json` |
| `results_step2/b3/neuroendocrine_tumor/timing_b3_{fair,control}.json` | 2 | 2,175 | B3 timing only; the B3 run folders are in the `b3_part*.zip` files |
| `results_step2/correction/neuroendocrine_tumor/` | 216 | 15,972,435 | M (correction model) runs: 14 fair + 14 control + 14 legacy, each with `g.pt`, `scores.pkl`, `train.log`, `train_info.json`, `run_manifest.json`; feature caches `box_feats_fair_seed0.pkl` (1,887,354 bytes) and `box_feats_control_seed0.pkl` (661,150 bytes); `legacy_vs_original.json`; `timing_m_*.json` |
| `results_step2/eval/` | 5 | 1,911,076 | Evaluation of 2 Dec 2026: `step2_eval_r30.json`, `step2_summary_r30.csv`, `step2_per_case_r30.csv`, `step2_eval_r30.prefix.json`, and `eval_run_2dec.log` |
| `results_step2/eval_tiecheck/` | 2 | 48,138 | Tie re-check of 3 Dec 2026: `tiecheck_b0_b1_m.py` and `.json` |
| `results_step2/eval_srcdom_samepolicy/` | 4 | 28,456 | Source-domain same-policy table of 4 Dec 2026 (`compute_srcdom_samepolicy.py`, `provenance.json`, CSV, `.tex`) |
| `results_step2/manifests/` | 81 | 626,429 | Label manifests (`fair/` and `control/`, JSON and CSV, per K and draw) and `summary.csv` |
| `results_step2/logs/` | 9 | 25,682 | One log per step (`01_manifests.log` to `09_eval.log`) |

`train_state.pt` (optimizer state, 346,535,201 bytes) and `run.log` of the M0 folder are not included.
The files in `manifests/` are byte-identical to the originals.

### `m0_candidates_eval.zip` (added 6 Dec 2026, after the first release upload)

M0 candidate cache read by `scripts/step2/eval_step2.py` to score the M runs: `outputs/correction/neuroendocrine_tumor/m0_candidates_seed0/` with `target.pkl` (20,766,396 bytes, 55 images), `source_val.pkl` (11,262,122 bytes, 45 images), `run_manifest.json` and `check_vs_saved_m0.json`. Candidate positions, scores and 1024-d box features only. Made on 30 Oct 2026 with the same M0 `model.pt`. `source_train.pkl` (94,841,692 bytes, needed only to train M) is not included.
Without this part the evaluation stops with a `TypeError` at the first M row.

### `b3_part1.zip`, `b3_part2.zip`, `b3_part3.zip`

B3 (full fine-tuning) runs of `results_step2/b3/neuroendocrine_tumor/`. Each run folder holds `model.pt` (173,402,275 bytes), `dets.pkl`, `run_manifest.json` and `train_info.json`.

| Part | Run folders (all `_seed0`) |
|---|---|
| `b3_part1.zip` (10 runs) | `b3_control_K10_d0` to `b3_control_K10_d4`, `b3_control_K2_d0`, `_d1`, `_d2`, `_d4`, `b3_control_K5_d0` |
| `b3_part2.zip` (10 runs) | `b3_control_K5_d1` to `_d4`, `b3_fair_K10_d0` to `_d4`, `b3_fair_K2_d0` |
| `b3_part3.zip` (8 runs) | `b3_fair_K2_d1`, `_d2`, `_d4`, `b3_fair_K5_d0` to `_d4` |

The 28 runs are K in {2, 5, 10} and draws d0 to d4 for fair and control (draw d3 has no K=2 run: zero-mitosis draw, no model update).
K=1 runs update no model (threshold only), so there are no K=1 checkpoints.

## What the pickle files hold

`dets.pkl`, `test_dets.pkl` and `val_dets.pkl` are dictionaries keyed by image name. Each value is a tuple of three arrays (the first is N x 2 float32).
`scores.pkl` holds one float32 score array per image. `box_feats_*.pkl` hold, per image, box lists and 1024-d float16 box-head features.
None of them contains image pixels. Load them only from this release or your own runs (pickle executes code on load).

## How they were produced

- Training of the fair re-run: 23 Nov 2026 on the Ubuntu training laptop (RTX 5090 Laptop GPU). Clock on that laptop is America/Regina (UTC-6): M, B2 from about 1:26 PM, B3 from 1:51 PM to 3:47 PM.
- Evaluations: 2 Dec (`eval/`), 3 Dec (`eval_tiecheck/`), 4 Dec 2026 (`eval_srcdom_samepolicy/`).
- Code: `run_step2.sh`, `scripts/step2/*`, `src/midog_thesis/step2_labels.py` in this repository (added in commit `1f0d700`). Commit `972f2b4` changed only `scripts/step2/eval_step2.py` and `scripts/step2/smoke_step2.py` (annotation-path helper); training scripts are unchanged.
- Each `run_manifest.json` records `git_commit` `78caaeea0a9cc231d6e965fd2788209d27f50de9`, which is the HEAD of the training laptop's private repository at run time. The Step 2 files were not part of that commit, so use the files in this repository. See also `evidence/README.md`.
- Settings (identical for all runs): split file SHA-256 `1b587b7c8f60ed417bb1f8cdebe2a46d1e7c07be9f09036678afd5c233ea0c2b`; source threshold 0.7352259755; B3 500 iterations, batch 8, lr 0.001, bf16 autocast; M 300 steps, hidden 64, seed 0. Full settings are in each `run_manifest.json`.
- Software: `evidence/env_record.txt` (Ubuntu 26.04.1, driver 595.99.02, CUDA 13.0 runtime, cuDNN 9.24, PyTorch 2.14.1+cu130).
- `eval/step2_eval_r30.json` is the last evaluation pass; `logs/09_eval.log` also contains the earlier passes, which reported missing run files.

## Restore into the repository layout

```bash
cd <repo>                      # your clone of thesis-midog-release
sha256sum -c SHA256SUMS.txt    # run in the folder with the downloaded zips
for z in m0_and_small.zip b3_part1.zip b3_part2.zip b3_part3.zip m0_candidates_eval.zip; do unzip -o /path/to/$z -d .; done
```

This creates `outputs/m0/neuroendocrine_tumor/`, `outputs/correction/neuroendocrine_tumor/m0_candidates_seed0/` and `results_step2/` under the repository root. They are gitignored, so nothing needs to be committed. The full evaluation command is in the README, section "Run from the release".

Check the start model: `sha256sum outputs/m0/neuroendocrine_tumor/model.pt` must print `60a65f8c...e25e01e1` (see above).

## Edits made to the published copies

Text files (`.json`, `.log`, `.py`, `.csv`, `.tex`) were copied and edited: the training laptop's repository path was replaced with `<repo>` and any other home-directory path with `<home>`.
112 files were changed this way (mostly `label_manifest` paths in run manifests and paths in logs). No checkpoint, pickle or manifest content was altered, and the original files were not edited.

## Data licence and attribution

The models were trained and evaluated on the MIDOG++ dataset:

> Aubreville, M., Wilm, F., Stathonikos, N. et al. A comprehensive multi-domain dataset for mitotic figure detection. *Scientific Data* 10, 484 (2023). https://doi.org/10.1038/s41597-023-02327-4
> Data: https://doi.org/10.6084/m9.figshare.c.6615571.v1

MIDOG++ is released under Creative Commons Zero v1.0 Universal (CC0 1.0), which allows copying, modifying and redistributing without conditions. The MIDOG 2021 training data that MIDOG++ extends is CC BY 4.0 (https://doi.org/10.5281/zenodo.4643381); attribution is given here.
The weights and caches in this release contain no MIDOG++ images or annotations files. They are derived from them; the label manifests that were used for training are in `results_step2/manifests/`.
The code of the MIDOG++ repository (https://github.com/DeepMicroscopy/MIDOGpp) is under the MIT licence.
The release is for research use; no clinical use is intended or validated.
