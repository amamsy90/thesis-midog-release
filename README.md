# thesis-midog

**Limited-Label Adaptation for Mitotic Detection Across Tissue Domains** 

Dataset focus: **MIDOG++** (503 cases, 7 tissue domains, 11,937 mitotic figures).

## Compute

| Machine | Role |
|---------|------|
| AMD Windows PC (no CUDA) | Scaffold, docs, unit tests, dataset dry-run |
| NVIDIA Ubuntu laptop | CUDA PyTorch, training and evaluation |

There is no GPU and no raw images in this repository. Do not expect training to run here. Checkpoints are not in git. The checkpoints of the Step 2 fair re-run are in the GitHub release `checkpoints-2026-12-06` (see "Run from the release" below and `evidence/CHECKPOINTS.md`). The earlier pilot checkpoints stay on the author's NVIDIA laptop under `outputs/` (gitignored); `CHECKPOINTS.md` in the submission zip lists their paths and sizes. Week 3 M0 weights on that machine are `outputs/m0/<domain>/model.pt`. New runs do not read that path; they write `outputs/<experiment>/<domain>/<config-hash>_seed<S>/` and a `run_manifest.json` beside the checkpoint. See `docs/PROTOCOL.md` and `docs/NVIDIA_LAPTOP_HANDOFF.md`.

## Run from the release

This reproduces the Step 2 evaluation (neuroendocrine pilot, fair re-run) from the saved detections. It does not train anything and needs no GPU and no `torch`.

Requirements: Linux or macOS with Python 3.12, `uv`, `git`, `unzip`, and either `gh` (logged in) or `curl`. About 11 GB of free disk (4.7 GB of zips plus 5.1 GB unzipped; delete the zips afterwards). The MIDOG++ images (65 GB) are not needed; only the annotation file is.

```bash
# 1. clone and install (no torch: the evaluation does not import it)
git clone https://github.com/amamsy90/thesis-midog-release.git
cd thesis-midog-release
uv python install 3.12
uv venv --python 3.12 .venv
source .venv/bin/activate
uv sync

# 2. download the release assets and check them
mkdir ../release_dl && cd ../release_dl
gh release download checkpoints-2026-12-06 -R amamsy90/thesis-midog-release
# without gh: for f in m0_and_small.zip b3_part1.zip b3_part2.zip b3_part3.zip m0_candidates_eval.zip SHA256SUMS.txt; do
#   curl -fLO https://github.com/amamsy90/thesis-midog-release/releases/download/checkpoints-2026-12-06/$f; done
sha256sum -c SHA256SUMS.txt          # every line must say OK (macOS: shasum -a 256 -c)

# 3. restore into the repository folder (paths inside the zips are relative to the repository root)
cd ../thesis-midog-release
for z in m0_and_small.zip b3_part1.zip b3_part2.zip b3_part3.zip m0_candidates_eval.zip; do unzip -q -o ../release_dl/$z -d .; done

# 4. annotations: only the COCO JSON is read (about 2.8 MB)
mkdir -p data/raw/annotations
curl -fL -o data/raw/annotations/MIDOG++.json \
  https://raw.githubusercontent.com/DeepMicroscopy/MIDOGpp/main/databases/MIDOG++.json

# 5. evaluate
python scripts/step2/eval_step2.py --radius 30
```

The restore step creates `outputs/m0/neuroendocrine_tumor/`, `outputs/correction/neuroendocrine_tumor/m0_candidates_seed0/` and `results_step2/`. `results_step2/eval/` already holds the released results; step 5 overwrites them. The annotation file is the one from the authors' repository (`DeepMicroscopy/MIDOGpp`, CC0 data, see `evidence/CHECKPOINTS.md`); `python scripts/setup_data.py --limit 5` downloads the same file together with five images, but the images are not used here.

Expected output: the script prints the reference line (source threshold 0.7352, B0 F1 0.6113 with 95% interval [0.3147, 0.7393], 30 test cases, 308 mitoses) and then `written: .../results_step2/eval/step2_eval_r30.json, step2_summary_r30.csv, step2_per_case_r30.csv`. It took 42 s on a 24-core laptop.

Compare with the committed evidence. The three files must be byte-identical:

```bash
for f in step2_summary_r30.csv step2_per_case_r30.csv step2_eval_r30.json; do
  cmp results_step2/eval/$f evidence/step2_3dec/eval/$f && echo "$f identical"
done
```

`step2_summary_r30.csv` has 60 rows (B1, B2/B3/M fair and control, M legacy, per variant and K). If a run folder is missing, the script prints a warning and leaves those rows out, so a smaller table means a zip was not unzipped. Contents and checksums of every asset, and how the runs were produced, are in `evidence/CHECKPOINTS.md`. The checkpoints (`model.pt`, `g.pt`, `cls_score.pt`) are only read if you re-run training or inference; the evaluation reads the saved detections and scores. The pickle files hold coordinates, scores and box features only; load them only from trusted sources.

Last tested: 6 Dec 2026, fresh clone of commit `077f4d5` on the Ubuntu training laptop, without torch installed.

## Environment

```bash
uv python install 3.12
uv venv --python 3.12 .venv
source .venv/bin/activate          # Windows: .\.venv\Scripts\Activate.ps1
uv sync
```

`pyproject.toml` and `requirements.in` list the project dependencies, including `numpy`. `torch` and `torchvision` are not pinned: on the NVIDIA laptop install a CUDA build that matches `nvidia-smi` (see `docs/NVIDIA_LAPTOP_HANDOFF.md`). `src/midog_thesis/detection.py` and `src/midog_thesis/det_eval.py` are part of the package.

```bash
python -c "import midog_thesis.det_eval, midog_thesis.detection"
python -m pytest -q tests
```

## Key documents

- `docs/PROTOCOL.md`: the revised protocol (splits, adaptation and threshold choice per K, evaluation). Verified and preliminary parts are marked.
- `docs/results/BASELINE_TABLE.md`: verified seven-domain M0 baseline, full runs only, 30 px and 25 px.
- `docs/results/retinanet/SUMMARY.md`: my own RetinaNet baseline, seven domains (not the official MIDOG++ model).
- `docs/results/b0_b1/`: B0/B1 on the neuroendocrine case split (verified). `docs/results/{b2,b3,correction}/`: preliminary.
- `docs/week9/official_eval/`: check of the evaluator against the official MIDOG code.
- `docs/week9/inspected_target_cases.md` and `docs/week9/uni2h_vs_detector_features.md`.
- `evidence/CHECKPOINTS.md`: the Step 2 release assets (contents, sizes, SHA-256, how to restore).
- `CHECKPOINTS.md` (in the submission zip): where the earlier pilot weights are on the author's laptop.

## Run order

From the repository root, on the machine that holds the data:

```bash
python scripts/setup_data.py
python scripts/build_manifest.py
python scripts/prepare_rois.py
python scripts/make_splits.py
python scripts/make_target_split.py
python scripts/run_m0_fold.py --domain breast_carcinoma --iters 8000
bash scripts/run_m0_all.sh
python scripts/summarize_m0.py --run-dir outputs/m0/<domain>/<run>_seed<S>
bash scripts/run_retinanet_all.sh
```

What each step does:

1. `scripts/setup_data.py` checks the environment, downloads MIDOG++ (about 65 GB), and verifies counts. Annotation files are saved as `data/raw/annotations/MIDOG++.json` and `MIDOG++.sqlite`. Those names are the constants in `src/midog_thesis/paths.py`. The upstream figshare names `MIDOGpp.json` and `MIDOGpp.sqlite` are renamed. `--no-download` only checks disk. `--limit 5` fetches annotations and five images.
2. `scripts/build_manifest.py` writes `data/manifest.csv` (one row per case) from the COCO JSON and the images on disk.
3. `scripts/prepare_rois.py` decodes each TIFF to `data/processed/rois/<case>.npy`.
4. `scripts/make_splits.py` writes the source-only leave-one-domain-out splits `data/splits/lodo_<domain>.json` (seed 42). It writes nothing else.
5. `scripts/make_target_split.py` writes the case-level neuroendocrine split: 30 test cases, 25 pool cases, nested budgets K = 1, 2, 5, 10, five draws, seed 42. `min-mitoses-first` is off.
6. `scripts/run_m0_fold.py` trains the source-only M0 detector for one held-out domain. `scripts/run_m0_all.sh` runs the remaining folds. Each config and seed gets its own directory. A mismatch with `run_manifest.json` exits instead of reloading an old checkpoint. The matching radius is `--match-radius` (default 25 px). The MIDOG++ reference distance is 30 px and is not the default. Metrics go to `metrics.json` inside the run directory, not to `docs/results/m0_<domain>.json`.
7. `scripts/summarize_m0.py` with no arguments lists runs and writes nothing. `--run-dir` writes `summary.md` inside that run. `--write-historical` rebuilds the Week 3 table from the seven canonical `docs/results/m0_<domain>.json` files only.
8. `scripts/run_retinanet_all.sh` trains my own RetinaNet detector on all seven LODO folds (seed 0, 8000 iterations, log `outputs/retinanet/all.log`). One fold: `python scripts/run_retinanet_fold.py --domain neuroendocrine_tumor --seed 0 --iters 8000 --bs 8 --lr 0.01 --workers 10`. Runs with `--tag`, `--max-*-cases` or `--debug` go to `outputs/retinanet_smoke/` and are debug runs only. Summary: `docs/results/retinanet/SUMMARY.md`.

The verified baseline table is `docs/results/BASELINE_TABLE.md`. It is built from the saved Week 3 detections re-scored at 30 px and 25 px (`docs/week9/reeval_radius.py`) and checked against the official code (`docs/week9/official_eval/`).

### Target adaptation on neuroendocrine (Week 9-10)

These use the case-level split from step 5 and the Week 3 M0 neuroendocrine-fold model `outputs/m0/neuroendocrine_tumor/model.pt` with its saved detections.

```bash
python scripts/run_b0_b1.py --detector m0 --official-style    # B0/B1, CPU only, re-scores saved detections
python scripts/run_b0_b1.py --detector retinanet               # B0/B1 for the RetinaNet LODO detector
python scripts/run_b2_head.py                                  # B2, cls_score layer only (GPU)
python scripts/run_b3_finetune.py                              # B3, full fine-tuning (GPU)
python scripts/run_correction_model.py                         # M, correction model on frozen M0 features (GPU, then CPU)
```

- B0 keeps the source-validation threshold. B1 picks the threshold on the K labelled cases. `--official-style` needs `evalutils` (a separate venv, see `docs/week9/official_eval/README.md`).
- B2 trains only `roi_heads.box_predictor.cls_score`. B3 fine-tunes the whole detector. M trains a small network on the frozen detector's features with a source anchor. Settings were fixed before running.
- K = 1 and labelled sets with zero mitoses get no model update (threshold only, or the source threshold).
- Run folders: `outputs/{b0_b1,b2,b3,correction}/neuroendocrine_tumor/<config>_seed0/` with `run_manifest.json` and `train.log`. Results: `docs/results/{b0_b1,b2,b3,correction}/neuroendocrine_tumor_m0.{json,md}`.
- B0/B1 are the verified adaptation results. B2, B3 and M are preliminary.

`python scripts/check_env.py` is the CPU-safe environment check. `docs/results/target_split_check.md` is the case-count report for the checked-in neuroendocrine split.

## Splits

- `data/splits/lodo_<domain>.json`: source-only leave-one-domain-out, seed 42. Used for the M0 and RetinaNet baselines.
- `data/splits/target_neuroendocrine_case_split.json`: case-level adaptation split, 30 test and 25 pool cases, K = 1, 2, 5, 10, five nested draws, seed 42. Used for B0 to B3 and M.

The old annotation-level few-shot splits (Weeks 4 to 6) took labelled mitoses from test cases. They, the code that made them, and the pilot code that used them were removed. They remain in git history (commit 2d025d7 and earlier). Details are in `docs/PROTOCOL.md`.

## Submission zip

```bash
make submission-zip
# or: .venv/bin/python scripts/make_submission_zip.py
```

`make` uses `.venv/bin/python` when it exists (then `python3`, then `python`), so no venv needs to be activated. Override with `make PYTHON=/path/to/python submission-zip`.

This writes `dist/thesis-midog-code.zip` with `scripts/`, `src/`, `tests/`, `README.md`, `pyproject.toml`, `requirements.in`, `uv.lock`, the manifest, and the generated split files. It also adds `docs/` (protocol, results, baseline table, Week 9 notes), the small text files written by runs under `outputs/` (training logs, `run_manifest.json`, metrics) as `run_logs/outputs/...`, and a generated `CHECKPOINTS.md` that lists the checkpoint paths and sizes of the runs in the package (the earlier `outputs/` pilot runs, not the Step 2 release). It leaves out raw images, processed arrays, caches, model checkpoints, `third_party/`, `docs/week8/`, generated official-evaluation folders, debug runs (`outputs/retinanet_smoke/`), logs of removed pilots, and empty marker files.

## Layout

```
configs/default.yaml
data/manifest.csv
data/raw/                         # TIFFs and annotations, gitignored
data/splits/lodo_*.json           # source-only baseline
data/splits/target_neuroendocrine_case_split.json   # case-level adaptation split
src/midog_thesis/                 # detection.py, det_eval.py, b0_b1.py, b2.py, b3.py, correction.py, paths.py, runs.py
scripts/                          # setup, manifest, splits, M0, RetinaNet, B0 to B3, M, submission zip
tests/                            # pytest
docs/PROTOCOL.md                  # revised protocol
docs/results/BASELINE_TABLE.md    # verified M0 baseline
docs/results/retinanet/SUMMARY.md
docs/results/{b0_b1,b2,b3,correction}/
docs/week9/                       # evaluator checks, inspected cases, UNI2-h note
outputs/                          # run directories and checkpoints, gitignored
```
