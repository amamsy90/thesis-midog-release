# Official-style evaluation of the saved M0 detections (Week 9)

Files (nothing under outputs/ or src/ was changed by these scripts):
- official_style_eval.py: re-scores outputs/m0/<domain>/test_dets.pkl in official style and with her det_eval.py (import only). Writes official_style_results.json.
- make_table.py: builds official_style_results.md (tables, macro means, plain-English reading).
- diag_neuroendocrine.py / .txt: threshold sensitivity on the validation cases, and a check that matching gives equal TP counts.
- to_grand_challenge.py: converts saved detections to the MIDOG 2025 Track 1 container layout (points in mm).
- run_official_evaluate.sh: runs official_src/evaluate.py without docker (see below).
- official_src/: unmodified copies of evaluate.py, helpers.py, requirements.txt, Dockerfile from DeepMicroscopy/MIDOG25_T1_evaluation_docker, commit 5a872de (2025-12-30). See SOURCE.txt.
- gc_neuroendocrine_tumor/: converter demonstration (55 images, 639 GT points, 0.25 um/px, threshold 0.73) and the metrics.json from evaluate.py. It is generated output (2.9 MB), not in git and not in the submission zip. Recreate it with the to_grand_challenge.py and run_official_evaluate.sh commands below. Its result is recorded in container_vs_reimplementation.txt.
- container_vs_reimplementation.txt: evaluate.py output against official_style_eval.py for all 7 domains (identical to 4 decimals).

Run (CPU only, separate venv ~/official_eval_venv, Python 3.12, CPU torch 2.14.1, torchmetrics 1.9.0, evalutils 0.5.0, numpy 2.3.5):
    cd <repo>
    nice -n 19 ~/official_eval_venv/bin/python docs/week9/official_eval/official_style_eval.py
    ~/official_eval_venv/bin/python docs/week9/official_eval/make_table.py
    ~/official_eval_venv/bin/python docs/week9/official_eval/to_grand_challenge.py --domain neuroendocrine_tumor --um-per-px 0.25
    bash docs/week9/official_eval/run_official_evaluate.sh gc_neuroendocrine_tumor

Running the unmodified official evaluate.py: it hard-codes /input, /output and /opt/ml/input/data/ground_truth. run_official_evaluate.sh makes a copy
in which only those three path strings are replaced (the diff is printed). It needs helpers.py, psutil, torchmetrics, evalutils==0.5.0 and numpy < 2.4,
because evaluate.py calls np.trapz, which numpy 2.4 and later no longer has. The docker image itself was not run.

Not verified:
- Per-case pixel size. Raw TIFFs are not on the laptop. 0.25 um/px (R 30 px) and 0.23 um/px (R 32.61 px) are applied to every domain as two settings. Per the paper's Table 1 only neuroendocrine, melanoma and parts of breast are 0.23.
- torchmetrics version. The official requirements.txt pins only evalutils==0.5.0. torchmetrics is unpinned (the Dockerfile uses python:3.11-slim and installs the latest at build time), so the organisers' version is unknown. Used here: 1.9.0. Other versions may change AP in the third decimal.
- The 'roi type' is set to hotspot and 'tumor domain' to a domain index in the converted ground truth; they only affect the per-ROI-type and per-domain rows of evaluate.py.
- The official F1 here comes from MIDOG++ repo evaluation.py (grid threshold on validation), not from the container, which has no threshold search (participants set it). The paper's text says mean of per-image F1; the code pools counts. This run pools.
- Source-validation cases and detections come from the saved Week 3 runs; the test sets are the full held-out target domains (her LODO protocol), not the MIDOG++ paper's hold-out split.
