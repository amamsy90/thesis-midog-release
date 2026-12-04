#!/usr/bin/env bash
# Source-only LODO M0 folds (breast_carcinoma was the Week 3 pilot and is not in this loop).
# Each invocation writes outputs/m0/<domain>/<config-hash>_seed<S>/ and does not
# reload outputs/m0/<domain>/model.pt. Week 3 metrics in docs/results stay put.
cd "$(dirname "$0")/.." && source .venv/bin/activate
for d in cutaneous_mast_cell_tumor lung_carcinoma lymphosarcoma melanoma neuroendocrine_tumor soft_tissue_sarcoma; do
  python scripts/run_m0_fold.py --domain $d --iters 8000 > outputs/m0_${d}_stdout.log 2>&1
done
echo ALL_FOLDS_DONE > outputs/m0_all_done.txt
