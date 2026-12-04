#!/usr/bin/env bash
# Source-only LODO. New runs go to outputs/m0/<domain>/<config-hash>_seed<S>/.
cd "$(dirname "$0")/.." && source .venv/bin/activate
for d in neuroendocrine_tumor soft_tissue_sarcoma; do
  python scripts/run_m0_fold.py --domain $d --iters 8000 > outputs/m0_${d}_stdout.log 2>&1
done
echo ALL_FOLDS_DONE > outputs/m0_all_done.txt
