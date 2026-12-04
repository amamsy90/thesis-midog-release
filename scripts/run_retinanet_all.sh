#!/usr/bin/env bash
# RetinaNet baseline, all 7 LODO folds sequentially (seed 0). Log: outputs/retinanet/all.log; marker: outputs/retinanet/all_done.txt
cd "$(dirname "$0")/.." || exit 1
export PYTHONPATH=src
mkdir -p outputs/retinanet
rm -f outputs/retinanet/all_done.txt
for d in neuroendocrine_tumor breast_carcinoma cutaneous_mast_cell_tumor lung_carcinoma lymphosarcoma melanoma soft_tissue_sarcoma; do
  echo "=== $(date '+%F %T') start $d" 
  .venv/bin/python scripts/run_retinanet_fold.py --domain "$d" --seed 0 --iters 8000 --bs 8 --lr 0.01 --workers 10 || echo "!!! $d FAILED rc=$?"
  echo "=== $(date '+%F %T') end $d"
done >> outputs/retinanet/all.log 2>&1
echo "finished $(date '+%F %T')" > outputs/retinanet/all_done.txt
