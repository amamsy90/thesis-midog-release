#!/usr/bin/env bash
# Step 2 driver: shared label manifests, then M (fast), B2, B3 in fair and control mode, then evaluation.
# Run from anywhere; it changes to the repository root. Everything is written to results_step2/ (new folder).
# Existing outputs/ and docs/results/ are only read. Finished runs are skipped when re-started (same settings).
#   bash run_step2.sh            # everything
#   bash run_step2.sh m          # manifests + M only (minutes once features are cached)
#   bash run_step2.sh b2 | b3 | eval
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-.venv/bin/python}
WHAT=${1:-all}
LOG=results_step2/logs
mkdir -p "$LOG"
stamp() { date '+%Y-%m-%d %H:%M:%S'; }
run() { local name=$1; shift; echo "[$(stamp)] start $name"; "$PY" "$@" 2>&1 | tee -a "$LOG/$name.log"; echo "[$(stamp)] end $name"; }

run 01_manifests scripts/step2/build_label_manifests.py
if [[ $WHAT == all || $WHAT == m ]]; then
  run 02_m_legacy  scripts/step2/run_step2_m.py --mode fair --legacy-labels
  run 03_m_fair    scripts/step2/run_step2_m.py --mode fair
  run 04_m_control scripts/step2/run_step2_m.py --mode control
fi
if [[ $WHAT == all || $WHAT == b2 ]]; then
  run 05_b2_fair    scripts/step2/run_step2_b2.py --mode fair
  run 06_b2_control scripts/step2/run_step2_b2.py --mode control
fi
if [[ $WHAT == all || $WHAT == b3 ]]; then
  run 07_b3_fair    scripts/step2/run_step2_b3.py --mode fair
  run 08_b3_control scripts/step2/run_step2_b3.py --mode control
fi
run 09_eval scripts/step2/eval_step2.py --radius 30
echo "[$(stamp)] step 2 finished ($WHAT). Summary: results_step2/eval/step2_summary_r30.csv"
