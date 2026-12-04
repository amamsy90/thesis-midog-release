#!/usr/bin/env bash
# Run the official MIDOG25 Track 1 evaluate.py (official_src/, unmodified logic) on a converted folder, without docker.
# evaluate.py hard-codes /input, /output and /opt/ml/input/data/ground_truth; a copy is made in which ONLY those three path
# strings are replaced. Usage: bash run_official_evaluate.sh gc_neuroendocrine_tumor
set -e
cd "$(dirname "$0")"; RUN="$1"; PY=${PY:-$HOME/official_eval_venv/bin/python}
mkdir -p "$RUN/output" "$RUN/_run"; cp official_src/helpers.py "$RUN/_run/"
sed -e "s#Path(\"/input\")#Path(\"$PWD/$RUN/input\")#" -e "s#Path(\"/output\")#Path(\"$PWD/$RUN/output\")#" \
    -e "s#Path(\"/opt/ml/input/data/ground_truth\")#Path(\"$PWD/$RUN/ground_truth\")#" official_src/evaluate.py > "$RUN/_run/evaluate_paths.py"
diff <(cat official_src/evaluate.py) "$RUN/_run/evaluate_paths.py" || true
(cd "$RUN/_run" && CUDA_VISIBLE_DEVICES= GRAND_CHALLENGE_MAX_WORKERS=2 nice -n 19 "$PY" evaluate_paths.py)
echo "metrics: $RUN/output/metrics.json"
