"""Regression test for the tied-score matched-sensitivity bug (instructor comment C06, 30 Nov 2026).

Submitted evaluator returned FP=1 at threshold 0.8 for scores [0.9,0.8,0.8] with TP labels [0,1,0],
but applying that threshold gives FP=2. Fixed evaluator must return FP=2.
Run:  python test_tied_score.py
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np

FILES = [str(Path(__file__).resolve().parents[1] / "scripts" / "step2" / "eval_step2.py")]


def load(path):
    # Execute ONLY the fp_at_tp function body (avoids heavy module-level imports).
    src = open(path, encoding="utf8").read()
    start = src.index("def fp_at_tp(")
    end = src.index("\n\n", src.index("return int(keep - tp_keep), thr", start))
    ns = {"np": np}
    exec(src[start:end], ns)
    return ns["fp_at_tp"]


def main():
    failures = 0
    for f in FILES:
        try:
            fp_at_tp = load(f)
        except ValueError:
            print("SKIP (no fp_at_tp):", f)
            continue
        cases = [
            # (scores, tp flags, target, expected_fp, expected_thr)
            ([0.9, 0.8, 0.8], [0, 1, 0], 1, 2, 0.8),       # instructor's example
            ([0.9, 0.7, 0.5], [1, 1, 0], 1, 0, 0.9),       # no ties
            ([0.9, 0.7, 0.5], [1, 1, 0], 2, 0, 0.7),       # no ties, deeper target
            ([0.9, 0.8, 0.8, 0.7], [0, 1, 0, 1], 1, 2, 0.8),  # tied group then more
            ([0.9, 0.8, 0.8, 0.7], [0, 1, 0, 1], 2, 2, 0.7),  # target reached below the tie
            ([0.8, 0.8, 0.8], [0, 0, 1], 1, 2, 0.8),       # whole list tied at same score
        ]
        for s, tp, target, want_fp, want_thr in cases:
            fp, thr = fp_at_tp(np.array(s, float), np.array(tp, bool), target)
            ok = fp == want_fp and abs(thr - want_thr) < 1e-9
            if not ok:
                failures += 1
            print(f"{'PASS' if ok else 'FAIL'} {Path(f).name:28s} s={s} tp={tp} target={target} -> fp={fp} (want {want_fp}), thr={thr:.2f} (want {want_thr})")
        fp, thr = fp_at_tp(np.array([0.9, 0.8]), np.array([1, 0], bool), 5)
        ok = fp is None and thr is None
        if not ok:
            failures += 1
        print(f"{'PASS' if ok else 'FAIL'} {Path(f).name:28s} unreachable target -> (None, None)")
        fp, thr = fp_at_tp(np.array([0.9]), np.array([1], bool), 0)
        ok = fp == 0 and thr == float("inf")
        if not ok:
            failures += 1
        print(f"{'PASS' if ok else 'FAIL'} {Path(f).name:28s} target=0 -> (0, inf)")
    print("\nTOTAL FAILURES:", failures)
    return failures


if __name__ == "__main__":
    sys.exit(main())

