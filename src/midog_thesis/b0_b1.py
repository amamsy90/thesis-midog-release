"""B0 / B1 on a case-level target split (pure functions, no I/O).

B0: source-only detector, operating threshold picked on source-validation cases. No target labels.
B1: same detections; the threshold is picked to maximise F1 on the K labelled pool cases of one draw.
    If those K cases hold zero mitoses, F1 is undefined there, so the source-validation threshold is
    kept (fallback to B0) and the row is flagged fallback_no_mitoses=True. The draw is not redrawn.
Thresholds use det_eval semantics: keep score >= thr; `best_f1_threshold` returns a score value.
"""
from __future__ import annotations

import numpy as np

from midog_thesis import det_eval as E


def gt_centres(boxes) -> np.ndarray:
    g = np.asarray(boxes, float).reshape(-1, 4)
    return np.stack([(g[:, 0] + g[:, 2]) / 2, (g[:, 1] + g[:, 3]) / 2], 1) if len(g) else np.zeros((0, 2))


def match_cases(cases, dets, gts, radius):
    """dets[c] = (xy, scores, ...), gts[c] = (n,2) centres -> list of match_image results."""
    return [E.match_image(dets[c][0], dets[c][1], gts[c], radius=radius) for c in cases]


def pick_threshold(cases, matched: dict, source_thr: float):
    """F1-maximising threshold on `cases`. Returns (threshold, fallback_no_mitoses, n_gt_labelled)."""
    s, tp, n = E.pool([matched[c] for c in cases])
    if n == 0:
        return float(source_thr), True, 0
    return E.best_f1_threshold(s, tp, n), False, int(n)


def score(cases, matched: dict, thr: float, radius: float) -> dict:
    return E.evaluate([matched[c] for c in cases], thr, radius=radius)


def summarise(rows, keys=("precision", "recall", "f1", "threshold")) -> dict:
    out = {}
    for k in keys:
        v = np.array([r[k] for r in rows], float)
        out[k] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0}
    out["n_draws"] = len(rows)
    out["n_fallback_no_mitoses"] = int(sum(bool(r["fallback_no_mitoses"]) for r in rows))
    return out


def run_b0_b1(split: dict, dets: dict, val_dets: dict, gts: dict, radius: float) -> dict:
    """Full B0/B1 table for one detector at one radius. `gts` must cover val and target cases."""
    test = list(split["test"])
    val_cases = list(val_dets)
    vs, vtp, vn = E.pool(match_cases(val_cases, val_dets, gts, radius))
    src_thr = E.best_f1_threshold(vs, vtp, vn)
    target_cases = test + list(split["pool"])
    matched = dict(zip(target_cases, match_cases(target_cases, dets, gts, radius)))
    b0 = score(test, matched, src_thr, radius)
    b0["source_val_threshold"] = float(src_thr)
    b0["source_val_f1"] = E.prf_at(vs, vtp, vn, src_thr)["f1"]
    b0["n_source_val_cases"] = len(val_cases)
    rows = []
    for d in split["draw_subsets"]:
        for k in split["ks"]:
            lab = list(d["budgets"][str(k)])
            assert not set(lab) & set(test), "labelled case in test set"
            thr, fb, n_lab = pick_threshold(lab, matched, src_thr)
            m = score(test, matched, thr, radius)
            rows.append({"draw": int(d["draw"]), "K": int(k), "labelled_cases": lab, "labelled_mitoses": n_lab,
                         "threshold": float(thr), "fallback_no_mitoses": fb,
                         **{x: m[x] for x in ("precision", "recall", "f1", "tp", "fp", "fn")}})
    per_k = {str(k): summarise([r for r in rows if r["K"] == k]) for k in split["ks"]}
    s, tp, n = E.pool([matched[c] for c in test])
    oracle = E.prf_at(s, tp, n, E.best_f1_threshold(s, tp, n))
    oracle["DIAGNOSTIC_ONLY_tuned_on_test"] = True
    return {"radius_px": float(radius), "test_cases": len(test), "test_mitoses": int(n), "ap_test": b0["ap"],
            "B0": b0, "B1_per_K": per_k, "B1_rows": rows, "oracle_test_diagnostic": oracle}
