"""Detection evaluation for MIDOG-style mitotic-figure detection.

Matching (`match_image`)
    Centre distance in pixels. Predictions are considered in descending score
    order, with a stable sort, so equal scores keep their incoming order.
    A prediction is a true positive when its centre is within `radius` pixels
    of an unmatched ground-truth centre. The ground truth taken is the nearest
    unmatched centre. Each ground truth is matched at most once. A later
    prediction that also falls inside the radius of an already matched ground
    truth is a false positive: it is counted, it is not dropped, and it is not
    a second true positive. Predictions with no unmatched ground truth inside
    the radius are false positives. Unmatched ground truths stay in `n_gt` and
    are the false negatives once a threshold is applied.

    The default radius is `RADIUS` = 25 px (half of the 50 px box used in this
    repo). `OFFICIAL_MIDOGPP_RADIUS` = 30 px is the MIDOG++ reference matching
    distance. It is not the default. Published Week 3 numbers used 25 px.
    Callers that write results must record the radius they passed in.

Average precision (`average_precision`)
    One ranking pooled across images, not the mean of per-image AP. Scores are
    sorted descending with a stable sort. Recall uses the total ground-truth
    count as the denominator. Interpolation is the VOC all-point precision
    envelope: precision at a recall is the maximum precision at any equal or
    higher recall. The curve starts at recall 0, precision 1. It stops at the
    recall of the lowest-scoring detection; recall is not extended to 1.
    If there are no ground truths or no predictions, AP is 0.

Threshold metrics (`prf_at`, `best_f1_threshold`, `evaluate`)
    A detection is kept when its score is >= the threshold. Precision, recall
    and F1 use the pooled true-positive and false-positive counts and the
    total ground-truth count. `best_f1_threshold` returns the score on that
    pooled ranking that maximises F1. It does not match again. `evaluate`
    records `match_radius_px` on the returned dict; the radius is the value
    the caller says was used in `match_image`, and this function does not
    re-match.
"""
from __future__ import annotations

import numpy as np

RADIUS = 25.0
OFFICIAL_MIDOGPP_RADIUS = 30.0


def match_image(pred_xy: np.ndarray, scores: np.ndarray, gt_xy: np.ndarray, radius: float = RADIUS):
    """Greedy one-to-one matching by descending score.

    Returns (scores_sorted, is_tp_sorted, n_gt). See the module docstring for
    how duplicates and unmatched ground truths are counted. `radius` defaults
    to RADIUS (25 px), not OFFICIAL_MIDOGPP_RADIUS (30 px).
    """
    pred_xy = np.asarray(pred_xy, float).reshape(-1, 2); gt_xy = np.asarray(gt_xy, float).reshape(-1, 2)
    scores = np.asarray(scores, float)
    order = np.argsort(-scores, kind="stable")
    tp = np.zeros(len(order), bool)
    taken = np.zeros(len(gt_xy), bool)
    for k, i in enumerate(order):
        if len(gt_xy) == 0:
            break
        d = np.hypot(*(gt_xy - pred_xy[i]).T)
        d[taken] = np.inf
        j = int(np.argmin(d))
        if d[j] <= radius:
            taken[j] = True; tp[k] = True
    return scores[order], tp, len(gt_xy)


def pool(results):
    """results: iterable of (scores, tp, n_gt) -> pooled arrays (sorted by score desc) and total n_gt."""
    s = np.concatenate([r[0] for r in results]) if results else np.zeros(0)
    t = np.concatenate([r[1] for r in results]) if results else np.zeros(0, bool)
    n = int(sum(r[2] for r in results))
    o = np.argsort(-s, kind="stable")
    return s[o], t[o], n


def average_precision(s: np.ndarray, tp: np.ndarray, n_gt: int) -> float:
    """All-point interpolated AP over pooled detections.

    The integral stops at the recall of the lowest kept score. It is not the
    mean of per-image AP. See the module docstring.
    """
    if n_gt == 0 or len(s) == 0:
        return 0.0
    ctp = np.cumsum(tp); cfp = np.cumsum(~tp)
    rec = ctp / n_gt; prec = ctp / np.maximum(ctp + cfp, 1)
    mrec = np.concatenate([[0.0], rec, [rec[-1]]]); mpre = np.concatenate([[1.0], prec, [0.0]])
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def prf_at(s: np.ndarray, tp: np.ndarray, n_gt: int, thr: float) -> dict:
    keep = s >= thr
    ntp = int(tp[keep].sum()); nfp = int(keep.sum() - ntp)
    p = ntp / max(ntp + nfp, 1); r = ntp / max(n_gt, 1)
    f = 2 * p * r / max(p + r, 1e-12)
    return dict(threshold=float(thr), tp=ntp, fp=nfp, fn=int(n_gt - ntp), precision=p, recall=r, f1=f)


def best_f1_threshold(s: np.ndarray, tp: np.ndarray, n_gt: int, default: float = 0.5) -> float:
    """Threshold (a score value) maximising F1 on the pooled detections."""
    if len(s) == 0 or n_gt == 0:
        return default
    ctp = np.cumsum(tp); cfp = np.cumsum(~tp)
    p = ctp / (ctp + cfp); r = ctp / n_gt
    f = 2 * p * r / np.maximum(p + r, 1e-12)
    return float(s[int(np.argmax(f))])


def evaluate(per_image, thr: float, radius: float = RADIUS) -> dict:
    """Pool `per_image` and score at `thr`.

    `per_image` must already have been matched at `radius`. This function does
    not match again. It records that radius on the result dict.
    """
    s, tp, n = pool(per_image)
    out = prf_at(s, tp, n, thr)
    out.update(ap=average_precision(s, tp, n), n_gt=n, n_pred_total=int(len(s)), match_radius_px=float(radius))
    return out
