import numpy as np
from midog_thesis.det_eval import match_image, pool, average_precision, prf_at, best_f1_threshold, evaluate


def test_both_radii_run_and_default_stays_25():
    """25 px is the repo default. 30 px is the MIDOG++ reference distance. Both must run."""
    from midog_thesis.det_eval import OFFICIAL_MIDOGPP_RADIUS, RADIUS, evaluate
    assert RADIUS == 25.0
    assert OFFICIAL_MIDOGPP_RADIUS == 30.0
    gt = np.array([[0.0, 0.0]])
    pred = np.array([[28.0, 0.0]])  # 28 px from the only ground truth
    sc = np.array([0.9])
    _, tp25, n = match_image(pred, sc, gt, radius=25)
    _, tp30, _ = match_image(pred, sc, gt, radius=30)
    _, tp_default, _ = match_image(pred, sc, gt)
    assert n == 1
    assert tp25.tolist() == [False]
    assert tp30.tolist() == [True]
    assert tp_default.tolist() == tp25.tolist()
    scored = evaluate([match_image(pred, sc, gt, radius=25)], 0.5, radius=25)
    assert scored["match_radius_px"] == 25.0


def test_matching_radius_and_no_double_match():
    gt = np.array([[100, 100], [300, 300]])
    pred = np.array([[110, 100], [112, 100], [300, 326], [301, 301]])  # 2nd dup, 3rd just out of radius
    sc = np.array([0.9, 0.8, 0.7, 0.6])
    s, tp, n = match_image(pred, sc, gt)
    assert n == 2 and tp.tolist() == [True, False, False, True]


def test_perfect_and_empty():
    gt = np.array([[10, 10], [200, 200]])
    r = match_image(gt + 3, np.array([0.9, 0.8]), gt)
    s, tp, n = pool([r])
    assert average_precision(s, tp, n) == 1.0
    m = prf_at(s, tp, n, 0.5)
    assert m["f1"] == 1.0 and m["fn"] == 0
    r0 = match_image(np.zeros((0, 2)), np.zeros(0), gt)
    assert pool([r0])[2] == 2 and average_precision(*pool([r0])) == 0.0


def test_ap_known_value():
    # ranking: TP, FP, TP with 2 GT -> precisions at recall .5,1.0 = 1, 2/3 -> AP = .5*1 + .5*(2/3)
    s = np.array([.9, .8, .7]); tp = np.array([True, False, True])
    assert abs(average_precision(s, tp, 2) - (0.5 + 0.5 * 2 / 3)) < 1e-9


def test_best_threshold():
    s = np.array([.9, .8, .7, .1]); tp = np.array([True, True, False, False])
    t = best_f1_threshold(s, tp, 2)
    assert t == 0.8 and prf_at(s, tp, 2, t)["f1"] == 1.0
