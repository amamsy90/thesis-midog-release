import numpy as np
from midog_thesis import b0_b1 as B


def _split():
    return {"test": ["t1"], "pool": ["p0", "p1"], "ks": [1, 2],
            "draw_subsets": [{"draw": 0, "budgets": {"1": ["p0"], "2": ["p0", "p1"]}}]}


def _data():
    far = [5000.0, 5000.0]
    gts = {"v": np.array([[0.0, 0.0]]), "t1": np.array([[0.0, 0.0], [100.0, 0.0]]),
           "p0": np.zeros((0, 2)), "p1": np.array([[0.0, 0.0]])}
    dets = {"t1": (np.array([[1.0, 0], [101.0, 0], far]), np.array([0.9, 0.4, 0.95])),
            "p0": (np.array([far]), np.array([0.99])),
            "p1": (np.array([[2.0, 0], far]), np.array([0.3, 0.2]))}
    val = {"v": (np.array([[1.0, 0], far]), np.array([0.8, 0.7]))}
    return dets, val, gts


def test_zero_mitoses_falls_back_to_source_threshold():
    dets, val, gts = _data()
    r = B.run_b0_b1(_split(), dets, val, gts, radius=25)
    src = r["B0"]["source_val_threshold"]
    assert src == 0.8
    k1 = [x for x in r["B1_rows"] if x["K"] == 1][0]
    assert k1["fallback_no_mitoses"] is True and k1["threshold"] == src
    assert k1["f1"] == r["B0"]["f1"]
    k2 = [x for x in r["B1_rows"] if x["K"] == 2][0]
    assert k2["fallback_no_mitoses"] is False and k2["threshold"] == 0.3
    assert r["B1_per_K"]["1"]["n_fallback_no_mitoses"] == 1


def test_threshold_selection_maximises_f1_on_labelled_cases():
    gts = {"a": np.array([[0.0, 0.0], [100.0, 0.0]])}
    matched = {"a": B.E.match_image(np.array([[0.0, 0], [100.0, 0], [900.0, 0]]), np.array([0.9, 0.5, 0.7]), gts["a"], 25)}
    thr, fb, n = B.pick_threshold(["a"], matched, source_thr=0.99)
    assert (thr, fb, n) == (0.5, False, 2)


def test_test_cases_never_labelled():
    dets, val, gts = _data()
    sp = _split(); sp["draw_subsets"][0]["budgets"]["1"] = ["t1"]
    try:
        B.run_b0_b1(sp, dets, val, gts, radius=25)
    except AssertionError:
        return
    raise AssertionError("labelled test case was accepted")
