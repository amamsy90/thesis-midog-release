"""Step 2 shared label sets: manifests, leak guards, control labels and M training examples (CPU, no data needed)."""
import json

import numpy as np
import pytest

from midog_thesis import step2_labels as L


def _ann():
    b = lambda x, y: [x - 25, y - 25, x + 25, y + 25]
    return {"p1": {"domain": "t", "width": 600, "height": 600, "mf": np.array([b(100, 100), b(300, 300)], np.float32), "hn": np.array([b(500, 500)], np.float32)},
            "p2": {"domain": "t", "width": 600, "height": 600, "mf": np.zeros((0, 4), np.float32), "hn": np.array([b(50, 400)], np.float32)},
            "t1": {"domain": "t", "width": 600, "height": 600, "mf": np.array([b(10, 10)], np.float32), "hn": np.zeros((0, 4), np.float32)}}


def _split():
    return {"seed": 42, "test": ["t1"], "pool": ["p1", "p2"], "ks": [1, 2], "totals": {}, "min_mitoses_first": 0,
            "draw_subsets": [{"draw": 0, "budgets": {"1": ["p1"], "2": ["p1", "p2"]}}]}


def test_fair_labels_are_the_human_boxes():
    fl = L.fair_labels(_ann(), ["p1", "p2"])
    assert len(fl["p1"]["mitosis"]) == 2 and len(fl["p1"]["imposter"]) == 1 and len(fl["p2"]["mitosis"]) == 0
    v = L.ann_view(L.make_manifest("fair", 2, 0, ["p1", "p2"], fl, None, {}), _ann())
    assert set(v) == {"p1", "p2"} and np.array_equal(v["p1"]["mf"], _ann()["p1"]["mf"]) and np.array_equal(v["p1"]["hn"], _ann()["p1"]["hn"])


def test_control_labels_use_no_human_label():
    dets = {"p1": (np.array([[100.0, 100], [200, 200]]), np.array([0.9, 0.5])), "p2": (np.zeros((0, 2)), np.zeros(0))}
    cl = L.control_labels(dets, ["p1", "p2"], 0.735)
    assert cl["p1"]["mitosis"] == [[75.0, 75.0, 125.0, 125.0]] and cl["p1"]["imposter"] == [] and cl["p2"]["mitosis"] == []


def test_manifest_guard_blocks_test_cases(tmp_path):
    fl = L.fair_labels(_ann(), ["p1", "t1"])
    m = L.make_manifest("fair", 2, 0, ["p1", "t1"], fl, None, {})
    with pytest.raises(L.LeakError):
        L.write_manifest(tmp_path, m, ["t1"])
    assert not list(tmp_path.rglob("*.json"))


def test_split_check_blocks_test_case_in_budget():
    s = _split(); s["draw_subsets"][0]["budgets"]["2"] = ["p1", "t1"]
    with pytest.raises(L.LeakError):
        L.check_split(s, "x", strict=False)
    L.check_split(_split(), "x", strict=False)
    with pytest.raises(AssertionError):
        L.check_split(_split(), "not-the-pilot-sha", strict=True)


def test_write_load_roundtrip_and_tamper(tmp_path):
    m = L.make_manifest("fair", 2, 0, ["p1", "p2"], L.fair_labels(_ann(), ["p1", "p2"]), None, {"x": 1})
    L.write_manifest(tmp_path, m, ["t1"])
    assert L.load_manifest(tmp_path, "fair", 2, 0, ["t1"])["content_sha256"] == m["content_sha256"]
    assert (tmp_path / "manifests/fair/K2_d0.csv").read_text().count("\n") == 1 + 2 + 1 + 1
    p = L.manifest_path(tmp_path, "fair", 2, 0); j = json.loads(p.read_text()); j["labels"]["p2"]["imposter"] = []
    p.write_text(json.dumps(j))
    with pytest.raises(AssertionError):
        L.load_manifest(tmp_path, "fair", 2, 0, ["t1"])
    m2 = L.make_manifest("fair", 2, 0, ["p1", "p2"], L.fair_labels({**_ann(), "p2": {**_ann()["p2"], "hn": np.zeros((0, 4))}}, ["p1", "p2"]), None, {})
    with pytest.raises(FileExistsError):
        L.write_manifest(tmp_path, m2, ["t1"])


def test_threshold_is_fixed():
    L.check_threshold(0.7352259755134583)
    with pytest.raises(AssertionError):
        L.check_threshold(0.70)


def _match(xy, s, gt, r):   # simple stand-in for correction.candidate_labels (nearest within r, one-to-one, score order)
    xy = np.asarray(xy, float).reshape(-1, 2); y = np.zeros(len(xy), np.float32); taken = set()
    for i in np.argsort(-np.asarray(s), kind="stable"):
        d = np.linalg.norm(np.asarray(gt, float).reshape(-1, 2) - xy[i], axis=1) if len(gt) else np.zeros(0)
        for g in np.argsort(d):
            if d[g] <= r and g not in taken:
                taken.add(g); y[i] = 1; break
    return y


def test_m_training_set_shared_vs_legacy():
    ann = _ann(); m = L.make_manifest("fair", 2, 0, ["p1", "p2"], L.fair_labels(ann, ["p1", "p2"]), None, {})
    rng = np.random.default_rng(0)
    cands = {"p1": {"xy": np.array([[101.0, 99], [500, 502], [250, 40]]), "score": np.array([0.8, 0.6, 0.1]), "det": rng.normal(size=(3, 1024))},
             "p2": {"xy": np.array([[51.0, 400]]), "score": np.array([0.7]), "det": rng.normal(size=(1, 1024))}}
    logit = lambda s: np.log(np.clip(s, 1e-6, 1 - 1e-6)) - np.log1p(-np.clip(s, 1e-6, 1 - 1e-6))
    f, z, y, info = L.m_training_set(m, cands, None, 30.0, logit, _match)
    assert f.shape == (4, 1024) and y.tolist() == [1, 0, 0, 0] and info["n_candidates_on_imposter"] == 2 and info["n_box_imposter"] == 0
    bf = {"p1": {"mitosis": (rng.normal(size=(2, 1024)), np.array([0.9, 0.2])), "imposter": (rng.normal(size=(1, 1024)), np.array([0.6]))},
          "p2": {"mitosis": (np.zeros((0, 1024)), np.zeros(0)), "imposter": (rng.normal(size=(1, 1024)), np.array([0.4]))}}
    f, z, y, info = L.m_training_set(m, cands, bf, 30.0, logit, _match)
    assert f.shape == (8, 1024) and y.sum() == 3 and info["n_box_mitosis"] == 2 and info["n_box_imposter"] == 2


def test_control_manifest_has_same_rows_as_fair():
    fl = L.fair_labels(_ann(), ["p1", "p2"]); skip = L.skip_reason(2, sum(len(fl[c]["mitosis"]) for c in fl))
    dets = {"p1": (np.zeros((0, 2)), np.zeros(0)), "p2": (np.zeros((0, 2)), np.zeros(0))}
    c = L.make_manifest("control", 2, 0, ["p1", "p2"], L.control_labels(dets, ["p1", "p2"], 0.735), skip, {})
    assert c["skip_reason"] is None and c["n_mitosis"] == 0 and c["n_imposter"] == 0
