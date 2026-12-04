import numpy as np
import torch
from midog_thesis import b2 as B2, det_eval as E


def test_skip_rules():
    assert B2.skip_reason(1, 5) == "k1_threshold_only"
    assert B2.skip_reason(2, 0) == "no_mitoses"
    assert B2.skip_reason(5, 3) is None


def test_freeze_keeps_only_cls_score_trainable():
    m = torch.nn.Module(); m.backbone = torch.nn.Linear(4, 4)
    m.roi_heads = torch.nn.Module(); m.roi_heads.box_predictor = torch.nn.Module()
    m.roi_heads.box_predictor.cls_score = torch.nn.Linear(4, 3); m.roi_heads.box_predictor.bbox_pred = torch.nn.Linear(4, 12)
    params = B2.freeze_all_but_cls(m)
    names = [n for n, p in m.named_parameters() if p.requires_grad]
    assert names == ["roi_heads.box_predictor.cls_score.weight", "roi_heads.box_predictor.cls_score.bias"] and len(params) == 2


def test_skipped_row_equals_b1_and_b0():
    gt = {"t": np.array([[0.0, 0.0], [100.0, 0.0]]), "p": np.zeros((0, 2)), "v": np.array([[0.0, 0.0]])}
    det = {"t": (np.array([[1.0, 0], [101.0, 0], [900.0, 0]]), np.array([0.9, 0.4, 0.95])),
           "p": (np.array([[500.0, 0]]), np.array([0.99])), "v": (np.array([[1.0, 0]]), np.array([0.8]))}
    m = {c: E.match_image(det[c][0], det[c][1], gt[c], 25) for c in det}
    r = B2.evaluate_row(2, 3, ["p"], "no_mitoses", m, m, ["t"], ["v"], m, 0.8, 25)
    assert r["fallback_no_mitoses"] and not r["updated"]
    assert r["a_threshold"] == 0.8 and r["a_f1"] == r["b_f1"]
    assert r["src_val_f1"] == 1.0
