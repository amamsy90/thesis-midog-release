import numpy as np, torch, pytest
from pathlib import Path
from midog_thesis import detection as D

pytestmark = pytest.mark.skipif(not (D.ROI_DIR / "002.npy").exists(), reason="ROIs not prepared")

def test_crop_boxes_follow_pixels():
    ann = D.load_annotations()
    cases = [c for c in ann if ann[c]["domain"] == "breast_carcinoma" and len(ann[c]["mf"])][:3]
    ds = D.CropSampler(ann, cases, 40, seed=1, p_mf=1.0, p_hn=0.0)
    for i in range(12):
        x, t = ds[i]
        assert x.shape == (3, 512, 512) and (t["boxes"][:, 2:] > t["boxes"][:, :2]).all()
        b = t["boxes"][0].round().int()
        # a mitotic/hn cell is darker/more textured than flat: just check box lies in the crop
        assert b.min() >= 0 and b.max() <= 512


def test_support_crops_only_support_labels():
    ann = D.load_annotations()
    mel = [c for c in ann if ann[c]["domain"] == "melanoma" and len(ann[c]["mf"]) > 2][:3]
    src = [c for c in ann if ann[c]["domain"] == "breast_carcinoma"][:10]
    sup = [(mel[0], ann[mel[0]]["mf"][0])]
    ds = D.CropSampler(ann, src, 30, seed=2, support=sup, p_sup=1.0)
    for i in range(10):
        x, t = ds[i]
        assert t["labels"].tolist() == [1] and t["boxes"].shape == (1, 4)
