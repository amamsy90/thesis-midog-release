"""Official-style re-scoring of the saved Week 3 M0 (Faster R-CNN) detections. CPU only.

Official-style means (sources: MIDOG25_T1_evaluation_docker evaluate.py, MIDOGpp evaluation.py, evalutils 0.5.0):
  matching : evalutils.scorers.score_detection (ground-truth driven, nearest unused prediction, one-to-one),
             points in mm, radius 7.5e-3 mm.
  F1       : TP/FP/FN pooled over all test images; eps 1e-6.
             threshold chosen on the source-validation detections, grid np.arange(0.5, 1, 0.01), keep score > thr,
             max() over the grid so the lowest threshold wins ties (MIDOGpp evaluation.py).
  AP       : torchmetrics MeanAveragePrecision(box_format='xyxy', iou_type='bbox', max_detection_thresholds=[1,10,1e6],
             rec_thresholds=0..1 step .01), reported 'map_50'. Each point is a box of +/-0.01125 mm. All saved detections
             are used (no score threshold), as in evaluate.py.
Pixel size is a parameter (um/px). 0.25 -> R = 30 px, box half side 45 px; 0.23 -> R = 32.61 px, box half side 48.91 px.
The same um/px is used for every domain in a run (per-case spacing is not available on this laptop).
Her evaluator (src/midog_thesis/det_eval.py) is only imported, at the same radius in px, threshold re-chosen on validation.
"""
import os, sys, json, pickle, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
from pathlib import Path
import numpy as np
import torch
torch.set_num_threads(2)
import torchmetrics
from torch import Tensor, IntTensor
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from evalutils.scorers import score_detection

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from midog_thesis import det_eval as E, detection as D

RADIUS_MM = 7.5e-3
BBOX_MM = 0.01125
EPS = 1e-6
GRID = np.arange(0.5, 1, 0.01)
SETTINGS = {"R30_0.25um": 0.25, "R32.61_0.23um": 0.23}
ann = D.load_annotations()


def gt_centres(case):
    g = ann[case]["mf"]
    return np.stack([(g[:, 0] + g[:, 2]) / 2, (g[:, 1] + g[:, 3]) / 2], 1) if len(g) else np.zeros((0, 2))


def off_counts(xy, sc, gt, thr, mm_per_px):
    """evalutils counts for one image, keep score > thr (strict, as MIDOGpp)."""
    keep = sc > thr
    p = [[x * mm_per_px, y * mm_per_px, 0] for x, y in np.asarray(xy)[keep]]
    g = [[x * mm_per_px, y * mm_per_px, 0] for x, y in gt]
    r = score_detection(ground_truth=g, predictions=p, radius=RADIUS_MM)._asdict()
    return r["true_positives"], r["false_positives"], r["false_negatives"]


def f1_of(tp, fp, fn):
    return (2 * tp + EPS) / (2 * tp + fp + fn + EPS)


def official_threshold(val, mm_per_px):
    best = {}
    for t in GRID:
        tp = fp = fn = 0
        for c, (xy, sc, _) in val.items():
            a, b, d = off_counts(xy, sc, gt_centres(c), t, mm_per_px); tp += a; fp += b; fn += d
        best[t] = f1_of(tp, fp, fn)
    t = max(best, key=best.get)
    return float(t), float(best[t])


def official_test(test, thr, mm_per_px):
    tp = fp = fn = 0
    for c, (xy, sc, _) in test.items():
        a, b, d = off_counts(xy, sc, gt_centres(c), thr, mm_per_px); tp += a; fp += b; fn += d
    return dict(tp=tp, fp=fp, fn=fn, precision=tp / (tp + fp + EPS), recall=tp / (tp + fn + EPS), f1=f1_of(tp, fp, fn))


def official_ap(test, mm_per_px):
    m = MeanAveragePrecision(box_format='xyxy', iou_type='bbox', max_detection_thresholds=[1, 10, 1e6],
                             rec_thresholds=np.arange(0, 1.01, 0.01).tolist())
    for c, (xy, sc, _) in test.items():
        gt = gt_centres(c) * mm_per_px; p = np.asarray(xy, float).reshape(-1, 2) * mm_per_px
        pd_ = [{'boxes': Tensor([[x - BBOX_MM, y - BBOX_MM, x + BBOX_MM, y + BBOX_MM] for x, y in p]).reshape(-1, 4),
                'labels': IntTensor([1] * len(p)), 'scores': Tensor(np.asarray(sc, float))}]
        td = [{'boxes': Tensor([[x - BBOX_MM, y - BBOX_MM, x + BBOX_MM, y + BBOX_MM] for x, y in gt]).reshape(-1, 4),
               'labels': IntTensor([1] * len(gt))}]
        m.update(pd_, td)
    return float(m.compute()['map_50'])


def hers_per_image(dets, radius):
    return [E.match_image(xy, s, gt_centres(c), radius) for c, (xy, s, _) in dets.items()]


def hers(val, test, radius):
    vs, vtp, vn = E.pool(hers_per_image(val, radius)); thr = E.best_f1_threshold(vs, vtp, vn)
    m = E.evaluate(hers_per_image(test, radius), thr)
    m["threshold"] = float(thr); return m


def hers_counts_at(test, radius, thr):
    ts, ttp, tn = E.pool(hers_per_image(test, radius)); return E.prf_at(ts, ttp, tn, thr)


if __name__ == "__main__":
    versions = dict(torch=torch.__version__, torchmetrics=torchmetrics.__version__, numpy=np.__version__,
                    cuda_available=bool(torch.cuda.is_available()))
    print(versions)
    res = {"versions": versions, "settings": {}, "domains": {}}
    for sname, um in SETTINGS.items():
        mm = um / 1000.0; R = RADIUS_MM / mm
        res["settings"][sname] = dict(um_per_px=um, radius_px=R, box_half_px=BBOX_MM / mm)
    for f in sorted(ROOT.glob("outputs/m0/*/test_dets.pkl")):
        dom = f.parent.name
        test = pickle.load(open(f, "rb")); val = pickle.load(open(f.parent / "val_dets.pkl", "rb"))
        res["domains"][dom] = {"n_test_cases": len(test), "n_val_cases": len(val)}
        for sname, um in SETTINGS.items():
            t0 = time.time(); mm = um / 1000.0; R = RADIUS_MM / mm
            thr, vf1 = official_threshold(val, mm)
            o = official_test(test, thr, mm); o.update(ap=official_ap(test, mm), threshold=thr, val_f1=vf1)
            h = hers(val, test, R)
            # decomposition: same threshold, other matching
            o_at_hers = official_test(test, h["threshold"], mm)          # official matching, her threshold (strict >)
            h_at_off = hers_counts_at(test, R, thr)                     # her matching, official threshold (>=)
            res["domains"][dom][sname] = dict(
                official=o, hers={k: h[k] for k in ("precision", "recall", "f1", "ap", "threshold", "tp", "fp", "fn", "n_gt")},
                official_matching_at_her_threshold={k: o_at_hers[k] for k in ("precision", "recall", "f1", "tp", "fp", "fn")},
                her_matching_at_official_threshold={k: h_at_off[k] for k in ("precision", "recall", "f1", "tp", "fp", "fn")})
            print(f"{dom:28s} {sname:14s} off P {o['precision']:.3f} R {o['recall']:.3f} F1 {o['f1']:.3f} AP {o['ap']:.3f} thr {thr:.2f} | "
                  f"hers P {h['precision']:.3f} R {h['recall']:.3f} F1 {h['f1']:.3f} AP {h['ap']:.3f} thr {h['threshold']:.3f}  ({time.time()-t0:.0f}s)", flush=True)
    for sname in SETTINGS:
        ds = res["domains"].values()
        res["settings"][sname]["macro"] = {
            who: {k: float(np.mean([d[sname][who][k] for d in ds])) for k in ("precision", "recall", "f1", "ap")} for who in ("official", "hers")}
    json.dump(res, open(OUT / "official_style_results.json", "w"), indent=1)
    print("saved", OUT / "official_style_results.json")
