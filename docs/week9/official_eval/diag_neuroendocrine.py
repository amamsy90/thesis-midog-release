"""Diagnostic: why neuroendocrine F1 differs at 32.61 px (threshold choice). Also TP count differences, matching only."""
import sys, json, pickle
sys.path.insert(0, "docs/week9/official_eval")
import numpy as np
import official_style_eval as O
R = json.load(open("docs/week9/official_eval/official_style_results.json"))
dom = "neuroendocrine_tumor"
val = pickle.load(open(f"outputs/m0/{dom}/val_dets.pkl", "rb"))
mm = 0.23 / 1000; Rpx = 7.5e-3 / mm
print("val cases", len(val))
for t in (0.60, 0.658, 0.70, 0.73, 0.735, 0.76, 0.80):
    tp = fp = fn = 0
    for c, (xy, sc, _) in val.items():
        a, b, d = O.off_counts(xy, sc, O.gt_centres(c), t, mm); tp += a; fp += b; fn += d
    s, tpf, n = O.E.pool(O.hers_per_image(val, Rpx))
    h = O.E.prf_at(s, tpf, n, t)
    print(f"thr {t:.3f} val F1 official-count {O.f1_of(tp,fp,fn):.4f} (tp {tp} fp {fp} fn {fn}) | her-count {h['f1']:.4f} (tp {h['tp']} fp {h['fp']} fn {h['fn']})")
# matching-only: TP count differences at identical (>=, strict) thresholds
print("TP count, same threshold 0.5 strict '>' vs hers: per domain at R30")
import glob
for f in sorted(glob.glob("outputs/m0/*/test_dets.pkl")):
    d = f.split("/")[2]; test = pickle.load(open(f, "rb"))
    otp = hn = 0
    for c, (xy, sc, _) in test.items():
        o = O.off_counts(xy, sc, O.gt_centres(c), 0.5, 0.25e-3)[0]
        xs, tpm, n = O.E.match_image(xy[sc > 0.5], sc[sc > 0.5], O.gt_centres(c), 30.0)
        otp += o; hn += int(tpm.sum())
    print(f"{d:28s} official TP {otp} hers TP {hn} diff {hn-otp}")
