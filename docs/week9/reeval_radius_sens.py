"""Re-evaluate saved Week 3 M0 detections at several matching radii. No training, CPU only.
The operating threshold is re-chosen on source validation cases at each radius (same rule as run_m0_fold.py)."""
import sys, json, pickle, glob
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from midog_thesis import det_eval as E, detection as D
ann = D.load_annotations()
def per_image(cases, dets, radius):
    out = []
    for c in cases:
        xy, s, _ = dets[c]; g = ann[c]["mf"]
        gt = np.stack([(g[:, 0] + g[:, 2]) / 2, (g[:, 1] + g[:, 3]) / 2], 1) if len(g) else np.zeros((0, 2))
        out.append(E.match_image(xy, s, gt, radius))
    return out
res = {}
for f in sorted(ROOT.glob("outputs/m0/*/test_dets.pkl")):
    dom = f.parent.name
    test = pickle.load(open(f, "rb")); val = pickle.load(open(f.parent / "val_dets.pkl", "rb"))
    old = json.load(open(ROOT / f"docs/results/m0_{dom}.json"))
    res[dom] = {}
    for r in (25.0, 30.0, 32.61):
        vs, vtp, vn = E.pool(per_image(list(val), val, r)); thr = E.best_f1_threshold(vs, vtp, vn)
        m = E.evaluate(per_image(list(test), test, r), thr)
        ts, ttp, tn = E.pool(per_image(list(test), test, r))
        m["oracle_f1_diag"] = E.prf_at(ts, ttp, tn, E.best_f1_threshold(ts, ttp, tn))["f1"]
        m["n_cases"] = len(test); m["val_threshold"] = thr
        res[dom][("%g" % r)] = m
    res[dom]["saved_25px_f1"] = old["test"]["f1"]; res[dom]["saved_25px_ap"] = old["test"]["ap"]
json.dump(res, open(ROOT / "docs/week9/reeval_radius_sens.json", "w"), indent=1)
for d, v in res.items():
    a, b = v["30"], v["32.61"]
    print(f"{d:28s} 30px F1 {a['f1']:.3f} AP {a['ap']:.3f} (saved {v['saved_25px_f1']:.3f}/{v['saved_25px_ap']:.3f}) | 32.61px P {b['precision']:.3f} R {b['recall']:.3f} F1 {b['f1']:.3f} AP {b['ap']:.3f} thr {b['val_threshold']:.3f} cases {b['n_cases']}")
for r in ("25", "30", "32.61"):
    print(r, "macro F1 %.3f AP %.3f" % (np.mean([v[r]["f1"] for v in res.values()]), np.mean([v[r]["ap"] for v in res.values()])))
