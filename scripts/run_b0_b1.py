"""B0 (source-only threshold) and B1 (threshold picked on K labelled target cases) on a case-level target split.

No training and no inference: re-scores the saved source-only (LODO) test detections, which cover every
case of the target domain with scores down to 0.05. CPU only.

Outputs (one folder per detector, seed and radius; existing folders with other settings are refused):
  outputs/b0_b1/<domain>/<detector>_r<radius>_seed<seed>/{run_manifest.json,b0_b1.json}
  docs/results/b0_b1/<domain>_<detector>.json and .md   (both radii, 30 px is the primary column)

--official-style adds an official-style column (evalutils matching at 7.5 um with 0.25 um/px = 30 px,
grid np.arange(0.5,1,0.01), keep score > thr). It needs evalutils, e.g. a separate venv such as ~/official_eval_venv (see docs/week9/official_eval/README.md).
It is written to docs/results/b0_b1/<domain>_<detector>_official_style.json.
"""
from __future__ import annotations

import argparse, json, pickle, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from midog_thesis import b0_b1 as B, det_eval as E, runs as R  # noqa: E402

DETECTORS = {
    "m0": {"dir": "outputs/m0/{domain}", "model": "model.pt",
           "desc": "M0 torchvision Faster R-CNN ResNet-50-FPN v2, LODO (trained on the other 6 domains), seed 0"},
    "retinanet": {"dir": "outputs/retinanet/{domain}/retinanet_seed0", "model": "model.pt",
                  "desc": "own torchvision RetinaNet ResNet-50-FPN v2, LODO, seed 0 (not the official MIDOG++ model)"},
}
RADII = (30.0, 25.0)


def load_gts(cases):
    from midog_thesis import detection as D
    ann = D.load_annotations()
    return {c: B.gt_centres(ann[c]["mf"]) for c in cases}


def fmt(m):
    return f"{m['mean']:.3f} ± {m['sd']:.3f}"


def markdown(domain, det, res):
    L = [f"# B0 / B1 threshold calibration, {domain}, {det}", "", "Status: verified.", "",
         DETECTORS[det]["desc"] + ".",
         f"Test set: {res['30']['test_cases']} cases, {res['30']['test_mitoses']} mitoses. Labelled cases come only from the 25-case pool.",
         "B1 threshold = F1-maximising score on the K labelled cases of each draw (keep score >= thr). "
         "Draws whose labelled cases have zero mitoses keep the source-validation threshold (fallback_no_mitoses).", ""]
    for r in ("30", "25"):
        x = res[r]; b0 = x["B0"]
        L += [f"## Radius {r} px" + (" (primary)" if r == "30" else ""), "",
              f"AP on the 30 test cases (threshold-independent, same for B0 and B1): {x['ap_test']:.3f}", "",
              "| Method | K | P | R | F1 | Threshold | Fallback draws |", "|---|---|---|---|---|---|---|",
              f"| B0 | 0 | {b0['precision']:.3f} | {b0['recall']:.3f} | {b0['f1']:.3f} | {b0['source_val_threshold']:.3f} | - |"]
        for k, s in x["B1_per_K"].items():
            L.append(f"| B1 | {k} | {fmt(s['precision'])} | {fmt(s['recall'])} | {fmt(s['f1'])} | {fmt(s['threshold'])} | {s['n_fallback_no_mitoses']}/{s['n_draws']} |")
        o = x["oracle_test_diagnostic"]
        L += ["", f"Diagnostic only, not a result: oracle threshold tuned on the test cases gives F1 {o['f1']:.3f} at {o['threshold']:.3f}.", "",
              "Per draw:", "", "| K | Draw | Labelled mitoses | Threshold | P | R | F1 | Fallback |", "|---|---|---|---|---|---|---|---|"]
        for row in sorted(x["B1_rows"], key=lambda t: (t["K"], t["draw"])):
            L.append(f"| {row['K']} | {row['draw']} | {row['labelled_mitoses']} | {row['threshold']:.3f} | {row['precision']:.3f} | "
                     f"{row['recall']:.3f} | {row['f1']:.3f} | {'yes' if row['fallback_no_mitoses'] else 'no'} |")
        L.append("")
    L.append("Mean ± sd are over the 5 draws (sd with ddof=1).")
    return "\n".join(L) + "\n"


def official_style(split, dets, val, gts):
    """Official-style B0/B1: evalutils matching, grid thresholds, keep score > thr. 0.25 um/px (30 px)."""
    from evalutils.scorers import score_detection
    mm, rad_mm, eps, grid = 0.25e-3, 7.5e-3, 1e-6, np.arange(0.5, 1, 0.01)
    cache = {}

    def counts(c, d, thr):
        key = (c, round(float(thr), 6))
        if key not in cache:
            xy, sc = np.asarray(d[c][0]).reshape(-1, 2), np.asarray(d[c][1])
            keep = sc > thr
            r = score_detection(ground_truth=[[x * mm, y * mm, 0] for x, y in gts[c]],
                                predictions=[[x * mm, y * mm, 0] for x, y in xy[keep]], radius=rad_mm)._asdict()
            cache[key] = (r["true_positives"], r["false_positives"], r["false_negatives"])
        return cache[key]

    def total(cases, d, thr):
        tp = fp = fn = 0
        for c in cases:
            a, b, e = counts(c, d, thr); tp += a; fp += b; fn += e
        return dict(tp=tp, fp=fp, fn=fn, precision=tp / (tp + fp + eps), recall=tp / (tp + fn + eps),
                    f1=(2 * tp + eps) / (2 * tp + fp + fn + eps))

    def grid_thr(cases, d):
        f = {float(t): total(cases, d, t)["f1"] for t in grid}
        return max(f, key=f.get)

    test = split["test"]
    src = grid_thr(list(val), val)
    b0 = total(test, dets, src); b0["threshold"] = src
    rows = []
    for dr in split["draw_subsets"]:
        for k in split["ks"]:
            lab = dr["budgets"][str(k)]
            n = sum(len(gts[c]) for c in lab)
            thr, fb = (src, True) if n == 0 else (grid_thr(lab, dets), False)
            m = total(test, dets, thr)
            rows.append({"draw": dr["draw"], "K": k, "labelled_mitoses": n, "threshold": thr, "fallback_no_mitoses": fb,
                         **{x: m[x] for x in ("precision", "recall", "f1", "tp", "fp", "fn")}})
    return {"setting": "0.25 um/px, radius 7.5 um = 30 px, grid 0.50..0.99, keep score > thr, evalutils score_detection",
            "B0": b0, "B1_per_K": {str(k): B.summarise([r for r in rows if r["K"] == k]) for k in split["ks"]}, "B1_rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="neuroendocrine_tumor")
    ap.add_argument("--detector", choices=sorted(DETECTORS), default="m0")
    ap.add_argument("--split", default=None)
    ap.add_argument("--official-style", action="store_true")
    a = ap.parse_args()
    split_path = Path(a.split or ROOT / f"data/splits/target_{a.domain.split('_')[0]}_case_split.json")
    split = json.loads(split_path.read_text())
    assert split["target_domain"] == a.domain and split.get("min_mitoses_first", 0) == 0
    det_dir = ROOT / DETECTORS[a.detector]["dir"].format(domain=a.domain)
    dets = pickle.load(open(det_dir / "test_dets.pkl", "rb")); val = pickle.load(open(det_dir / "val_dets.pkl", "rb"))
    target = list(split["test"]) + list(split["pool"])
    missing = [c for c in target if c not in dets]
    assert not missing, f"no saved detections for {missing}"
    assert not set(val) & set(target), "source-validation cases overlap the target domain"
    gts = load_gts(list(val) + target)
    assert sum(len(gts[c]) for c in split["test"]) == split["totals"]["test_mitoses"]
    assert sum(len(gts[c]) for c in split["pool"]) == split["totals"]["pool_mitoses"]
    out_doc = ROOT / "docs/results/b0_b1"; out_doc.mkdir(parents=True, exist_ok=True)

    if a.official_style:
        res = official_style(split, dets, val, gts)
        p = out_doc / f"{a.domain}_{a.detector}_official_style.json"
        p.write_text(json.dumps(res, indent=1) + "\n"); print("saved", p)
        b0 = res["B0"]; print(f"official-style B0 F1 {b0['f1']:.3f} thr {b0['threshold']:.2f}")
        for k, s in res["B1_per_K"].items():
            print(f"official-style B1 K={k} F1 {fmt(s['f1'])} thr {fmt(s['threshold'])} fallback {s['n_fallback_no_mitoses']}")
        return

    commit = R.git_commit(ROOT)
    res = {}
    for radius in RADII:
        settings = {"experiment": "b0_b1", "domain": a.domain, "detector": a.detector, "seed": 0, "radius_px": radius,
                    "split_sha256": R.file_sha256(split_path), "test_dets_sha256": R.file_sha256(det_dir / "test_dets.pkl"),
                    "val_dets_sha256": R.file_sha256(det_dir / "val_dets.pkl"), "threshold_rule": "best_f1_threshold, keep >=",
                    "fallback": "source-validation threshold when labelled cases have 0 mitoses"}
        run_dir = R.run_directory(ROOT / "outputs", "b0_b1", a.domain, f"{a.detector}_r{int(radius)}", 0)
        manifest = {"fingerprint": R.fingerprint(settings), "settings": settings, "git_commit": commit,
                    "split_file": R.portable_path(split_path, ROOT),
                    "model_path": R.portable_path(det_dir / DETECTORS[a.detector]["model"], ROOT),
                    "detections": R.portable_path(det_dir / "test_dets.pkl", ROOT),
                    "detector": DETECTORS[a.detector]["desc"], "inference_rerun": False}
        R.prepare_run(run_dir, manifest)
        r = B.run_b0_b1(split, dets, val, gts, radius)
        (run_dir / "b0_b1.json").write_text(json.dumps(r, indent=1) + "\n")
        res[str(int(radius))] = r
        print(f"r={radius:.0f} B0 P {r['B0']['precision']:.3f} R {r['B0']['recall']:.3f} F1 {r['B0']['f1']:.3f} thr {r['B0']['source_val_threshold']:.3f} AP {r['ap_test']:.3f}")
        for k, s in r["B1_per_K"].items():
            print(f"   B1 K={k:>2} F1 {fmt(s['f1'])} P {fmt(s['precision'])} R {fmt(s['recall'])} thr {fmt(s['threshold'])} fallback {s['n_fallback_no_mitoses']}")
        print(f"   oracle (diagnostic) F1 {r['oracle_test_diagnostic']['f1']:.3f}")
    meta = {"domain": a.domain, "detector": DETECTORS[a.detector]["desc"], "git_commit": commit,
            "split_file": R.portable_path(split_path, ROOT), "split_sha256": R.file_sha256(split_path),
            "primary_radius_px": 30.0, "inference_rerun": False}
    (out_doc / f"{a.domain}_{a.detector}.json").write_text(json.dumps({"meta": meta, "by_radius": res}, indent=1) + "\n")
    (out_doc / f"{a.domain}_{a.detector}.md").write_text(markdown(a.domain, a.detector, res))
    print("saved", out_doc / f"{a.domain}_{a.detector}.json")


if __name__ == "__main__":
    main()
