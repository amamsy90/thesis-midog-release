"""Convert saved M0 detections to the MIDOG 2025 Track 1 evaluation-container layout (grand-challenge).

Usage (from the repo root, official_eval_venv or .venv python):
  python docs/week9/official_eval/to_grand_challenge.py --domain neuroendocrine_tumor [--um-per-px 0.25] [--threshold 0.73]

Writes docs/week9/official_eval/gc_<domain>/ with the layout the container expects:
  input/predictions.json                         one job per image (pk, inputs image name, outputs interface)
  input/<pk>/output/mitotic-figures.json         {"name","type":"Multiple points","points":[{"name","point":[x_mm,y_mm,0],"probability"}],"version"}
  ground_truth/ground_truth.json                 {image: {"annotations": [[x_mm,y_mm,0],...], "tumor domain": int, "roi type": str}}
Rules (from MIDOG25_T1_evaluation_docker README and evaluate.py):
  * points are in millimetres: mm = px * um_per_px / 1000, z = 0
  * name is "mitotic figure" when score > threshold (default: official-style validation threshold from official_style_results.json),
    else "non-mitotic figure"; "probability" is the detector score. All detections are written, because evaluate.py uses all of them for AP.
  * 'roi type' must be hotspot / challenging / random; MIDOG++ ROIs are hotspot ROIs, so 'hotspot' is written (only affects the per-ROI-type rows).
The threshold rule matches the grid search in official_style_eval.py (score > thr).
"""
import argparse, hashlib, json, pickle, sys, os
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from midog_thesis import detection as D

DOMAINS = ["breast_carcinoma", "cutaneous_mast_cell_tumor", "lung_carcinoma", "lymphosarcoma", "melanoma",
           "neuroendocrine_tumor", "soft_tissue_sarcoma"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True, choices=DOMAINS)
    ap.add_argument("--um-per-px", type=float, default=0.25)
    ap.add_argument("--threshold", type=float, default=None, help="default: official-style val threshold from official_style_results.json")
    ap.add_argument("--dets", default=None, help="pickle of case -> (xy, scores, _); default outputs/m0/<domain>/test_dets.pkl")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    mm = a.um_per_px / 1000.0
    thr = a.threshold
    if thr is None:
        res = json.load(open(HERE / "official_style_results.json"))
        key = "R30_0.25um" if abs(a.um_per_px - 0.25) < 1e-9 else "R32.61_0.23um"
        thr = res["domains"][a.domain][key]["official"]["threshold"]
    dets = pickle.load(open(a.dets or ROOT / f"outputs/m0/{a.domain}/test_dets.pkl", "rb"))
    ann = D.load_annotations()
    out = Path(a.out) if a.out else HERE / f"gc_{a.domain}"
    (out / "input").mkdir(parents=True, exist_ok=True); (out / "ground_truth").mkdir(parents=True, exist_ok=True)
    dom_idx = DOMAINS.index(a.domain)
    jobs, gt = [], {}
    for i, (case, (xy, sc, _)) in enumerate(sorted(dets.items())):
        pk = f"{i:08d}-0000-4000-8000-{int(hashlib.md5(case.encode()).hexdigest(), 16) % 10**12:012d}"
        xy = np.asarray(xy, float).reshape(-1, 2)
        pts = [{"name": "mitotic figure" if s > thr else "non-mitotic figure",
                "point": [float(x * mm), float(y * mm), 0], "probability": float(s)} for (x, y), s in zip(xy, sc)]
        (out / "input" / pk / "output").mkdir(parents=True, exist_ok=True)
        json.dump({"name": "Points of interest", "type": "Multiple points", "points": pts, "version": {"major": 1, "minor": 0}},
                  open(out / "input" / pk / "output" / "mitotic-figures.json", "w"))
        jobs.append({"pk": pk,
                     "inputs": [{"file": None, "image": {"name": case}, "value": None,
                                 "interface": {"slug": "histopathology-region-of-interest-cropout", "kind": "Image", "super_kind": "Image",
                                               "relative_path": "images/histopathology-roi-cropout", "example_value": None}}],
                     "outputs": [{"file": None, "image": None, "value": None,
                                  "interface": {"slug": "mitotic-figures", "kind": "Multiple points", "super_kind": "File",
                                                "relative_path": "mitotic-figures.json", "example_value": None}}]})
        g = ann[case]["mf"]
        c = np.stack([(g[:, 0] + g[:, 2]) / 2, (g[:, 1] + g[:, 3]) / 2], 1) if len(g) else np.zeros((0, 2))
        gt[case] = {"annotations": [[float(x * mm), float(y * mm), 0] for x, y in c], "tumor domain": dom_idx, "roi type": "hotspot"}
    json.dump(jobs, open(out / "input" / "predictions.json", "w"), indent=1)
    json.dump(gt, open(out / "ground_truth" / "ground_truth.json", "w"))
    print(f"wrote {len(jobs)} images, {sum(len(v['annotations']) for v in gt.values())} GT points to {out}; threshold {thr}, {a.um_per_px} um/px")


if __name__ == "__main__":
    main()
