"""Step 2, part 1: build the shared label manifests (fair and control) for every K and draw. CPU only.

  .venv/bin/python scripts/step2/build_label_manifests.py

Writes results_step2/manifests/{fair,control}/K<K>_d<draw>.{json,csv} and results_step2/manifests/summary.csv.
Fair: the human mitosis and imposter boxes of the K pool cases. Control: M0 detections >= 0.735 as mitosis boxes,
no imposters (see midog_thesis.step2_labels). Stops if any test case would enter a manifest, if the split is not the
seed-42 pilot split, if the source threshold is not 0.735, or if the fair counts differ from the split file.
"""
from __future__ import annotations

import csv, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as CM  # noqa: E402
from common import BB, L  # noqa: E402


def main():
    a = CM.base_args(__doc__, modes=False).parse_args()
    ctx = CM.setup(a)
    from midog_thesis import detection as D
    ann = D.load_annotations()
    gts = {c: BB.gt_centres(ann[c]["mf"]) for c in ctx["val"] + ctx["test"] + ctx["pool"]}
    thr = CM.source_threshold(ctx["saved_val"], gts, strict=not a.smoke)
    meta = {"domain": a.domain, "split_file": "data/splits/" + ctx["split_path"].name, "split_sha256": ctx["split_sha"],
            "source_threshold": thr, "radius_px": CM.RADIUS, "git_commit": ctx["commit"]}
    rows = []
    for d in ctx["split"]["draw_subsets"]:
        for k in ctx["split"]["ks"]:
            cases = list(d["budgets"][str(k)]); CM.assert_no_test(cases, ctx, f"draw {d['draw']} K={k}")
            fl = L.fair_labels(ann, cases)
            n_mit = sum(len(fl[c]["mitosis"]) for c in cases); n_imp = sum(len(fl[c]["imposter"]) for c in cases)
            # the fair label counts must equal what the split file recorded when the draws were made
            if "mitoses" in d:
                assert n_mit == d["mitoses"][str(k)] and n_imp == d["imposters"][str(k)], f"counts differ from split, draw {d['draw']} K={k}"
            skip = L.skip_reason(k, n_mit)
            fair = L.make_manifest("fair", k, d["draw"], cases, fl, skip,
                                   {**meta, "label_source": "MIDOG++ COCO category 1 (mitosis) and 2 (imposter / hard negative)"})
            ctl = L.make_manifest("control", k, d["draw"], cases, L.control_labels(ctx["saved_test"], cases, thr), skip,
                                  {**meta, "label_source": L.CONTROL_RULE})
            for m in (fair, ctl):
                p = L.write_manifest(ctx["out_root"], m, ctx["test"])
                rows.append([m["mode"], k, d["draw"], len(cases), m["n_mitosis"], m["n_imposter"], m["skip_reason"] or "",
                             m["content_sha256"][:12], str(p.relative_to(ctx["out_root"]))])
    out = ctx["out_root"] / "manifests" / "summary.csv"
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["mode", "K", "draw", "n_cases", "n_mitosis", "n_imposter", "skip_reason", "sha12", "file"]); w.writerows(rows)
    print(f"source threshold {thr:.6f}; {len(rows)} manifests; summary {out}")
    for r in rows:
        print(*r)


if __name__ == "__main__":
    main()
