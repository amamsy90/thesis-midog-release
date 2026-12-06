"""Smoke test of the whole step 2 pipeline on tiny synthetic data, in a throw-away copy of the repository.

  .venv/bin/python scripts/step2/smoke_step2.py            # uses CUDA when available, else CPU (a few minutes)

It copies src/ and scripts/ into a temporary folder, makes 10 fake 640 x 640 cases (6 target: 3 test + 3 pool,
2 source-train, 2 source-val) with 50 px mitosis and imposter boxes, a randomly initialised detector as "M0", and
its own detections as the "saved M0 detections". Then it runs every step with --smoke (tiny schedules) and checks:
manifests exist for fair and control, no test case in any manifest, control manifests hold no imposters,
fair and control train the same rows, every run folder and the evaluation files are written, and a manifest
edited to include a test case is refused. Nothing in the real repository is read or written except src/ and
scripts/ (copied). The numbers it prints are meaningless (random weights, fake images).
"""
from __future__ import annotations

import json, os, pickle, shutil, subprocess, sys, tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
# The annotation file name comes from the project helper. paths.py is loaded by file location so that the real
# midog_thesis package is not imported here (the smoke run imports the copy in its temporary repository).
import importlib.util as _ilu  # noqa: E402
_spec = _ilu.spec_from_file_location("_thesis_paths", REPO / "src" / "midog_thesis" / "paths.py")
_paths = _ilu.module_from_spec(_spec); _spec.loader.exec_module(_paths)
COCO_JSON_NAME = _paths.COCO_JSON_NAME
DOMAIN = "neuroendocrine_tumor"
PATCH = """
import sys, runpy, torch
if not torch.cuda.is_available():
    torch.Tensor.cuda = lambda self, *a, **k: self
    torch.nn.Module.cuda = lambda self, *a, **k: self
script = sys.argv[1]; sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
"""


def make_repo(tmp: Path, device: str):
    import torch
    shutil.copytree(REPO / "src", tmp / "src"); shutil.copytree(REPO / "scripts", tmp / "scripts")
    for p in ("data/splits", "data/raw/annotations", "data/processed/rois", f"outputs/m0/{DOMAIN}"):
        (tmp / p).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    target = [f"{i:03d}.tiff" for i in range(1, 7)]; test, pool = target[:3], target[3:]
    src_train, src_val = ["101.tiff", "102.tiff"], ["103.tiff", "104.tiff"]
    rows, anns, aid = [], [], 1
    for i, c in enumerate(target + src_train + src_val, start=1):
        dom = DOMAIN if c in target else "melanoma"
        img = (rng.uniform(150, 255, (640, 640, 3))).astype(np.uint8)
        nm, nh = (0, 2) if c == pool[1] else (2, 2)   # one pool case without mitoses
        for j in range(nm + nh):
            x, y = rng.uniform(40, 600, 2)
            img[int(y) - 10:int(y) + 10, int(x) - 10:int(x) + 10] = 40
            anns.append({"id": aid, "image_id": i, "category_id": 1 if j < nm else 2, "bbox": [x - 25, y - 25, x + 25, y + 25]}); aid += 1
        np.save(tmp / f"data/processed/rois/{c.split('.')[0]}.npy", img)
        np.save(tmp / f"data/processed/rois/{c.split('.')[0]}_mask.npy", np.ones((40, 40), np.float32))
        rows.append(f"{c},{i},{dom},x,640,640,{nm},{nh}")
    (tmp / "data/manifest.csv").write_text("file_name,image_id,domain,tumor_type,width,height,n_mitotic,n_hard_negative\n" + "\n".join(rows) + "\n")
    json.dump({"annotations": anns, "images": [], "categories": []}, open(tmp / "data" / "raw" / "annotations" / COCO_JSON_NAME, "w"))  # synthetic copy, same layout as paths.coco_json()
    split = {"target_domain": DOMAIN, "seed": 42, "test": test, "pool": pool, "ks": [1, 2, 3], "totals": {}, "min_mitoses_first": 0,
             "cases": {c: {"bin": "x"} for c in target},
             "draw_subsets": [{"draw": 0, "budgets": {"1": pool[:1], "2": pool[:2], "3": pool}},
                              {"draw": 1, "budgets": {"1": pool[1:2], "2": pool[1:], "3": pool[1:] + pool[:1]}}]}
    json.dump(split, open(tmp / "data/splits/target_neuroendocrine_case_split.json", "w"))
    json.dump({"train": src_train, "val": src_val, "test": target}, open(tmp / f"data/splits/lodo_{DOMAIN}.json", "w"))
    sys.path.insert(0, str(tmp / "src"))
    from midog_thesis import detection as D
    torch.manual_seed(0); m = D.build_model(pretrained=False).to(device).eval()
    torch.save(m.state_dict(), tmp / f"outputs/m0/{DOMAIN}/model.pt")
    dets = {c: D.detect_roi(m, c, device=device) for c in target + src_val}
    pickle.dump({c: dets[c] for c in target}, open(tmp / f"outputs/m0/{DOMAIN}/test_dets.pkl", "wb"))
    pickle.dump({c: dets[c] for c in src_val}, open(tmp / f"outputs/m0/{DOMAIN}/val_dets.pkl", "wb"))
    cd = tmp / f"outputs/correction/{DOMAIN}/m0_candidates_seed0"; cd.mkdir(parents=True)
    for name, cs in (("target", target), ("source_val", src_val), ("source_train", src_train)):
        res = {}
        for c in cs:
            r = D.detect_roi_feats(m, c, device=device); res[c] = {k: r[k] for k in ("xy", "score", "det", "n_tiles")}
        pickle.dump(res, open(cd / f"{name}.pkl", "wb"))
    return split


def main():
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tmp = Path(tempfile.mkdtemp(prefix="step2_smoke_")); print("smoke repo:", tmp, "device:", device, flush=True)
    split = make_repo(tmp, device)
    (tmp / "_patch.py").write_text(PATCH)
    env = {**os.environ, "PYTHONWARNINGS": "ignore"}

    def run(script, *args, ok=True):
        cmd = [sys.executable, str(tmp / "_patch.py"), str(tmp / "scripts/step2" / script), "--smoke", *args]
        p = subprocess.run(cmd, cwd=tmp, env=env, capture_output=True, text=True)
        print(f"--- {script} {' '.join(args)} -> exit {p.returncode}\n{p.stdout[-1500:]}", flush=True)
        if ok and p.returncode != 0:
            print(p.stderr[-4000:]); sys.exit(f"SMOKE FAIL: {script} {args}")
        return p

    dev = ["--device", device]
    run("build_label_manifests.py")
    run("build_label_manifests.py")   # re-run: same content, must not fail or overwrite
    run("run_step2_m.py", "--mode", "fair", "--legacy-labels", *dev)
    run("run_step2_m.py", "--mode", "fair", *dev); run("run_step2_m.py", "--mode", "control", *dev)
    run("run_step2_b2.py", "--mode", "fair", *dev); run("run_step2_b2.py", "--mode", "control", *dev)
    run("run_step2_b3.py", "--mode", "fair", *dev); run("run_step2_b3.py", "--mode", "control", *dev)
    run("eval_step2.py")

    out = tmp / "results_step2"; test = set(split["test"]); checks = {}
    man = sorted((out / "manifests").rglob("K*_d*.json"))
    checks["manifests_written"] = len(man) == 2 * 2 * 3
    mm = [json.loads(p.read_text()) for p in man]
    checks["no_test_case_in_any_manifest"] = all(not (set(m["cases"]) | set(m["labels"])) & test for m in mm)
    checks["control_has_no_imposters"] = all(m["n_imposter"] == 0 for m in mm if m["mode"] == "control")
    checks["fair_has_imposters"] = any(m["n_imposter"] > 0 for m in mm if m["mode"] == "fair")
    skip = {(m["K"], m["draw"]): m["skip_reason"] for m in mm if m["mode"] == "fair"}
    checks["control_same_skip_rows_as_fair"] = all(skip[(m["K"], m["draw"])] == m["skip_reason"] for m in mm if m["mode"] == "control")
    trained = [k for k, v in skip.items() if v is None]
    for meth, pat, f in (("M", "correction/{d}/m_{mode}_K{K}_d{dr}_seed0", "scores.pkl"),
                         ("B2", "b2/{d}/b2_{mode}_K{K}_d{dr}_seed0", "dets.pkl"), ("B3", "b3/{d}/b3_{mode}_K{K}_d{dr}_seed0", "dets.pkl")):
        for mode in ("fair", "control"):
            checks[f"{meth}_{mode}_runs_complete"] = all((out / pat.format(d=DOMAIN, mode=mode, K=k, dr=dr) / f).exists() for k, dr in trained)
    info = [json.loads(p.read_text()) for p in (out / f"correction/{DOMAIN}").glob("m_fair_*/train_info.json")]
    checks["M_fair_uses_imposter_boxes"] = any(i["n_box_imposter"] > 0 for i in info) and all(i["uses_box_examples"] for i in info)
    leg = [json.loads(p.read_text()) for p in (out / f"correction/{DOMAIN}").glob("m_legacy_*/train_info.json")]
    checks["M_legacy_has_no_box_examples"] = bool(leg) and all(not i["uses_box_examples"] for i in leg)
    ev = json.loads((out / "eval/step2_eval_r30.json").read_text())
    methods = {r["method"] for r in ev["summary"]}
    checks["eval_has_fair_and_control_rows"] = {"B2_fair", "B2_control", "B3_fair", "B3_control", "M_fair", "M_control", "M_legacy"} <= methods
    checks["eval_no_missing_files"] = not ev["meta"]["missing_run_files"]
    checks["eval_pairs_fair_control"] = any("diff_fair_minus_control_ci95" in r for r in ev["summary"])
    # leak guard: put a test case into a manifest (with a valid hash) and confirm the runners refuse it
    sys.path.insert(0, str(tmp / "src")); from midog_thesis import step2_labels as L
    k, dr = trained[0]; p = L.manifest_path(out, "fair", k, dr); m = json.loads(p.read_text())
    tc = split["test"][0]; m["cases"].append(tc); m["labels"][tc] = {"mitosis": [], "imposter": []}; m["content_sha256"] = L.content_sha(m)
    p.write_text(json.dumps(m))
    r = run("run_step2_m.py", "--mode", "fair", *dev, ok=False)
    checks["leak_guard_refuses_test_case"] = r.returncode != 0 and "LeakError" in r.stderr
    print("\nSMOKE CHECKS"); [print(f"  {'PASS' if v else 'FAIL'}  {k}") for k, v in checks.items()]
    if not all(checks.values()):
        sys.exit(f"SMOKE FAIL (folder kept: {tmp})")
    shutil.rmtree(tmp); print("all smoke checks passed; temporary folder removed")


if __name__ == "__main__":
    main()
