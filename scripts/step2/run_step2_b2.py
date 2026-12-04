"""Step 2: B2 (classification layer only) with the shared labels (fair) or without target labels (control). GPU.

  .venv/bin/python scripts/step2/run_step2_b2.py --mode fair
  .venv/bin/python scripts/step2/run_step2_b2.py --mode control

Training is midog_thesis.b2.train_head with the SCHEDULE of scripts/run_b2_head.py (imported unchanged): same crops,
augmentation, 300 iterations, seed, BatchNorm handling and loss. The only change: CropSampler gets an annotation
view built from the shared manifest (step2_labels.ann_view), so it sees exactly the manifest mitosis boxes (class 1)
and imposter boxes (class 2) of the K cases. In fair mode these are the same boxes the original run used.
Outputs: results_step2/b2/<domain>/b2_<mode>_K<K>_d<d>_seed<s>/{run_manifest.json,cls_score.pt,train.log,train_info.json,dets.pkl}
"""
from __future__ import annotations

import json, pickle, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as CM  # noqa: E402
from common import L, R  # noqa: E402


def main():
    ap = CM.base_args(__doc__); ap.add_argument("--device", default="cuda"); a = ap.parse_args()
    t_all = time.time(); ctx = CM.setup(a); test, val = ctx["test"], ctx["val"]
    from midog_thesis import b2 as B2, detection as D
    SCHEDULE = dict(CM.import_script("run_b2_head").SCHEDULE)
    if a.smoke:
        SCHEDULE.update(iters=2, bs=1, warmup=1, workers=0)
    ann = D.load_annotations(); jobs = CM.jobs(ctx, a.mode); model_sha = R.file_sha256(ctx["model_path"])

    def fresh_model():
        m = D.build_model(pretrained=False).to(a.device); m.load_state_dict(torch.load(ctx["model_path"], map_location=a.device)); return m.eval()

    trained = [j for j in jobs if j["reason"] is None]; timing = {}
    for j in trained:
        CM.assert_no_test(j["lab"], ctx, f"B2 {a.mode} K={j['K']} d={j['draw']}")
        settings = {"experiment": f"step2_b2_{a.mode}", "domain": a.domain, "K": j["K"], "draw": j["draw"], "labelled_cases": j["lab"],
                    "seed": a.seed, "schedule": SCHEDULE, "split_sha256": ctx["split_sha"], "start_model_sha256": model_sha,
                    "label_manifest_sha256": j["manifest"]["content_sha256"]}
        rd = R.run_directory(ctx["out_root"], "b2", a.domain, f"b2_{a.mode}_K{j['K']}_d{j['draw']}", a.seed); j["dir"] = rd
        R.prepare_run(rd, {"fingerprint": R.fingerprint(settings), "settings": settings, "git_commit": ctx["commit"],
                           "label_manifest": str(L.manifest_path(ctx["out_root"], a.mode, j["K"], j["draw"]))}, allow_commit_mismatch=True)
        if (rd / "cls_score.pt").exists():
            continue
        view = L.ann_view(j["manifest"], ann)
        m = fresh_model()
        with open(rd / "train.log", "a") as log:
            info = B2.train_head(m, view, j["lab"], SCHEDULE, a.seed, log)
        info.update(manifest_mitoses=j["n_mit"], manifest_imposters=j["n_imp"])
        torch.save(B2.cls_state(m), rd / "cls_score.pt"); (rd / "train_info.json").write_text(json.dumps(info, indent=1))
        timing[f"K{j['K']}_d{j['draw']}_train_s"] = info["train_s"]
        print(f"B2 {a.mode} K={j['K']} draw={j['draw']} trained in {info['train_s']:.0f}s", flush=True)
        del m
        if a.device.startswith("cuda"): torch.cuda.empty_cache()

    # one shared inference pass for all heads of this mode (same path as scripts/run_b2_head.py)
    todo = [j for j in trained if not (j["dir"] / "dets.pkl").exists()]
    if todo:
        m = fresh_model()
        heads = {"m0": {k.split(".")[-1]: v.to(a.device) for k, v in B2.cls_state(m).items()}}
        for j in todo:
            heads[f"K{j['K']}_d{j['draw']}"] = {k.split(".")[-1]: v.to(a.device) for k, v in torch.load(j["dir"] / "cls_score.pt", map_location=a.device).items()}
        cases = list(dict.fromkeys(test + [c for j in todo for c in j["lab"]] + val))
        dets = {h: {} for h in heads}; t0 = time.time()
        for i, c in enumerate(cases):
            for h, v in B2.detect_roi_multi(m, heads, c, device=a.device).items(): dets[h][c] = v
            if (i + 1) % 20 == 0: print(f"infer {i+1}/{len(cases)} {time.time()-t0:.0f}s", flush=True)
        timing["inference_s"] = time.time() - t0
        ok = all(len(dets["m0"][c][1]) == len(src[c][1]) and np.allclose(np.sort(dets["m0"][c][1]), np.sort(src[c][1]), atol=1e-6)
                 for src, cs in ((ctx["saved_test"], test), (ctx["saved_val"], val)) for c in cs)
        print("M0 reference through the shared inference path reproduces saved detections:", ok, flush=True)
        if not ok and not a.smoke:
            sys.exit("STOP: the M0 head does not reproduce the saved detections; B2 detections not saved.")
        for j in todo:
            pickle.dump(dets[f"K{j['K']}_d{j['draw']}"], open(j["dir"] / "dets.pkl", "wb"))
    timing["total_s"] = time.time() - t_all
    out = ctx["out_root"] / "b2" / a.domain; out.mkdir(parents=True, exist_ok=True); (out / f"timing_b2_{a.mode}.json").write_text(json.dumps(timing, indent=1))
    print("done", json.dumps({k: round(v, 1) for k, v in timing.items()}))


if __name__ == "__main__":
    main()
