"""Step 2: B3 (full fine-tuning) with the shared labels (fair) or without target labels (control). GPU, the slow one.

  .venv/bin/python scripts/step2/run_step2_b3.py --mode fair
  .venv/bin/python scripts/step2/run_step2_b3.py --mode control

Training is midog_thesis.b3.train_full with the SCHEDULE of scripts/run_b3_finetune.py (imported unchanged): 500
iterations, batch 8, all losses, BatchNorm in training mode, same seed. The only change: CropSampler gets the
annotation view of the shared manifest (mitosis = class 1, imposter = class 2). Inference: detection.detect_roi on
the 30 test cases (scoring only), the K labelled cases and the 45 source-validation cases, as before.
Outputs: results_step2/b3/<domain>/b3_<mode>_K<K>_d<d>_seed<s>/{run_manifest.json,model.pt,train.log,train_info.json,dets.pkl}
model.pt is about 173 MB per run (14 runs per mode).
"""
from __future__ import annotations

import json, pickle, sys, time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as CM  # noqa: E402
from common import L, R  # noqa: E402


def main():
    ap = CM.base_args(__doc__); ap.add_argument("--device", default="cuda"); a = ap.parse_args()
    t_all = time.time(); ctx = CM.setup(a); test, val = ctx["test"], ctx["val"]
    from midog_thesis import b3 as B3, detection as D
    SCHEDULE = dict(CM.import_script("run_b3_finetune").SCHEDULE)
    if a.smoke:
        SCHEDULE.update(iters=2, bs=1, warmup=1, workers=0)
    # b3.train_full builds CropSampler with its default p_mf=0.5, p_hn=0.25; make sure the schedule says the same
    assert SCHEDULE["p_mf"] == 0.5 and SCHEDULE["p_hn"] == 0.25
    ann = D.load_annotations(); jobs = CM.jobs(ctx, a.mode); model_sha = R.file_sha256(ctx["model_path"]); timing = {}
    for j in [j for j in jobs if j["reason"] is None]:
        CM.assert_no_test(j["lab"], ctx, f"B3 {a.mode} K={j['K']} d={j['draw']}")
        settings = {"experiment": f"step2_b3_{a.mode}", "domain": a.domain, "K": j["K"], "draw": j["draw"], "labelled_cases": j["lab"],
                    "seed": a.seed, "schedule": SCHEDULE, "split_sha256": ctx["split_sha"], "start_model_sha256": model_sha,
                    "label_manifest_sha256": j["manifest"]["content_sha256"]}
        rd = R.run_directory(ctx["out_root"], "b3", a.domain, f"b3_{a.mode}_K{j['K']}_d{j['draw']}", a.seed)
        R.prepare_run(rd, {"fingerprint": R.fingerprint(settings), "settings": settings, "git_commit": ctx["commit"],
                           "label_manifest": str(L.manifest_path(ctx["out_root"], a.mode, j["K"], j["draw"]))}, allow_commit_mismatch=True)
        m = D.build_model(pretrained=False).to(a.device)
        if (rd / "model.pt").exists():
            m.load_state_dict(torch.load(rd / "model.pt", map_location=a.device)); m.eval()
        else:
            m.load_state_dict(torch.load(ctx["model_path"], map_location=a.device))
            with open(rd / "train.log", "a") as log:
                info = B3.train_full(m, L.ann_view(j["manifest"], ann), j["lab"], SCHEDULE, a.seed, log)
            info.update(manifest_mitoses=j["n_mit"], manifest_imposters=j["n_imp"])
            torch.save(m.state_dict(), rd / "model.pt"); (rd / "train_info.json").write_text(json.dumps(info, indent=1))
            timing[f"K{j['K']}_d{j['draw']}_train_s"] = info["train_s"]
        p = rd / "dets.pkl"; dets = pickle.load(open(p, "rb")) if p.exists() else {}
        need = [c for c in dict.fromkeys(test + j["lab"] + val) if c not in dets]; t0 = time.time()
        for i, c in enumerate(need):
            dets[c] = D.detect_roi(m, c, device=a.device)
            if (i + 1) % 25 == 0: pickle.dump(dets, open(p, "wb"))
        pickle.dump(dets, open(p, "wb"))
        if need: timing[f"K{j['K']}_d{j['draw']}_infer_s"] = time.time() - t0
        print(f"B3 {a.mode} K={j['K']} draw={j['draw']} done, {time.time()-t_all:.0f}s elapsed", flush=True)
        del m
        if a.device.startswith("cuda"): torch.cuda.empty_cache()
    timing["total_s"] = time.time() - t_all
    out = ctx["out_root"] / "b3" / a.domain; out.mkdir(parents=True, exist_ok=True)
    (out / f"timing_b3_{a.mode}.json").write_text(json.dumps(timing, indent=1))
    print("done", json.dumps({k: round(v, 1) for k, v in timing.items()}))


if __name__ == "__main__":
    main()
