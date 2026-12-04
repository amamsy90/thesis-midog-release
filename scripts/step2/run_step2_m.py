"""Step 2: correction model M with the shared labels (fair) or without target labels (control).

  .venv/bin/python scripts/step2/run_step2_m.py --mode fair
  .venv/bin/python scripts/step2/run_step2_m.py --mode control
  .venv/bin/python scripts/step2/run_step2_m.py --mode fair --legacy-labels   # optional regression check

Same g, features, loss, anchor, optimiser, 300 steps, seed and skip rule as scripts/run_correction_model.py (its CONFIG
is imported unchanged). What changes is only where the labels come from: the shared manifest of the mode.
  - candidates of the K cases: y = 1 if matched (30 px) to a manifest mitosis, else 0 (as before);
  - plus one example per manifest box from the frozen M0 box head: mitosis boxes y = 1, imposter boxes y = 0.
--legacy-labels drops the box examples, which is the original M labelling, and compares the result with the saved
original scores (outputs/correction/...), to show the new code reproduces the old run.

Reads (never writes) outputs/correction/<domain>/m0_candidates_seed0/ when it exists; otherwise the candidates are
computed into results_step2/. Outputs: results_step2/correction/<domain>/m_<mode>_K<K>_d<d>_seed<s>/
{run_manifest.json,g.pt,train.log,train_info.json,scores.pkl}.
"""
from __future__ import annotations

import json, pickle, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as CM  # noqa: E402
from common import BB, L, R  # noqa: E402


def box_features(cache_path: Path, manifests: list, model_path: Path, device: str, test) -> dict:
    """Frozen-M0 box-head features of every manifest box (pool cases only). Cached per case; reused only if the boxes match."""
    from midog_thesis import detection as D
    cache = pickle.load(open(cache_path, "rb")) if cache_path.exists() else {}
    want = {}
    for m in manifests:
        for c in m["cases"]:
            want.setdefault(c, m["labels"][c])
            assert want[c] == m["labels"][c], f"labels of {c} differ between manifests of one mode"
    CM.assert_no_test(want, {"test": test}, "box features")
    model = None
    for c, lab in want.items():
        if c in cache and cache[c]["boxes"] == lab:
            continue
        if model is None:
            model = D.build_model(pretrained=False).to(device); model.load_state_dict(torch.load(model_path, map_location=device)); model.eval()
        entry = {"boxes": lab}
        for k in ("mitosis", "imposter"):
            if len(lab[k]):
                f, p = D.gt_box_features(model, c, np.asarray(lab[k], np.float32), device=device)
                entry[k] = (f, p)
            else:
                entry[k] = (np.zeros((0, 1024), np.float16), np.zeros(0, np.float32))
        cache[c] = entry
    cache_path.parent.mkdir(parents=True, exist_ok=True); pickle.dump(cache, open(cache_path, "wb"))
    return {c: cache[c] for c in want}


def main():
    ap = CM.base_args(__doc__)
    ap.add_argument("--legacy-labels", action="store_true", help="original M labels (candidates only, no imposters); fair mode only")
    ap.add_argument("--device", default="cuda", help="device for the one-off feature extraction (g itself trains on CPU)")
    a = ap.parse_args()
    assert not (a.legacy_labels and a.mode != "fair"), "--legacy-labels is a regression check of the fair labels only"
    t_all = time.time(); torch.set_num_threads(8)
    ctx = CM.setup(a); test, pool, val = ctx["test"], ctx["pool"], ctx["val"]
    rcm = CM.import_script("run_correction_model")
    from midog_thesis import correction as C, detection as D
    CONFIG = dict(rcm.CONFIG)
    if a.smoke:
        CONFIG.update(steps=3, src_batch=16)
    lodo_path = CM.ROOT / f"data/splits/lodo_{a.domain}.json"; lodo = json.loads(lodo_path.read_text())
    train_cases = list(lodo["train"])
    assert set(val) == set(lodo["val"]) and set(test + pool) == set(lodo["test"]) and not set(train_cases) & set(lodo["test"])
    ann = D.load_annotations()
    gts = {c: BB.gt_centres(ann[c]["mf"]) for c in val + test + pool}
    thr = CM.source_threshold(ctx["saved_val"], gts, strict=not a.smoke)
    jobs = CM.jobs(ctx, a.mode)
    model_sha = R.file_sha256(ctx["model_path"])
    out = ctx["out_root"] / "correction" / a.domain; timing = {}

    # ---- frozen candidates (reuse the original cache read-only when present)
    orig = CM.ROOT / f"outputs/correction/{a.domain}/m0_candidates_seed0"
    names = ("target", "source_val", "source_train")
    if all((orig / f"{n}.pkl").exists() for n in names):
        cands = {n: pickle.load(open(orig / f"{n}.pkl", "rb")) for n in names}; cand_src = R.portable_path(orig, CM.ROOT)
    else:
        cdir = out / f"m0_candidates_seed{a.seed}"; cdir.mkdir(parents=True, exist_ok=True); t0 = time.time()
        cands = rcm.cache_candidates(cdir, {"target": test + pool, "source_val": val, "source_train": train_cases}, ctx["model_path"])
        timing["candidate_cache_s"] = time.time() - t0; cand_src = R.portable_path(cdir, CM.ROOT)
    bad = rcm.check_against_saved(cands["target"], ctx["saved_test"]) + rcm.check_against_saved(cands["source_val"], ctx["saved_val"])
    assert not bad, f"candidates differ from the saved M0 detections: {bad[:5]}"
    tr = cands["source_train"]
    f_s = np.concatenate([tr[c]["det"] for c in train_cases]).astype(np.float32)
    z_s = C.logit(np.concatenate([tr[c]["score"] for c in train_cases]))
    stats = C.standardiser(f_s, z_s); x_s = C.inputs(f_s, z_s, stats); del f_s
    allc = {**cands["target"], **cands["source_val"]}
    X = {c: C.inputs(v["det"], C.logit(v["score"]), stats) for c, v in allc.items()}

    trained = [j for j in jobs if j["reason"] is None]
    bf = None
    if not a.legacy_labels:
        t0 = time.time()
        bf = box_features(out / f"box_feats_{a.mode}_seed{a.seed}.pkl", [j["manifest"] for j in trained], ctx["model_path"], a.device, test)
        timing["box_feature_s"] = time.time() - t0

    tag = "legacy" if a.legacy_labels else a.mode
    for j in trained:
        CM.assert_no_test(j["lab"], ctx, f"M {tag} K={j['K']} d={j['draw']}")
        settings = {"experiment": f"step2_correction_m_{tag}", "domain": a.domain, "K": j["K"], "draw": j["draw"],
                    "labelled_cases": j["lab"], "seed": a.seed, "config": CONFIG, "split_sha256": ctx["split_sha"],
                    "start_model_sha256": model_sha, "label_manifest_sha256": j["manifest"]["content_sha256"],
                    "box_examples": not a.legacy_labels, "source_threshold": thr}
        rd = R.run_directory(out.parent.parent, "correction", a.domain, f"m_{tag}_K{j['K']}_d{j['draw']}", a.seed); j["dir"] = rd
        R.prepare_run(rd, {"fingerprint": R.fingerprint(settings), "settings": settings, "git_commit": ctx["commit"],
                           "candidate_cache": cand_src, "label_manifest": str(L.manifest_path(ctx["out_root"], a.mode, j["K"], j["draw"]))},
                      allow_commit_mismatch=True)
        if (rd / "scores.pkl").exists():
            continue
        feats, z_t, y, info = L.m_training_set(j["manifest"], allc, bf, CONFIG["label_radius_px"], C.logit, C.candidate_labels)
        x_t = C.inputs(feats, z_t, stats)
        with open(rd / "train.log", "a") as log:
            g, tinfo = C.train(x_t, z_t, y, x_s, CONFIG, a.seed, log)
        info.update(tinfo, n_examples=int(len(y)), n_positive=int(y.sum()), manifest_mitoses=j["n_mit"], manifest_imposters=j["n_imp"])
        torch.save(g.state_dict(), rd / "g.pt"); (rd / "train_info.json").write_text(json.dumps(info, indent=1))
        sc = {c: C.apply_scores(allc[c]["score"], C.residual(g, X[c])) for c in dict.fromkeys(test + j["lab"] + val)}
        pickle.dump(sc, open(rd / "scores.pkl", "wb"))
        timing[f"K{j['K']}_d{j['draw']}_train_s"] = tinfo["train_s"]
        print(f"M {tag} K={j['K']} draw={j['draw']}: {info['n_examples']} examples, {info['n_positive']} positive, "
              f"{info['n_box_imposter']} imposter boxes, {tinfo['train_s']:.1f}s", flush=True)

    if a.legacy_labels:   # regression check against the original run
        diffs = {}
        for j in trained:
            p = CM.ROOT / f"outputs/correction/{a.domain}/m0_corr_K{j['K']}_d{j['draw']}_seed{a.seed}/scores.pkl"
            if p.exists():
                o = pickle.load(open(p, "rb")); n = pickle.load(open(j["dir"] / "scores.pkl", "rb"))
                diffs[f"K{j['K']}_d{j['draw']}"] = float(max(np.max(np.abs(o[c] - n[c]), initial=0.0) for c in o))
        (out / "legacy_vs_original.json").write_text(json.dumps(diffs, indent=1))
        print("max |score difference| legacy re-run vs original M:", diffs)
    timing["total_s"] = time.time() - t_all
    (out / f"timing_m_{tag}.json").write_text(json.dumps(timing, indent=1))
    print("done", json.dumps({k: round(v, 1) for k, v in timing.items()}))


if __name__ == "__main__":
    main()
