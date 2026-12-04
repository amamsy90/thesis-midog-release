"""B2: classification-layer-only update of the M0 neuroendocrine-fold detector on K labelled target cases.

  .venv/bin/python scripts/run_b2_head.py            # train (GPU), infer once for all heads, evaluate

Start point: outputs/m0/<domain>/model.pt (Week 3, trained on the 6 source domains). Only
roi_heads.box_predictor.cls_score (weight + bias) is trained; BatchNorm stays in eval mode.
K = 1 and labelled sets with zero mitoses are not trained (see midog_thesis.b2.skip_reason).
Each trained (K, draw) gets outputs/b2/<domain>/m0_cls_K<K>_d<draw>_seed0/{run_manifest.json,cls_score.pt,train.log,dets.pkl}.
The unchanged M0 head is re-run through the same inference path in outputs/b2/<domain>/m0_reference_seed0/ and checked
against the saved Week 3 detections. Results: docs/results/b2/<domain>_m0.{json,md}.
"""
from __future__ import annotations

import argparse, json, pickle, sys, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from midog_thesis import b0_b1 as BB, b2 as B2, det_eval as E, detection as D, runs as R  # noqa: E402

# Fixed in advance, same for every K and draw (no early stopping: there are no extra labels to stop on).
SCHEDULE = {"iters": 300, "bs": 8, "lr": 1e-3, "warmup": 20, "momentum": 0.9, "weight_decay": 1e-4, "clip": 10.0,
            "cosine_to_zero": True, "p_mf": 0.5, "p_hn": 0.25, "crop": D.CROP, "workers": 8,
            "trainable": "roi_heads.box_predictor.cls_score (weight+bias)", "loss": "loss_classifier only",
            "bn": "all BatchNorm in eval mode", "amp": "bf16 autocast"}
SEED = 0
RADII = (30.0, 25.0)


def fmt(v):
    v = np.asarray(v, float); return f"{v.mean():.3f} ± {v.std(ddof=1):.3f}" if len(v) > 1 else f"{v.mean():.3f}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--domain", default="neuroendocrine_tumor"); a = ap.parse_args()
    t_all = time.time()
    split_path = ROOT / f"data/splits/target_{a.domain.split('_')[0]}_case_split.json"
    split = json.loads(split_path.read_text()); assert split["min_mitoses_first"] == 0
    m0_dir = ROOT / f"outputs/m0/{a.domain}"; model_path = m0_dir / "model.pt"
    saved_test = pickle.load(open(m0_dir / "test_dets.pkl", "rb")); saved_val = pickle.load(open(m0_dir / "val_dets.pkl", "rb"))
    test, val_cases = list(split["test"]), list(saved_val)
    ann = D.load_annotations()
    gts = {c: BB.gt_centres(ann[c]["mf"]) for c in val_cases + test + list(split["pool"])}
    commit = R.git_commit(ROOT); split_sha = R.file_sha256(split_path); model_sha = R.file_sha256(model_path)
    out_root = ROOT / "outputs/b2" / a.domain

    def fresh_model():
        m = D.build_model(pretrained=False).cuda(); m.load_state_dict(torch.load(model_path, map_location="cuda")); return m.eval()

    # ---- runs to train
    jobs = []
    for d in split["draw_subsets"]:
        for k in split["ks"]:
            lab = list(d["budgets"][str(k)]); n = int(sum(len(gts[c]) for c in lab))
            jobs.append({"K": k, "draw": d["draw"], "lab": lab, "n_mit": n, "reason": B2.skip_reason(k, n)})
    timing = {}
    for j in [j for j in jobs if j["reason"] is None]:
        settings = {"experiment": "b2_cls_head", "domain": a.domain, "K": j["K"], "draw": j["draw"], "labelled_cases": j["lab"],
                    "seed": SEED, "schedule": SCHEDULE, "split_sha256": split_sha, "start_model_sha256": model_sha}
        rd = R.run_directory(ROOT / "outputs", "b2", a.domain, f"m0_cls_K{j['K']}_d{j['draw']}", SEED); j["dir"] = rd
        R.prepare_run(rd, {"fingerprint": R.fingerprint(settings), "settings": settings, "git_commit": commit,
                           "split_file": R.portable_path(split_path, ROOT), "start_model": R.portable_path(model_path, ROOT),
                           "match_radii_px": list(RADII), "primary_radius_px": 30.0})
        if (rd / "cls_score.pt").exists():
            continue
        m = fresh_model()
        with open(rd / "train.log", "a") as log:
            info = B2.train_head(m, ann, j["lab"], SCHEDULE, SEED, log)
        torch.save(B2.cls_state(m), rd / "cls_score.pt"); (rd / "train_info.json").write_text(json.dumps(info, indent=1))
        timing[f"K{j['K']}_d{j['draw']}_train_s"] = info["train_s"]
        print(f"trained K={j['K']} draw={j['draw']} ({j['n_mit']} mitoses) in {info['train_s']:.0f}s", flush=True)
        del m; torch.cuda.empty_cache()

    # ---- one inference pass for every head (frozen part shared)
    trained = [j for j in jobs if j["reason"] is None]
    ref_dir = R.run_directory(ROOT / "outputs", "b2", a.domain, "m0_reference", SEED)
    ref_settings = {"experiment": "b2_m0_reference", "domain": a.domain, "start_model_sha256": model_sha, "split_sha256": split_sha}
    R.prepare_run(ref_dir, {"fingerprint": R.fingerprint(ref_settings), "settings": ref_settings, "git_commit": commit,
                            "start_model": R.portable_path(model_path, ROOT), "note": "unchanged M0 head via detect_roi_multi"})
    infer_cases = list(dict.fromkeys(test + [c for j in trained for c in j["lab"]] + val_cases))
    dirs = {"m0": ref_dir, **{f"K{j['K']}_d{j['draw']}": j["dir"] for j in trained}}
    if not all((p / "dets.pkl").exists() for p in dirs.values()):
        m = fresh_model()
        heads = {"m0": {k.split(".")[-1]: v.cuda() for k, v in B2.cls_state(m).items()}}
        for j in trained:
            heads[f"K{j['K']}_d{j['draw']}"] = {k.split(".")[-1]: v.cuda() for k, v in torch.load(j["dir"] / "cls_score.pt").items()}
        dets = {h: {} for h in heads}; t0 = time.time()
        for i, c in enumerate(infer_cases):
            for h, v in B2.detect_roi_multi(m, heads, c).items(): dets[h][c] = v
            if (i + 1) % 20 == 0: print(f"infer {i+1}/{len(infer_cases)} {time.time()-t0:.0f}s", flush=True)
        timing["inference_s"] = time.time() - t0
        for h, p in dirs.items(): pickle.dump(dets[h], open(p / "dets.pkl", "wb"))
    dets = {h: pickle.load(open(p / "dets.pkl", "rb")) for h, p in dirs.items()}
    # reference check: the shared-pass M0 head must reproduce the saved Week 3 detections
    ref_ok = all(len(dets["m0"][c][1]) == len(src[c][1]) and np.allclose(np.sort(dets["m0"][c][1]), np.sort(src[c][1]), atol=1e-6)
                 for src, cs in ((saved_test, test), (saved_val, val_cases)) for c in cs)
    print("M0 reference reproduces saved detections:", ref_ok, flush=True)

    # ---- evaluation
    res = {}
    for radius in RADII:
        b01 = BB.run_b0_b1(split, saved_test | {c: saved_test[c] for c in split["pool"]}, saved_val, gts, radius)
        src_thr = b01["B0"]["source_val_threshold"]
        m_m0 = {c: E.match_image(dets["m0"][c][0], dets["m0"][c][1], gts[c], radius) for c in dets["m0"]}
        v0 = E.evaluate([m_m0[c] for c in val_cases], src_thr, radius=radius)
        rows = []
        for j in jobs:
            if j["reason"] is None:
                h = f"K{j['K']}_d{j['draw']}"
                mu = {c: E.match_image(dets[h][c][0], dets[h][c][1], gts[c], radius) for c in dets[h]}
                r = B2.evaluate_row(j["K"], j["draw"], j["lab"], None, mu, m_m0, test, val_cases, mu, src_thr, radius)
            else:
                r = B2.evaluate_row(j["K"], j["draw"], j["lab"], j["reason"], m_m0, m_m0, test, val_cases, m_m0, src_thr, radius)
            r["d_src_val_f1"] = r["src_val_f1"] - v0["f1"]; r["d_src_val_ap"] = r["src_val_ap"] - v0["ap"]
            rows.append(r)
        per_k = {}
        for k in split["ks"]:
            rk = [r for r in rows if r["K"] == k]
            per_k[str(k)] = {x: {"mean": float(np.mean([r[x] for r in rk])), "sd": float(np.std([r[x] for r in rk], ddof=1))}
                             for x in ("a_precision", "a_recall", "a_f1", "a_threshold", "b_precision", "b_recall", "b_f1",
                                       "ap_test", "d_src_val_f1", "d_src_val_ap")}
            per_k[str(k)]["n_updated"] = sum(r["updated"] for r in rk)
        res[str(int(radius))] = {"radius_px": radius, "B0": b01["B0"], "B1_per_K": b01["B1_per_K"], "B1_rows": b01["B1_rows"],
                                 "B2_per_K": per_k, "B2_rows": rows, "m0_src_val": {"f1": v0["f1"], "ap": v0["ap"], "threshold": src_thr},
                                 "oracle_test_diagnostic_m0": b01["oracle_test_diagnostic"],
                                 "test_cases": b01["test_cases"], "test_mitoses": b01["test_mitoses"]}
    timing["total_s_this_invocation"] = time.time() - t_all
    out = ROOT / "docs/results/b2"; out.mkdir(parents=True, exist_ok=True)
    meta = {"domain": a.domain, "start_model": R.portable_path(model_path, ROOT), "schedule": SCHEDULE, "seed": SEED,
            "git_commit": commit, "split_sha256": split_sha, "m0_reference_reproduces_saved": bool(ref_ok), "timing_s": timing,
            "variant_a": "threshold re-picked on the same K labelled cases after the update (in-sample)",
            "variant_b": "M0 source-validation threshold kept"}
    (out / f"{a.domain}_m0.json").write_text(json.dumps({"meta": meta, "by_radius": res}, indent=1) + "\n")
    (out / f"{a.domain}_m0.md").write_text(markdown(a.domain, meta, res))
    print((out / f"{a.domain}_m0.md").read_text())


def markdown(domain, meta, res):
    L = [f"# B0 / B1 / B2 on the {domain} case split (M0 detector)", "", "Status: preliminary. Ran before supervisor feedback; not to be extended until agreed.", "",
         f"Test set: {res['30']['test_cases']} cases, {res['30']['test_mitoses']} mitoses. Labels come only from the K pool cases of each draw.",
         "B2 = only roi_heads.box_predictor.cls_score (weight and bias) trained on the K labelled cases; everything else frozen.",
         f"Schedule (fixed in advance, same for every K and draw): {json.dumps({k: meta['schedule'][k] for k in ('iters','bs','lr','warmup','momentum','weight_decay')})}, cosine to 0, seed {meta['seed']}.",
         "K = 1 is not trained (threshold only), so B2 at K = 1 equals B1 at K = 1 (variant a) and B0 (variant b).",
         "Rows whose labelled cases have zero mitoses are not trained either and fall back the same way (fallback_no_mitoses).",
         "Variant a: threshold re-picked on the same K cases after the update (in-sample). Variant b: M0 source-validation threshold.", ""]
    for r in ("30", "25"):
        x = res[r]; b0 = x["B0"]
        L += [f"## Radius {r} px" + (" (primary)" if r == "30" else ""), "",
              "| Method | K | P | R | F1 | Threshold | AP (test) | Updated draws |", "|---|---|---|---|---|---|---|---|",
              f"| B0 | - | {b0['precision']:.3f} | {b0['recall']:.3f} | {b0['f1']:.3f} | {b0['source_val_threshold']:.3f} | {b0['ap']:.3f} | - |"]
        for k in x["B1_per_K"]:
            s = x["B1_per_K"][k]
            L.append(f"| B1 | {k} | {s['precision']['mean']:.3f} ± {s['precision']['sd']:.3f} | {s['recall']['mean']:.3f} ± {s['recall']['sd']:.3f} | "
                     f"{s['f1']['mean']:.3f} ± {s['f1']['sd']:.3f} | {s['threshold']['mean']:.3f} ± {s['threshold']['sd']:.3f} | {b0['ap']:.3f} | - |")
        for v in ("a", "b"):
            for k, s in x["B2_per_K"].items():
                g = lambda n: f"{s[n]['mean']:.3f} ± {s[n]['sd']:.3f}"
                L.append(f"| B2{v} | {k} | {g(v+'_precision')} | {g(v+'_recall')} | {g(v+'_f1')} | "
                         f"{g('a_threshold') if v == 'a' else format(x['B0']['source_val_threshold'], '.3f')} | {g('ap_test')} | {s['n_updated']}/5 |")
        o = x["oracle_test_diagnostic_m0"]
        L += ["", f"Diagnostic only, not a result: oracle threshold on the test cases gives M0 F1 {o['f1']:.3f}. "
              "Per-row B2 oracle F1 is in the per-draw table.", "",
              f"Source drift: M0 on the 45 source-validation cases has F1 {x['m0_src_val']['f1']:.3f} "
              f"and AP {x['m0_src_val']['ap']:.3f} at threshold {x['m0_src_val']['threshold']:.3f}. Change after the update (mean ± sd over draws):", "",
              "| K | dF1 source val | dAP source val |", "|---|---|---|"]
        for k, s in x["B2_per_K"].items():
            L.append(f"| {k} | {s['d_src_val_f1']['mean']:+.3f} ± {s['d_src_val_f1']['sd']:.3f} | {s['d_src_val_ap']['mean']:+.3f} ± {s['d_src_val_ap']['sd']:.3f} |")
        L += ["", "Per draw (B2):", "", "| K | Draw | Lab. mitoses | Updated | Thr a | F1 a | F1 b | AP | Oracle F1 (diag.) | dF1 src | dAP src | Note |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for q in sorted(x["B2_rows"], key=lambda t: (t["K"], t["draw"])):
            note = "fallback_no_mitoses" if q["fallback_no_mitoses"] else (q["skip_reason"] or "")
            L.append(f"| {q['K']} | {q['draw']} | {q['labelled_mitoses']} | {'yes' if q['updated'] else 'no'} | {q['a_threshold']:.3f} | {q['a_f1']:.3f} | "
                     f"{q['b_f1']:.3f} | {q['ap_test']:.3f} | {q['oracle_test_f1_diagnostic']:.3f} | {q['d_src_val_f1']:+.3f} | {q['d_src_val_ap']:+.3f} | {note} |")
        L.append("")
    L.append(f"M0 reference through the shared inference path reproduces the saved Week 3 detections: {meta['m0_reference_reproduces_saved']}.")
    L.append(f"Timing (s): {json.dumps({k: round(v) for k, v in meta['timing_s'].items()})}. Mean ± sd over 5 draws, sd with ddof=1.")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
