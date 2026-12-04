"""M: correction model on frozen M0 features, trained on the K labelled target cases of each draw, with a source anchor.

  .venv/bin/python scripts/run_correction_model.py

Step 1 (GPU, once): frozen M0 candidates + 1024-d box-head features for the 55 target cases, the 45 source-validation
cases and the 403 source-training cases of the LODO fold, in outputs/correction/<domain>/m0_candidates_seed0/.
The target and source-validation candidates are checked against the saved Week 3 detections (same xy and scores).
Step 2 (CPU): one M per trained (K, draw) in outputs/correction/<domain>/m0_corr_K<K>_d<draw>_seed0/
{run_manifest.json,g.pt,train.log,train_info.json,scores.pkl}. Results: docs/results/correction/<domain>_m0.{json,md},
next to B0/B1 (recomputed), B2 (docs/results/b2) and B3 (docs/results/b3).
"""
from __future__ import annotations

import argparse, json, pickle, sys, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from midog_thesis import b0_b1 as BB, b2 as B2, correction as C, det_eval as E, detection as D, runs as R  # noqa: E402

# Fixed before any M result was seen; same for every K and draw. No early stopping, no tuning on test or source-val.
CONFIG = {"hidden": 64, "lr": 1e-3, "weight_decay": 1e-4, "steps": 300, "lam": 1.0, "src_batch": 4096,
          "optimizer": "Adam (L2 weight decay), full batch on target candidates", "label_radius_px": 30.0,
          "candidates": "M0 class-1 detections, score >= 0.05 (model box_score_thresh), per-tile + global NMS as M0",
          "features": "1024-d box-head (TwoMLPHead) feature of the final box + logit(s), standardised on source-train candidates",
          "g": "Linear(1025,64)-ReLU-Linear(64,1), last layer zero-initialised",
          "loss": "BCE(logit(s)+g) on labelled target candidates + lam*mean(g^2) on source-train candidates",
          "anchor_cases": "all source-training cases of the LODO fold (not the 45 source-validation cases)",
          "device": "cpu"}
SEED = 0
RADII = (30.0, 25.0)


def stat(rows, key):
    v = np.array([r[key] for r in rows], float)
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0}


def cache_candidates(cdir, groups, model_path):
    model = None; t0 = time.time()
    for name, cases in groups.items():
        p = cdir / f"{name}.pkl"; res = pickle.load(open(p, "rb")) if p.exists() else {}
        need = [c for c in cases if c not in res]
        for i, c in enumerate(need):
            if model is None:
                model = D.build_model(pretrained=False).cuda(); model.load_state_dict(torch.load(model_path, map_location="cuda")); model.eval()
            r = D.detect_roi_feats(model, c); res[c] = {k: r[k] for k in ("xy", "score", "det", "n_tiles")}
            if (i + 1) % 25 == 0:
                pickle.dump(res, open(p, "wb")); print(f"cache {name} {i+1}/{len(need)} {time.time()-t0:.0f}s", flush=True)
        pickle.dump(res, open(p, "wb"))
    if model is not None:
        del model; torch.cuda.empty_cache()
    return {n: pickle.load(open(cdir / f"{n}.pkl", "rb")) for n in groups}


def check_against_saved(cands, saved):
    bad = []
    for c, d in saved.items():
        x = cands[c]
        if not (np.array_equal(x["xy"], d[0]) and np.array_equal(x["score"], d[1])):
            bad.append(c)
    return bad


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--domain", default="neuroendocrine_tumor"); a = ap.parse_args()
    t_all = time.time(); torch.set_num_threads(8)
    split_path = ROOT / f"data/splits/target_{a.domain.split('_')[0]}_case_split.json"
    lodo_path = ROOT / f"data/splits/lodo_{a.domain}.json"
    split = json.loads(split_path.read_text()); assert split["min_mitoses_first"] == 0
    lodo = json.loads(lodo_path.read_text())
    m0_dir = ROOT / f"outputs/m0/{a.domain}"; model_path = m0_dir / "model.pt"
    saved_test = pickle.load(open(m0_dir / "test_dets.pkl", "rb")); saved_val = pickle.load(open(m0_dir / "val_dets.pkl", "rb"))
    test, pool, val_cases, train_cases = list(split["test"]), list(split["pool"]), list(saved_val), list(lodo["train"])
    assert set(val_cases) == set(lodo["val"]) and not set(train_cases) & set(val_cases)
    assert set(test + pool) == set(lodo["test"])
    ann = D.load_annotations()
    assert all(ann[c]["domain"] != a.domain for c in train_cases + val_cases)
    gts = {c: BB.gt_centres(ann[c]["mf"]) for c in val_cases + test + pool}
    commit = R.git_commit(ROOT); split_sha = R.file_sha256(split_path); model_sha = R.file_sha256(model_path)
    lodo_sha = R.file_sha256(lodo_path); timing = {}

    # ---- step 1: frozen candidates + features
    cset = {"experiment": "correction_m0_candidates", "domain": a.domain, "start_model_sha256": model_sha,
            "split_sha256": split_sha, "lodo_split_sha256": lodo_sha, "function": "detection.detect_roi_feats (defaults)"}
    cdir = R.run_directory(ROOT / "outputs", "correction", a.domain, "m0_candidates", SEED)
    R.prepare_run(cdir, {"fingerprint": R.fingerprint(cset), "settings": cset, "git_commit": commit,
                         "start_model": R.portable_path(model_path, ROOT)})
    t0 = time.time()
    cands = cache_candidates(cdir, {"target": test + pool, "source_val": val_cases, "source_train": train_cases}, model_path)
    timing["candidate_cache_s"] = time.time() - t0
    bad = check_against_saved(cands["target"], saved_test) + check_against_saved(cands["source_val"], saved_val)
    check = {"cases_checked": len(saved_test) + len(saved_val), "cases_differing_from_saved_m0_dets": bad,
             "n_candidates": {n: int(sum(len(v["score"]) for v in g.values())) for n, g in cands.items()}}
    (cdir / "check_vs_saved_m0.json").write_text(json.dumps(check, indent=1))
    print("candidate check:", check, flush=True)
    assert not bad, f"cached candidates differ from saved M0 detections: {bad[:5]}"

    tr = cands["source_train"]
    f_s = np.concatenate([tr[c]["det"] for c in train_cases]).astype(np.float32)
    z_s = C.logit(np.concatenate([tr[c]["score"] for c in train_cases]))
    stats = C.standardiser(f_s, z_s); x_s = C.inputs(f_s, z_s, stats); del f_s
    allc = {**cands["target"], **cands["source_val"]}
    X = {c: C.inputs(v["det"], C.logit(v["score"]), stats) for c, v in allc.items()}

    # ---- step 2: one M per trained (K, draw)
    jobs = []
    for d in split["draw_subsets"]:
        for k in split["ks"]:
            lab = list(d["budgets"][str(k)]); n = int(sum(len(gts[c]) for c in lab))
            jobs.append({"K": k, "draw": d["draw"], "lab": lab, "n_mit": n, "reason": B2.skip_reason(k, n)})
    for j in [j for j in jobs if j["reason"] is None]:
        settings = {"experiment": "correction_m", "domain": a.domain, "K": j["K"], "draw": j["draw"], "labelled_cases": j["lab"],
                    "seed": SEED, "config": CONFIG, "split_sha256": split_sha, "lodo_split_sha256": lodo_sha,
                    "start_model_sha256": model_sha}
        rd = R.run_directory(ROOT / "outputs", "correction", a.domain, f"m0_corr_K{j['K']}_d{j['draw']}", SEED); j["dir"] = rd
        R.prepare_run(rd, {"fingerprint": R.fingerprint(settings), "settings": settings, "git_commit": commit,
                           "split_file": R.portable_path(split_path, ROOT), "start_model": R.portable_path(model_path, ROOT),
                           "candidate_cache": R.portable_path(cdir, ROOT), "match_radii_px": list(RADII), "primary_radius_px": 30.0})
        if (rd / "scores.pkl").exists():
            continue
        y = np.concatenate([C.candidate_labels(allc[c]["xy"], allc[c]["score"], gts[c], CONFIG["label_radius_px"]) for c in j["lab"]])
        x_t = torch.cat([X[c] for c in j["lab"]]); z_t = np.concatenate([C.logit(allc[c]["score"]) for c in j["lab"]])
        with open(rd / "train.log", "a") as log:
            g, info = C.train(x_t, z_t, y, x_s, CONFIG, SEED, log)
        info.update(n_candidates=int(len(y)), n_positive=int(y.sum()), labelled_mitoses=j["n_mit"])
        torch.save(g.state_dict(), rd / "g.pt"); (rd / "train_info.json").write_text(json.dumps(info, indent=1))
        sc = {c: C.apply_scores(allc[c]["score"], C.residual(g, X[c])) for c in dict.fromkeys(test + j["lab"] + val_cases)}
        pickle.dump(sc, open(rd / "scores.pkl", "wb"))
        timing[f"K{j['K']}_d{j['draw']}_train_s"] = info["train_s"]
        print(f"K={j['K']} draw={j['draw']} ({j['n_mit']} mitoses, {int(y.sum())}/{len(y)} positive candidates) "
              f"{info['train_s']:.1f}s, last {info['loss'][-1]}", flush=True)

    # ---- evaluation
    b2res = json.loads((ROOT / f"docs/results/b2/{a.domain}_m0.json").read_text())["by_radius"]
    b3res = json.loads((ROOT / f"docs/results/b3/{a.domain}_m0.json").read_text())["by_radius"]
    res = {}
    for radius in RADII:
        b01 = BB.run_b0_b1(split, saved_test, saved_val, gts, radius)
        src_thr = b01["B0"]["source_val_threshold"]
        m_m0 = {c: E.match_image(*saved_test[c][:2], gts[c], radius) for c in saved_test}
        m_m0.update({c: E.match_image(*saved_val[c][:2], gts[c], radius) for c in val_cases})
        v0 = E.evaluate([m_m0[c] for c in val_cases], src_thr, radius=radius)
        rows = []
        for j in jobs:
            if j["reason"] is None:
                sc = pickle.load(open(j["dir"] / "scores.pkl", "rb"))
                mu = {c: E.match_image(allc[c]["xy"], s, gts[c], radius) for c, s in sc.items()}
                r = B2.evaluate_row(j["K"], j["draw"], j["lab"], None, mu, m_m0, test, val_cases, mu, src_thr, radius)
            else:
                r = B2.evaluate_row(j["K"], j["draw"], j["lab"], j["reason"], m_m0, m_m0, test, val_cases, m_m0, src_thr, radius)
            r["d_src_val_f1"] = r["src_val_f1"] - v0["f1"]; r["d_src_val_ap"] = r["src_val_ap"] - v0["ap"]
            rows.append(r)
        per_k = {}
        for k in split["ks"]:
            rk = [r for r in rows if r["K"] == k]
            per_k[str(k)] = {x: stat(rk, x) for x in ("a_precision", "a_recall", "a_f1", "a_threshold", "b_precision", "b_recall",
                                                       "b_f1", "ap_test", "d_src_val_f1", "d_src_val_ap", "oracle_test_f1_diagnostic")}
            per_k[str(k)]["n_updated"] = sum(r["updated"] for r in rk)
        worst = min(rows, key=lambda r: r["d_src_val_f1"])
        rr = str(int(radius))
        res[rr] = {"radius_px": radius, "B0": b01["B0"], "B1_per_K": b01["B1_per_K"],
                   "B2_per_K": b2res[rr]["B2_per_K"], "B3_per_K": b3res[rr]["B3_per_K"],
                   "B3_worst_src_f1_drift": b3res[rr]["worst_src_f1_drift"], "M_per_K": per_k, "M_rows": rows,
                   "m0_src_val": {"f1": v0["f1"], "ap": v0["ap"], "threshold": src_thr},
                   "worst_src_f1_drift": {k: worst[k] for k in ("K", "draw", "d_src_val_f1", "d_src_val_ap")},
                   "oracle_test_diagnostic_m0": b01["oracle_test_diagnostic"],
                   "test_cases": b01["test_cases"], "test_mitoses": b01["test_mitoses"]}
    timing["total_s_this_invocation"] = time.time() - t_all
    meta = {"domain": a.domain, "start_model": R.portable_path(model_path, ROOT), "config": CONFIG, "seed": SEED,
            "git_commit": commit, "split_sha256": split_sha, "lodo_split_sha256": lodo_sha, "timing_s": timing,
            "candidate_check": check, "standardiser_from": f"{len(train_cases)} source-training cases",
            "b2_source": f"docs/results/b2/{a.domain}_m0.json", "b3_source": f"docs/results/b3/{a.domain}_m0.json",
            "variant_a": "threshold re-picked on the same K labelled cases after the update (in-sample)",
            "variant_b": "M0 source-validation threshold kept"}
    out = ROOT / "docs/results/correction"; out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.domain}_m0.json").write_text(json.dumps({"meta": meta, "by_radius": res}, indent=1) + "\n")
    (out / f"{a.domain}_m0.md").write_text(markdown(a.domain, meta, res))
    print((out / f"{a.domain}_m0.md").read_text())


def markdown(domain, meta, res):
    c = meta["config"]; ck = meta["candidate_check"]
    L = [f"# Correction model M next to B0 / B1 / B2 / B3 on the {domain} case split (M0 detector)", "", "Status: preliminary. Ran before supervisor feedback; not to be extended until agreed.", "",
         f"Test set: {res['30']['test_cases']} cases, {res['30']['test_mitoses']} mitoses. Labels come only from the K pool cases of each draw.",
         "M: the M0 detector is frozen. M re-scores M0's own candidate detections with new_logit = logit(s) + g(x), where x is the "
         "1024-d box-head feature of the box plus logit(s), and g is a small MLP whose last layer starts at zero (so untrained M = M0).", "",
         "Settings fixed in advance (before any M result was seen), same for every K and draw:", "",
         f"- Candidates: {c['candidates']}. Candidate set checked against the saved M0 detections on {ck['cases_checked']} cases: "
         f"{len(ck['cases_differing_from_saved_m0_dets'])} differ. Candidates: {ck['n_candidates']}.",
         f"- Features: {c['features']}.", f"- g: {c['g']}.",
         f"- Training labels: one-to-one match to ground truth at {c['label_radius_px']:.0f} px (evaluator rule), for both reported radii.",
         f"- Loss: {c['loss']}, lambda = {c['lam']}, source batch {c['src_batch']} candidates per step.",
         f"- Anchor cases: {c['anchor_cases']}.",
         f"- Optimiser: {c['optimizer']}, lr {c['lr']}, weight decay {c['weight_decay']}, {c['steps']} steps, seed {meta['seed']}, {c['device']}.",
         "- K = 1 and zero-mitosis label sets are not trained (M = M0, so these rows equal B1 / B0).",
         "- Variant a: threshold re-picked on the same K cases after the update (in-sample). Variant b: M0 source-validation threshold.", "",
         "Caveats: one training seed per (K, draw); 5 draws; sd is over draws (ddof=1); no confidence intervals. "
         "Oracle (test-tuned) thresholds are diagnostic only. B2/B3 numbers are read from their own result files.", ""]
    g = lambda d, n: f"{d[n]['mean']:.3f} ± {d[n]['sd']:.3f}"
    for r in ("30", "25"):
        x = res[r]; b0 = x["B0"]
        L += [f"## Radius {r} px" + (" (primary)" if r == "30" else ""), "",
              "F1 on the 30 test cases (mean ± sd over 5 draws):", "",
              "| K | B0 | B1 | B2a | B2b | B3a | B3b | Ma | Mb |", "|---|---|---|---|---|---|---|---|---|"]
        for k in x["M_per_K"]:
            L.append(f"| {k} | {b0['f1']:.3f} | {g(x['B1_per_K'][k], 'f1')} | {g(x['B2_per_K'][k], 'a_f1')} | {g(x['B2_per_K'][k], 'b_f1')} | "
                     f"{g(x['B3_per_K'][k], 'a_f1')} | {g(x['B3_per_K'][k], 'b_f1')} | {g(x['M_per_K'][k], 'a_f1')} | {g(x['M_per_K'][k], 'b_f1')} |")
        L += ["", "M detail:", "", "| Variant | K | P | R | F1 | Threshold | AP (test) | Updated draws |", "|---|---|---|---|---|---|---|---|"]
        for v in ("a", "b"):
            for k, q in x["M_per_K"].items():
                L.append(f"| M{v} | {k} | {g(q, v+'_precision')} | {g(q, v+'_recall')} | {g(q, v+'_f1')} | "
                         f"{g(q, 'a_threshold') if v == 'a' else format(b0['source_val_threshold'], '.3f')} | {g(q, 'ap_test')} | {q['n_updated']}/5 |")
        L += ["", "AP on the test cases (mean ± sd over draws):", "", "| K | M0 (B0, B1) | B2 | B3 | M |", "|---|---|---|---|---|"]
        for k, q in x["M_per_K"].items():
            L.append(f"| {k} | {b0['ap']:.3f} | {g(x['B2_per_K'][k], 'ap_test')} | {g(x['B3_per_K'][k], 'ap_test')} | {g(q, 'ap_test')} |")
        L += ["", f"Diagnostic only, not a result: oracle threshold on the test cases gives M0 F1 {x['oracle_test_diagnostic_m0']['f1']:.3f}; M " +
              ", ".join(f"K={k} {g(q, 'oracle_test_f1_diagnostic')}" for k, q in x["M_per_K"].items()) + ".", "",
              f"Source drift: M0 on the 45 source-validation cases has F1 {x['m0_src_val']['f1']:.3f} and AP {x['m0_src_val']['ap']:.3f} "
              f"at threshold {x['m0_src_val']['threshold']:.3f}. M is applied to these cases too. Change after the update (mean ± sd over draws):", "",
              "| K | B2 dF1 | B2 dAP | B3 dF1 | B3 dAP | M dF1 | M dAP |", "|---|---|---|---|---|---|---|"]
        for k, q in x["M_per_K"].items():
            p2, p3 = x["B2_per_K"][k], x["B3_per_K"][k]
            f = lambda d, n: f"{d[n]['mean']:+.3f} ± {d[n]['sd']:.3f}"
            L.append(f"| {k} | {f(p2, 'd_src_val_f1')} | {f(p2, 'd_src_val_ap')} | {f(p3, 'd_src_val_f1')} | {f(p3, 'd_src_val_ap')} | "
                     f"{f(q, 'd_src_val_f1')} | {f(q, 'd_src_val_ap')} |")
        w = x["worst_src_f1_drift"]; w3 = x["B3_worst_src_f1_drift"]
        L += ["", f"Worst single source F1 drift: M K={w['K']} draw {w['draw']}, dF1 {w['d_src_val_f1']:+.3f}, dAP {w['d_src_val_ap']:+.3f}; "
              f"B3 K={w3['K']} draw {w3['draw']}, dF1 {w3['d_src_val_f1']:+.3f}.", "",
              "Per draw (M):", "", "| K | Draw | Lab. mitoses | Updated | Thr a | F1 a | F1 b | AP | Oracle F1 (diag.) | dF1 src | dAP src | Note |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for q in sorted(x["M_rows"], key=lambda t: (t["K"], t["draw"])):
            note = "fallback_no_mitoses" if q["fallback_no_mitoses"] else (q["skip_reason"] or "")
            L.append(f"| {q['K']} | {q['draw']} | {q['labelled_mitoses']} | {'yes' if q['updated'] else 'no'} | {q['a_threshold']:.3f} | {q['a_f1']:.3f} | "
                     f"{q['b_f1']:.3f} | {q['ap_test']:.3f} | {q['oracle_test_f1_diagnostic']:.3f} | {q['d_src_val_f1']:+.3f} | {q['d_src_val_ap']:+.3f} | {note} |")
        L.append("")
    L.append(f"Timing (s): {json.dumps({k: round(v) for k, v in meta['timing_s'].items()})}. git commit {meta['git_commit'][:7]}.")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
