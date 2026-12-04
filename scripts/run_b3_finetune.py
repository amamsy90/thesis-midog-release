"""B3: full fine-tuning of the M0 neuroendocrine-fold detector on the K labelled target cases of each draw.

  .venv/bin/python scripts/run_b3_finetune.py

Each trained (K, draw): outputs/b3/<domain>/m0_ft_K<K>_d<draw>_seed0/{run_manifest.json,model.pt,train.log,train_info.json,dets.pkl}
Inference per model on the 30 test cases, its labelled cases and the 45 source-validation cases (detection.detect_roi,
same as M0). Results: docs/results/b3/<domain>_m0.{json,md}, with B0/B1 (recomputed) and B2 (read from docs/results/b2).
"""
from __future__ import annotations

import argparse, json, pickle, sys, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from midog_thesis import b0_b1 as BB, b2 as B2, b3 as B3, det_eval as E, detection as D, runs as R  # noqa: E402

# Fixed before any B3 result was seen; same for every K and draw.
# M0: lr 0.01, 8000 iterations, 300 warmup, batch 8. B3: 10x lower lr, 500 iterations (4000 crops), 50 warmup.
SCHEDULE = {"iters": 500, "bs": 8, "lr": 1e-3, "warmup": 50, "momentum": 0.9, "weight_decay": 1e-4, "clip": 10.0,
            "cosine_to_zero": True, "p_mf": 0.5, "p_hn": 0.25, "crop": D.CROP, "workers": 8,
            "trainable": "all parameters", "loss": "all M0 losses (RPN objectness + box, ROI classifier + box)",
            "bn": "model.train(): every BatchNorm in training mode, as in M0 training", "amp": "bf16 autocast",
            "start": "outputs/m0/<domain>/model.pt"}
SEED = 0
RADII = (30.0, 25.0)


def stat(rows, key):
    v = np.array([r[key] for r in rows], float)
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0}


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
    jobs = []
    for d in split["draw_subsets"]:
        for k in split["ks"]:
            lab = list(d["budgets"][str(k)]); n = int(sum(len(gts[c]) for c in lab))
            jobs.append({"K": k, "draw": d["draw"], "lab": lab, "n_mit": n, "reason": B2.skip_reason(k, n)})
    timing = {}
    for j in [j for j in jobs if j["reason"] is None]:
        settings = {"experiment": "b3_full_ft", "domain": a.domain, "K": j["K"], "draw": j["draw"], "labelled_cases": j["lab"],
                    "seed": SEED, "schedule": SCHEDULE, "split_sha256": split_sha, "start_model_sha256": model_sha}
        rd = R.run_directory(ROOT / "outputs", "b3", a.domain, f"m0_ft_K{j['K']}_d{j['draw']}", SEED); j["dir"] = rd
        R.prepare_run(rd, {"fingerprint": R.fingerprint(settings), "settings": settings, "git_commit": commit,
                           "split_file": R.portable_path(split_path, ROOT), "start_model": R.portable_path(model_path, ROOT),
                           "match_radii_px": list(RADII), "primary_radius_px": 30.0})
        if (rd / "model.pt").exists():
            m = D.build_model(pretrained=False).cuda(); m.load_state_dict(torch.load(rd / "model.pt", map_location="cuda")); m.eval()
        else:
            m = D.build_model(pretrained=False).cuda(); m.load_state_dict(torch.load(model_path, map_location="cuda"))
            with open(rd / "train.log", "a") as log:
                info = B3.train_full(m, ann, j["lab"], SCHEDULE, SEED, log)
            torch.save(m.state_dict(), rd / "model.pt"); (rd / "train_info.json").write_text(json.dumps(info, indent=1))
            timing[f"K{j['K']}_d{j['draw']}_train_s"] = info["train_s"]
        p = rd / "dets.pkl"; dets = pickle.load(open(p, "rb")) if p.exists() else {}
        need = [c for c in dict.fromkeys(test + j["lab"] + val_cases) if c not in dets]
        t0 = time.time()
        for i, c in enumerate(need):
            dets[c] = D.detect_roi(m, c)
            if (i + 1) % 25 == 0: pickle.dump(dets, open(p, "wb"))
        pickle.dump(dets, open(p, "wb"))
        if need: timing[f"K{j['K']}_d{j['draw']}_infer_s"] = time.time() - t0
        print(f"K={j['K']} draw={j['draw']} ({j['n_mit']} mitoses) done, {time.time()-t_all:.0f}s elapsed", flush=True)
        del m; torch.cuda.empty_cache()

    b2res = json.loads((ROOT / f"docs/results/b2/{a.domain}_m0.json").read_text())["by_radius"]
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
                dets = pickle.load(open(j["dir"] / "dets.pkl", "rb"))
                mu = {c: E.match_image(*dets[c][:2], gts[c], radius) for c in dets}
                r = B2.evaluate_row(j["K"], j["draw"], j["lab"], None, mu, m_m0, test, val_cases, mu, src_thr, radius)
            else:
                r = B2.evaluate_row(j["K"], j["draw"], j["lab"], j["reason"], m_m0, m_m0, test, val_cases, m_m0, src_thr, radius)
            r["d_src_val_f1"] = r["src_val_f1"] - v0["f1"]; r["d_src_val_ap"] = r["src_val_ap"] - v0["ap"]
            rows.append(r)
        per_k = {}
        for k in split["ks"]:
            rk = [r for r in rows if r["K"] == k]
            per_k[str(k)] = {x: stat(rk, x) for x in ("a_precision", "a_recall", "a_f1", "a_threshold", "b_precision", "b_recall",
                                                       "b_f1", "ap_test", "d_src_val_f1", "d_src_val_ap")}
            per_k[str(k)]["n_updated"] = sum(r["updated"] for r in rk)
        worst = min(rows, key=lambda r: r["d_src_val_f1"])
        res[str(int(radius))] = {"radius_px": radius, "B0": b01["B0"], "B1_per_K": b01["B1_per_K"],
                                 "B2_per_K": b2res[str(int(radius))]["B2_per_K"], "B3_per_K": per_k, "B3_rows": rows,
                                 "m0_src_val": {"f1": v0["f1"], "ap": v0["ap"], "threshold": src_thr},
                                 "worst_src_f1_drift": {k: worst[k] for k in ("K", "draw", "d_src_val_f1", "d_src_val_ap")},
                                 "oracle_test_diagnostic_m0": b01["oracle_test_diagnostic"],
                                 "test_cases": b01["test_cases"], "test_mitoses": b01["test_mitoses"]}
    timing["total_s_this_invocation"] = time.time() - t_all
    meta = {"domain": a.domain, "start_model": R.portable_path(model_path, ROOT), "schedule": SCHEDULE, "seed": SEED,
            "git_commit": commit, "split_sha256": split_sha, "timing_s": timing,
            "b2_source": f"docs/results/b2/{a.domain}_m0.json",
            "variant_a": "threshold re-picked on the same K labelled cases after the update (in-sample)",
            "variant_b": "M0 source-validation threshold kept"}
    out = ROOT / "docs/results/b3"; out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.domain}_m0.json").write_text(json.dumps({"meta": meta, "by_radius": res}, indent=1) + "\n")
    (out / f"{a.domain}_m0.md").write_text(markdown(a.domain, meta, res))
    print((out / f"{a.domain}_m0.md").read_text())


def markdown(domain, meta, res):
    s = meta["schedule"]
    L = [f"# B0 / B1 / B2 / B3 on the {domain} case split (M0 detector)", "", "Status: preliminary. Ran before supervisor feedback; not to be extended until agreed.", "",
         f"Test set: {res['30']['test_cases']} cases, {res['30']['test_mitoses']} mitoses. Labels come only from the K pool cases of each draw.",
         "B2 = classification layer only (from docs/results/b2). B3 = full fine-tuning of every layer from M0.",
         f"B3 schedule, fixed before any result: {s['iters']} iterations, batch {s['bs']}, SGD lr {s['lr']} (momentum {s['momentum']}, wd {s['weight_decay']}), "
         f"{s['warmup']} warmup then cosine to 0, clip {s['clip']}, all M0 losses, BatchNorm in training mode as in M0, seed {meta['seed']}.",
         "K = 1 is never trained (threshold only), and zero-mitosis label sets are not trained (fallback_no_mitoses).",
         "Variant a: threshold re-picked on the same K cases after the update (in-sample). Variant b: M0 source-validation threshold.", ""]
    for r in ("30", "25"):
        x = res[r]; b0 = x["B0"]
        g = lambda d, n: f"{d[n]['mean']:.3f} ± {d[n]['sd']:.3f}"
        L += [f"## Radius {r} px" + (" (primary)" if r == "30" else ""), "",
              "F1 on the 30 test cases (mean ± sd over 5 draws):", "",
              "| K | B0 | B1 | B2a | B2b | B3a | B3b |", "|---|---|---|---|---|---|---|"]
        for k in x["B3_per_K"]:
            L.append(f"| {k} | {b0['f1']:.3f} | {g(x['B1_per_K'][k], 'f1')} | {g(x['B2_per_K'][k], 'a_f1')} | {g(x['B2_per_K'][k], 'b_f1')} | "
                     f"{g(x['B3_per_K'][k], 'a_f1')} | {g(x['B3_per_K'][k], 'b_f1')} |")
        L += ["", "B3 detail:", "", "| Variant | K | P | R | F1 | Threshold | AP (test) | Updated draws |", "|---|---|---|---|---|---|---|---|"]
        for v in ("a", "b"):
            for k, q in x["B3_per_K"].items():
                L.append(f"| B3{v} | {k} | {g(q, v+'_precision')} | {g(q, v+'_recall')} | {g(q, v+'_f1')} | "
                         f"{g(q, 'a_threshold') if v == 'a' else format(b0['source_val_threshold'], '.3f')} | {g(q, 'ap_test')} | {q['n_updated']}/5 |")
        L += ["", f"AP on the test cases: M0 (B0, B1) {b0['ap']:.3f}; B2 " +
              ", ".join(f"K={k} {g(q, 'ap_test')}" for k, q in x["B2_per_K"].items()) + "; B3 " +
              ", ".join(f"K={k} {g(q, 'ap_test')}" for k, q in x["B3_per_K"].items()) + ".", "",
              f"Diagnostic only, not a result: oracle threshold on the test cases gives M0 F1 {x['oracle_test_diagnostic_m0']['f1']:.3f}.", "",
              f"Source drift: M0 on the 45 source-validation cases has F1 {x['m0_src_val']['f1']:.3f} and AP {x['m0_src_val']['ap']:.3f} "
              f"at threshold {x['m0_src_val']['threshold']:.3f}. Change after the update (mean ± sd over draws):", "",
              "| K | B2 dF1 | B2 dAP | B3 dF1 | B3 dAP |", "|---|---|---|---|---|"]
        for k, q in x["B3_per_K"].items():
            p2 = x["B2_per_K"][k]
            L.append(f"| {k} | {p2['d_src_val_f1']['mean']:+.3f} ± {p2['d_src_val_f1']['sd']:.3f} | {p2['d_src_val_ap']['mean']:+.3f} ± {p2['d_src_val_ap']['sd']:.3f} | "
                     f"{q['d_src_val_f1']['mean']:+.3f} ± {q['d_src_val_f1']['sd']:.3f} | {q['d_src_val_ap']['mean']:+.3f} ± {q['d_src_val_ap']['sd']:.3f} |")
        w = x["worst_src_f1_drift"]
        L += ["", f"Worst single B3 source F1 drift: K={w['K']} draw {w['draw']}, dF1 {w['d_src_val_f1']:+.3f}, dAP {w['d_src_val_ap']:+.3f}.", "",
              "Per draw (B3):", "", "| K | Draw | Lab. mitoses | Updated | Thr a | F1 a | F1 b | AP | Oracle F1 (diag.) | dF1 src | dAP src | Note |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for q in sorted(x["B3_rows"], key=lambda t: (t["K"], t["draw"])):
            note = "fallback_no_mitoses" if q["fallback_no_mitoses"] else (q["skip_reason"] or "")
            L.append(f"| {q['K']} | {q['draw']} | {q['labelled_mitoses']} | {'yes' if q['updated'] else 'no'} | {q['a_threshold']:.3f} | {q['a_f1']:.3f} | "
                     f"{q['b_f1']:.3f} | {q['ap_test']:.3f} | {q['oracle_test_f1_diagnostic']:.3f} | {q['d_src_val_f1']:+.3f} | {q['d_src_val_ap']:+.3f} | {note} |")
        L.append("")
    L.append(f"Timing (s): {json.dumps({k: round(v) for k, v in meta['timing_s'].items()})}. sd with ddof=1.")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
