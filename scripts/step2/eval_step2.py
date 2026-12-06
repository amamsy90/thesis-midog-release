"""Step 2 evaluation: F1 with case-bootstrap 95% intervals, and false positives per test case at 0.735 and at matched
sensitivity, for B0, B1 and B2 / B3 / M in fair and control mode. CPU only, no training, writes only results_step2/eval/.

  .venv/bin/python scripts/step2/eval_step2.py            # radius 30 px (primary)

Reuses the repository evaluation code unchanged: det_eval.match_image / pool / best_f1_threshold / average_precision
and b0_b1.pick_threshold. The interval methods are the ones used before, copied here so nothing else is needed:
  - F1 interval: week10/ci_from_per_case.py. The 30 test cases are resampled with replacement, thresholds stay fixed,
    pooled F1 per resample, mean over the draws of a (method, variant, K), 2000 resamples, numpy default_rng(0),
    percentile 2.5 / 97.5. Paired differences use the same resamples.
  - Matched sensitivity: matched_sensitivity_fp.py (v2). Reference = B0 true positives at 0.735 on the test cases;
    each method's pooled ranking is walked down until it first reaches that many true positives; FP there per case.
    Paired case bootstrap with its own default_rng(0), 2000 resamples. The matched point is set on test labels:
    it is an evaluation of the ranking, not a usable threshold.
Rules as before: variant a = threshold re-picked on the K labelled cases after the update (fallback to 0.735 when they
hold no mitosis); variant b = the fixed source threshold 0.735. K = 1 and zero-mitosis rows are not trained, so
B2 / B3 / M use the M0 detections there. Test labels are only used to count TP / FP / FN.
New in step 2: fair minus control on the same draws (paired), the test of whether the labels cause the change.
"""
from __future__ import annotations

import argparse, csv, json, pickle, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as CM  # noqa: E402
from common import BB, E, L  # noqa: E402
from midog_thesis.paths import coco_json  # noqa: E402

METHODS = ("B2", "B3", "M")


def load_gts(root: Path):
    """Mitosis centres per case from the COCO file (category 1 only), as week10_rescore.py, without torch."""
    import pandas as pd
    m = pd.read_csv(root / "data/manifest.csv"); data = json.load(open(coco_json()))  # annotation path from the project helper (root == CM.ROOT)
    by = defaultdict(list)
    for x in data["annotations"]:
        if x["category_id"] == 1:
            by[x["image_id"]].append(x["bbox"])
    gts, dom = {}, {}
    for r in m.itertuples():
        gts[r.file_name] = BB.gt_centres(np.array(by[r.image_id], np.float32).reshape(-1, 4)); dom[r.file_name] = r.domain
    return gts, dom


def counts(mc, thr):
    s, tp, n = mc; keep = s >= thr; t = int(tp[keep].sum())
    return t, int(keep.sum() - t), int(n - t)


def f1(tp, fp, n):
    return 2 * tp / np.maximum(2 * tp + fp + (n - tp), 1)


def ci(v):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [None, None]


def pooled(matched, cases):
    s = np.concatenate([matched[c][0] for c in cases]); t = np.concatenate([matched[c][1] for c in cases])
    o = np.argsort(-s, kind="stable"); return s[o], t[o]


def fp_at_tp(s, tp, target):
    """TIE FIX (1 Dec 2026): include the complete tied-score group at the matched threshold so the
    returned threshold is valid as `score >= threshold`. Without this, scores [0.9,0.8,0.8] with
    tp [0,1,0] returned FP=1, although applying 0.8 keeps all three detections and gives FP=2."""
    if target <= 0:
        return 0, float("inf")
    ctp = np.cumsum(tp); hit = np.nonzero(ctp >= target)[0]
    if len(hit) == 0:
        return None, None
    i = int(hit[0]); thr = float(s[i])
    keep = int((s >= thr).sum())          # whole tied group, not just the crossing index
    tp_keep = int(ctp[keep - 1])
    return int(keep - tp_keep), thr


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--domain", default="neuroendocrine_tumor"); ap.add_argument("--out-root", default=str(CM.ROOT / "results_step2"))
    ap.add_argument("--radius", type=float, default=30.0); ap.add_argument("--resamples", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0, help="training seed of the runs to read (not the bootstrap seed, which is 0)")
    ap.add_argument("--smoke", action="store_true"); a = ap.parse_args()
    root = CM.ROOT; out_root = Path(a.out_root).resolve()
    split_path = root / f"data/splits/target_{a.domain.split('_')[0]}_case_split.json"
    split = json.loads(split_path.read_text()); L.check_split(split, CM.R.file_sha256(split_path), strict=not a.smoke)
    test, pool = list(split["test"]), list(split["pool"]); nT = len(test)
    gts, dom = load_gts(root)
    m0 = root / f"outputs/m0/{a.domain}"
    test_d = pickle.load(open(m0 / "test_dets.pkl", "rb")); val_d = pickle.load(open(m0 / "val_dets.pkl", "rb")); val = list(val_d)
    assert not set(val) & set(test + pool)

    def match(d, cases):
        return {c: E.match_image(np.asarray(d[c][0]).reshape(-1, 2), np.asarray(d[c][1]), gts[c], a.radius) for c in cases}

    mm0 = {**match(test_d, test + pool), **match(val_d, val)}
    vs, vtp, vn = E.pool([mm0[c] for c in val]); src_thr = E.best_f1_threshold(vs, vtp, vn)
    if a.radius == 30.0:
        L.check_threshold(src_thr, strict=not a.smoke)
    # candidate positions for M (original cache read-only, else the step 2 one)
    cand = None
    for cd in (root / f"outputs/correction/{a.domain}/m0_candidates_seed0", out_root / f"correction/{a.domain}/m0_candidates_seed{a.seed}"):
        if (cd / "target.pkl").exists():
            cand = {**pickle.load(open(cd / "target.pkl", "rb")), **pickle.load(open(cd / "source_val.pkl", "rb"))}; break

    def run_dir(method, mode, k, d):
        name = {"B2": f"b2/{a.domain}/b2_{mode}", "B3": f"b3/{a.domain}/b3_{mode}", "M": f"correction/{a.domain}/m_{mode}"}[method]
        return out_root / f"{name}_K{k}_d{d}_seed{a.seed}"

    mdir = out_root / f"correction/{a.domain}"
    modes = list(L.MODES) + (["legacy"] if mdir.exists() and any(mdir.glob("m_legacy_*")) else [])
    rows, per_case, test_match = [], [], {}
    missing = []

    def record(method, variant, k, draw, lab, mm, thr, trained):
        pc = {c: counts(mm[c], thr) for c in test + val}
        tsum = [sum(pc[c][i] for c in test) for i in range(3)]; ssum = [sum(pc[c][i] for c in val) for i in range(3)]
        s, tp, n = E.pool([mm[c] for c in test])
        rows.append({"method": method, "variant": variant, "K": k, "draw": draw, "labelled_cases": lab, "trained": trained,
                     "threshold": float(thr), "test_tp": tsum[0], "test_fp": tsum[1], "test_fn": tsum[2],
                     "test_f1": float(f1(tsum[0], tsum[1], tsum[0] + tsum[2])), "test_fp_per_case": tsum[1] / nT,
                     "test_ap": E.average_precision(s, tp, n), "source_f1_at_this_threshold": float(f1(ssum[0], ssum[1], ssum[0] + ssum[2]))})
        for c in test + val:
            per_case.append([method, variant, k, draw, "test" if c in test else "source_val", dom[c], c, *pc[c], round(float(thr), 6)])
        test_match[(method, variant, k, draw)] = {c: mm[c] for c in test}

    record("B0", "-", 0, -1, [], mm0, src_thr, False)
    for d in split["draw_subsets"]:
        for k in split["ks"]:
            fair = L.load_manifest(out_root, "fair", k, d["draw"], test); lab = fair["cases"]; reason = fair["skip_reason"]
            thr1, _, _ = BB.pick_threshold(lab, mm0, src_thr); record("B1", "-", k, d["draw"], lab, mm0, thr1, False)
            for method in METHODS:
                for mode in modes:
                    if mode == "legacy" and method != "M":
                        continue
                    name = f"{method}_{mode}"
                    if reason is not None:
                        mu = mm0
                    else:
                        rd = run_dir(method, mode, k, d["draw"])
                        f = rd / ("scores.pkl" if method == "M" else "dets.pkl")
                        if not f.exists():
                            missing.append(str(f)); continue
                        if method == "M":
                            sc = pickle.load(open(f, "rb")); dd = {c: (cand[c]["xy"], sc[c]) for c in sc}
                        else:
                            dd = pickle.load(open(f, "rb"))
                        mu = match(dd, list(dict.fromkeys(test + lab + val)))
                    thr_a, _, _ = BB.pick_threshold(lab, mu, src_thr)
                    record(name, "a", k, d["draw"], lab, mu, thr_a, reason is None)
                    record(name, "b", k, d["draw"], lab, mu, src_thr, reason is None)

    out = out_root / "eval"; out.mkdir(parents=True, exist_ok=True); r = int(a.radius)
    with open(out / f"step2_per_case_r{r}.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["method", "variant", "K", "draw", "set", "domain", "case", "tp", "fp", "fn", "threshold"]); w.writerows(per_case)

    # ---- F1 bootstrap (scheme of ci_from_per_case.py)
    keys = [(x["method"], x["variant"], x["K"], x["draw"]) for x in rows]
    TP = np.array([[counts(test_match[k][c], x["threshold"])[0] for c in test] for k, x in zip(keys, rows)], float)
    FP = np.array([[counts(test_match[k][c], x["threshold"])[1] for c in test] for k, x in zip(keys, rows)], float)
    N = np.array([len(gts[c]) for c in test], float)
    point = f1(TP.sum(1), FP.sum(1), N.sum())
    rng = np.random.default_rng(0); boot = np.zeros((a.resamples, len(keys)))
    for b in range(a.resamples):
        idx = rng.integers(0, nT, nT); boot[b] = f1(TP[:, idx].sum(1), FP[:, idx].sum(1), N[idx].sum())
    i0 = keys.index(("B0", "-", 0, -1))

    # ---- matched sensitivity (scheme of matched_sensitivity_fp.py v2)
    s0, t0 = pooled(mm0, test); tp0 = int(t0[s0 >= src_thr].sum()); fp0, thr0m = fp_at_tp(s0, t0, tp0)
    mfp = {}
    for k in keys:
        s, t = pooled(test_match[k], test); fp, th = fp_at_tp(s, t, tp0); mfp[k] = (fp, th)
    rng2 = np.random.default_rng(0); idx2 = rng2.integers(0, nT, size=(a.resamples, nT))
    mkeys = sorted({(m, kk) for (m, v, kk, d) in keys if v in ("-", "b") and m != "B0"})
    mboot = {g: [] for g in mkeys}; mboot_draw = defaultdict(list)
    for b in range(a.resamples):
        cs = [test[i] for i in idx2[b]]; sb, tb = pooled(mm0, cs)
        ref_tp = int(tb[sb >= src_thr].sum()); ref_fp, _ = fp_at_tp(sb, tb, ref_tp)
        for (m, kk) in mkeys:
            diffs = {}
            for (mm_, v, k2, d) in keys:
                if mm_ == m and k2 == kk and v in ("-", "b"):
                    s, t = pooled(test_match[(mm_, v, k2, d)], cs); fp, _ = fp_at_tp(s, t, ref_tp)
                    diffs[d] = np.nan if fp is None else (fp - ref_fp) / nT
            v_ = np.array(list(diffs.values()), float)
            mboot[(m, kk)].append(np.nanmean(v_) if not np.all(np.isnan(v_)) else np.nan)
            mboot_draw[(m, kk)].append(diffs)

    summary = []
    groups = sorted({(m, v, k) for (m, v, k, d) in keys if m != "B0"}, key=lambda x: (x[0], x[1], x[2]))
    for (m, v, k) in groups:
        ii = [i for i, kk in enumerate(keys) if kk[:3] == (m, v, k)]; draws = [keys[i][3] for i in ii]
        jj = [keys.index(("B1", "-", k, d)) for d in draws]
        mb = boot[:, ii].mean(1)
        row = {"method": m, "variant": v, "K": k, "n_draws": len(ii), "n_trained": int(sum(rows[i]["trained"] for i in ii)),
               "f1_mean": float(point[ii].mean()), "f1_sd": float(np.std(point[ii], ddof=1)) if len(ii) > 1 else None,
               "f1_ci95": ci(mb), "diff_vs_B0": float(point[ii].mean() - point[i0]), "diff_vs_B0_ci95": ci(mb - boot[:, i0]),
               "diff_vs_B1_same_draws": None if m == "B1" else float(point[ii].mean() - point[jj].mean()),
               "diff_vs_B1_ci95": None if m == "B1" else ci(mb - boot[:, jj].mean(1)),
               "fp_per_case_at_threshold_mean": float(np.mean([rows[i]["test_fp_per_case"] for i in ii])),
               "threshold_mean": float(np.mean([rows[i]["threshold"] for i in ii]))}
        if m.endswith("_fair"):   # paired fair minus control on the same draws
            ctl = m.replace("_fair", "_control")
            kk_c = [keys.index((ctl, v, k, d)) if (ctl, v, k, d) in keys else None for d in draws]
            if all(x is not None for x in kk_c):
                row["diff_fair_minus_control"] = float(point[ii].mean() - point[kk_c].mean())
                row["diff_fair_minus_control_ci95"] = ci(mb - boot[:, kk_c].mean(1))
        if v in ("-", "b"):
            got = [mfp[keys[i]][0] / nT for i in ii if mfp[keys[i]][0] is not None]
            row.update(matched_fp_per_case_mean=float(np.mean(got)) if got else None,
                       matched_draws_reaching_b0_recall=len(got),
                       matched_fp_diff_vs_B0=(float(np.mean(got)) - fp0 / nT) if got else None,
                       matched_fp_diff_vs_B0_ci95=ci(mboot[(m, k)]))
            if m.endswith("_fair") and (m.replace("_fair", "_control"), k) in mboot:
                ctl = m.replace("_fair", "_control")
                pair = [np.nanmean([fb.get(d, np.nan) - cb.get(d, np.nan) for d in draws])
                        for fb, cb in zip(mboot_draw[(m, k)], mboot_draw[(ctl, k)])]
                row["matched_fp_fair_minus_control_ci95"] = ci(pair)
        summary.append(row)

    ref = {"source_threshold": src_thr, "b0_f1": float(point[i0]), "b0_f1_ci95": ci(boot[:, i0]), "b0_tp": tp0,
           "b0_fp_per_case_at_threshold": rows[i0]["test_fp_per_case"], "b0_fp_per_case_at_matched": fp0 / nT,
           "b0_matched_threshold": thr0m, "n_test_cases": nT, "n_test_mitoses": int(N.sum())}
    meta = {"radius_px": a.radius, "resamples": a.resamples, "bootstrap_seed": 0, "training_seed_read": a.seed,
            "modes": modes, "missing_run_files": missing,
            "note": "Matched operating point is set on test labels: evaluation only. Variant b uses the fixed 0.735."}
    json.dump({"meta": meta, "reference": ref, "summary": summary, "rows": rows}, open(out / f"step2_eval_r{r}.json", "w"), indent=1)
    flat = ["method", "variant", "K", "n_draws", "n_trained", "f1_mean", "f1_sd", "f1_ci95", "diff_vs_B0", "diff_vs_B0_ci95",
            "diff_vs_B1_same_draws", "diff_vs_B1_ci95", "diff_fair_minus_control", "diff_fair_minus_control_ci95",
            "fp_per_case_at_threshold_mean", "threshold_mean", "matched_fp_per_case_mean", "matched_draws_reaching_b0_recall",
            "matched_fp_diff_vs_B0", "matched_fp_diff_vs_B0_ci95", "matched_fp_fair_minus_control_ci95"]
    with open(out / f"step2_summary_r{r}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=flat, extrasaction="ignore"); w.writeheader(); w.writerows(summary)
    print("reference:", json.dumps(ref))
    if missing:
        print(f"WARNING: {len(missing)} run files missing (those rows are left out), e.g. {missing[:3]}")
    print(f"written: {out}/step2_eval_r{r}.json, step2_summary_r{r}.csv, step2_per_case_r{r}.csv")


if __name__ == "__main__":
    main()
