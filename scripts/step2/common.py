"""Shared setup for the step 2 scripts (paths, split checks, jobs). Run every script from the repository root."""
from __future__ import annotations

import argparse, json, pickle, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from midog_thesis import b0_b1 as BB, det_eval as E, runs as R, step2_labels as L  # noqa: E402

RADIUS = 30.0          # primary radius of the pilot; also the label radius of M
SEED = 0               # training seed of the original pilot runs (the split seed is 42)


def base_args(desc: str, modes: bool = True) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--domain", default="neuroendocrine_tumor")
    ap.add_argument("--out-root", default=str(ROOT / "results_step2"), help="all step 2 outputs go here (new folder)")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--smoke", action="store_true",
                    help="synthetic-data smoke test only: relaxes the pilot split/threshold identity checks "
                         "(the test-case leak guards are never relaxed) and uses a tiny schedule")
    if modes:
        ap.add_argument("--mode", choices=L.MODES, required=True, help="fair = shared human labels, control = no target labels")
    return ap


def setup(a) -> dict:
    split_path = ROOT / f"data/splits/target_{a.domain.split('_')[0]}_case_split.json"
    split = json.loads(split_path.read_text()); split_sha = R.file_sha256(split_path)
    L.check_split(split, split_sha, strict=not a.smoke)
    m0_dir = ROOT / f"outputs/m0/{a.domain}"; model_path = m0_dir / "model.pt"
    saved_test = pickle.load(open(m0_dir / "test_dets.pkl", "rb")); saved_val = pickle.load(open(m0_dir / "val_dets.pkl", "rb"))
    test, pool, val = list(split["test"]), list(split["pool"]), list(saved_val)
    assert not set(val) & set(test + pool), "source-validation cases overlap the target split"
    out_root = Path(a.out_root).resolve()
    assert out_root != (ROOT / "outputs").resolve() and out_root != (ROOT / "docs").resolve(), "step 2 must not write into outputs/ or docs/"
    return dict(split=split, split_path=split_path, split_sha=split_sha, m0_dir=m0_dir, model_path=model_path,
                saved_test=saved_test, saved_val=saved_val, test=test, pool=pool, val=val, out_root=out_root,
                commit=R.git_commit(ROOT))


def source_threshold(saved_val: dict, gts: dict, strict: bool) -> float:
    """B0 rule: F1-best threshold on the pooled source-validation cases at 30 px. Must equal the fixed 0.735."""
    vs, vtp, vn = E.pool([E.match_image(saved_val[c][0], saved_val[c][1], gts[c], RADIUS) for c in saved_val])
    thr = E.best_f1_threshold(vs, vtp, vn)
    L.check_threshold(thr, strict)
    return float(thr)


def jobs(ctx: dict, mode: str) -> list[dict]:
    """One job per (K, draw), read from the manifests of `mode`. Skip rule taken from the manifest."""
    out = []
    for d in ctx["split"]["draw_subsets"]:
        for k in ctx["split"]["ks"]:
            m = L.load_manifest(ctx["out_root"], mode, k, d["draw"], ctx["test"])
            assert m["cases"] == list(d["budgets"][str(k)]), "manifest cases differ from the split budget"
            out.append({"K": k, "draw": d["draw"], "lab": m["cases"], "manifest": m, "reason": m["skip_reason"],
                        "n_mit": m["n_mitosis"], "n_imp": m["n_imposter"]})
    return out


def assert_no_test(cases, ctx, what: str) -> None:
    bad = set(cases) & set(ctx["test"])
    if bad:
        raise L.LeakError(f"{what} would use test cases {sorted(bad)}")


def import_script(name: str):
    """Import an original script (scripts/<name>.py) as a module, to reuse its fixed settings and helpers unchanged."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod
