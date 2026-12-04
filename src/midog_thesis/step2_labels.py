"""Step 2 (fair re-run of the neuroendocrine pilot): one shared label set for B2, B3 and M.

For every (mode, K, draw) one manifest file lists the labelled cases and, per case, the mitosis boxes and the
imposter boxes that every method may use. B2, B3 and M all read the same file, so they get exactly the same labels.

Modes
  fair     Human MIDOG++ labels of the K pool cases: every mitosis box (COCO category 1) and every imposter /
           hard-negative box (category 2). This is what the split file already allows ("all mitosis and imposter
           labels inside a budget case are available").
  control  No human target label. The same K cases, but the "mitosis" boxes are M0's own detections with score at or
           above the fixed source threshold (0.735), as 50 x 50 px boxes centred on the detection (every MIDOG++ box
           is 50 x 50 px), and there are no imposter boxes. The labels therefore carry no information beyond M0.
           The skip rule (K = 1, zero-mitosis draws) is copied from the fair manifest, so fair and control train
           exactly the same (K, draw) rows and can be paired.

Guards: every manifest is checked against the test list of the split; no test case may appear anywhere in it.
Pure functions only (no torch), so the builder runs on CPU.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

MODES = ("fair", "control")
# Fixed protocol values of the pilot (checked, never tuned here).
SPLIT_SHA256 = "1b587b7c8f60ed417bb1f8cdebe2a46d1e7c07be9f09036678afd5c233ea0c2b"
SPLIT_SEED = 42
N_TEST, N_POOL, TEST_MITOSES, POOL_MITOSES = 30, 25, 308, 331
SOURCE_THRESHOLD = 0.7352259755134583   # B0 source-validation threshold at 30 px (docs/results/b0_b1), reported as 0.735
THRESHOLD_TOL = 1e-6
PSEUDO_BOX_PX = 50.0                    # every MIDOG++ mitosis and imposter box is 50 x 50 px
CONTROL_RULE = ("control: no human target label; mitosis = M0 detection with score >= source threshold "
                "(50 px box centred on it), imposters = none; skip rule copied from the fair manifest")


class LeakError(AssertionError):
    """A test case reached a manifest or a training set."""


def skip_reason(k: int, n_labelled_mitoses: int):
    """Same rule as midog_thesis.b2.skip_reason (copied so this module needs no torch)."""
    if k <= 1:
        return "k1_threshold_only"
    if n_labelled_mitoses == 0:
        return "no_mitoses"
    return None


def check_split(split: dict, split_sha: str, strict: bool = True) -> None:
    """The pilot split must be the seed-42 split used before. strict=False only for synthetic smoke data
    (the test/pool overlap check is never relaxed)."""
    test, pool = set(split["test"]), set(split["pool"])
    if test & pool:
        raise LeakError(f"test and pool overlap: {sorted(test & pool)[:5]}")
    for d in split["draw_subsets"]:
        for k, cases in d["budgets"].items():
            if set(cases) & test:
                raise LeakError(f"draw {d['draw']} K={k} uses test cases {sorted(set(cases) & test)}")
            if not set(cases) <= pool:
                raise LeakError(f"draw {d['draw']} K={k} uses cases outside the pool")
    if strict:
        assert split_sha == SPLIT_SHA256, f"split file sha256 {split_sha} is not the pilot split {SPLIT_SHA256}"
        assert split["seed"] == SPLIT_SEED and len(split["test"]) == N_TEST and len(split["pool"]) == N_POOL
        assert split["totals"]["test_mitoses"] == TEST_MITOSES and split["totals"]["pool_mitoses"] == POOL_MITOSES
        assert split.get("min_mitoses_first", 0) == 0


def check_threshold(thr: float, strict: bool = True) -> None:
    if strict and abs(float(thr) - SOURCE_THRESHOLD) > THRESHOLD_TOL:
        raise AssertionError(f"source threshold {thr} is not the fixed pilot threshold {SOURCE_THRESHOLD}")


def centres(boxes) -> np.ndarray:
    b = np.asarray(boxes, float).reshape(-1, 4)
    return np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2], 1) if len(b) else np.zeros((0, 2))


def fair_labels(ann: dict, cases) -> dict:
    """Human labels: ann[c]['mf'] (category 1) and ann[c]['hn'] (category 2), xyxy px."""
    return {c: {"mitosis": np.asarray(ann[c]["mf"], float).reshape(-1, 4).tolist(),
                "imposter": np.asarray(ann[c]["hn"], float).reshape(-1, 4).tolist()} for c in cases}


def control_labels(m0_dets: dict, cases, thr: float, box_px: float = PSEUDO_BOX_PX) -> dict:
    """M0 self-labels: detections with score >= thr become 'mitosis' boxes, no imposters. m0_dets[c] = (xy, scores, ...)."""
    out, h = {}, box_px / 2
    for c in cases:
        xy = np.asarray(m0_dets[c][0], float).reshape(-1, 2); s = np.asarray(m0_dets[c][1], float)
        keep = xy[s >= thr]
        out[c] = {"mitosis": np.concatenate([keep - h, keep + h], 1).reshape(-1, 4).tolist(), "imposter": []}
    return out


def content_sha(manifest: dict) -> str:
    body = {k: manifest[k] for k in ("mode", "K", "draw", "cases", "labels", "skip_reason")}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def make_manifest(mode: str, k: int, draw: int, cases, labels: dict, skip: str | None, meta: dict) -> dict:
    assert mode in MODES
    cases = list(cases)
    assert set(labels) == set(cases), "labels must cover exactly the labelled cases"
    m = {"mode": mode, "K": int(k), "draw": int(draw), "cases": cases,
         "labels": {c: labels[c] for c in cases}, "skip_reason": skip,
         "n_mitosis": int(sum(len(labels[c]["mitosis"]) for c in cases)),
         "n_imposter": int(sum(len(labels[c]["imposter"]) for c in cases)), **meta}
    m["content_sha256"] = content_sha(m)
    return m


def guard(manifest: dict, test_cases) -> None:
    test = set(test_cases)
    bad = (set(manifest["cases"]) | set(manifest["labels"])) & test
    if bad:
        raise LeakError(f"manifest {manifest['mode']} K={manifest['K']} draw={manifest['draw']} contains test cases {sorted(bad)}")
    if manifest.get("content_sha256") != content_sha(manifest):
        raise AssertionError("manifest content does not match its content_sha256 (edited by hand?)")


def manifest_path(root: Path, mode: str, k: int, draw: int) -> Path:
    return Path(root) / "manifests" / mode / f"K{k}_d{draw}.json"


def write_manifest(root: Path, manifest: dict, test_cases) -> Path:
    """Write JSON + a flat CSV. Refuses to overwrite a different existing manifest."""
    guard(manifest, test_cases)
    p = manifest_path(root, manifest["mode"], manifest["K"], manifest["draw"]); p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        old = json.loads(p.read_text())
        if old.get("content_sha256") != manifest["content_sha256"]:
            raise FileExistsError(f"{p} exists with different labels; move it aside, nothing is overwritten")
        return p
    p.write_text(json.dumps(manifest, indent=1) + "\n")
    with open(p.with_suffix(".csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["mode", "K", "draw", "case", "label", "x1", "y1", "x2", "y2"])
        for c in manifest["cases"]:
            for lab in ("mitosis", "imposter"):
                for b in manifest["labels"][c][lab]:
                    w.writerow([manifest["mode"], manifest["K"], manifest["draw"], c, lab, *[round(float(v), 2) for v in b]])
    return p


def load_manifest(root: Path, mode: str, k: int, draw: int, test_cases) -> dict:
    m = json.loads(manifest_path(root, mode, k, draw).read_text())
    assert m["mode"] == mode and m["K"] == k and m["draw"] == draw
    guard(m, test_cases)
    return m


def ann_view(manifest: dict, ann: dict) -> dict:
    """Annotation dict for detection.CropSampler holding ONLY the manifest labels of the manifest cases.
    'mf' = manifest mitosis boxes (class 1), 'hn' = manifest imposter boxes (class 2)."""
    out = {}
    for c in manifest["cases"]:
        L = manifest["labels"][c]
        out[c] = {"domain": ann[c]["domain"], "width": ann[c]["width"], "height": ann[c]["height"],
                  "mf": np.asarray(L["mitosis"], np.float32).reshape(-1, 4),
                  "hn": np.asarray(L["imposter"], np.float32).reshape(-1, 4)}
    return out


def m_training_set(manifest: dict, cands: dict, box_feats: dict | None, radius: float, logit, match_labels):
    """Training examples for the correction model M from one manifest.

    cands[c] = {'xy','score','det'} (frozen M0 candidates). match_labels(xy, s, gt_xy, radius) -> 0/1 per candidate
    (correction.candidate_labels, the evaluator's greedy one-to-one rule).
    1) Every M0 candidate of the K cases: y = 1 if matched to a manifest mitosis, else 0 (as before).
    2) If box_feats is given (shared-label mode): one extra example per manifest box, from the frozen M0 box head on
       that box (detection.gt_box_features): mitosis boxes y = 1, imposter boxes y = 0. This is how B2 and B3 see the
       labels too (torchvision adds the target boxes to the ROI-head proposals in training), so all three methods
       get every labelled mitosis and every labelled imposter. box_feats=None gives the original (legacy) M labels.
    Returns feats (n,1024) float32, z (n,) logits, y (n,) float32, info dict."""
    F, Z, Y = [], [], []
    info = {"n_candidates": 0, "n_candidates_positive": 0, "n_candidates_on_imposter": 0,
            "n_box_mitosis": 0, "n_box_imposter": 0, "uses_box_examples": box_feats is not None}
    for c in manifest["cases"]:
        L = manifest["labels"][c]; x = cands[c]
        y = match_labels(x["xy"], x["score"], centres(L["mitosis"]), radius)
        on_imp = match_labels(x["xy"], x["score"], centres(L["imposter"]), radius)
        F.append(np.asarray(x["det"], np.float32)); Z.append(logit(x["score"])); Y.append(np.asarray(y, np.float32))
        info["n_candidates"] += len(y); info["n_candidates_positive"] += int(np.sum(y))
        info["n_candidates_on_imposter"] += int(np.sum((np.asarray(on_imp) == 1) & (np.asarray(y) == 0)))
        if box_feats is not None:
            bf = box_feats[c]
            for lab, yy in (("mitosis", 1.0), ("imposter", 0.0)):
                f, p = bf[lab]
                assert len(f) == len(L[lab]), f"box features for {c} {lab} do not match the manifest"
                if len(f):
                    F.append(np.asarray(f, np.float32)); Z.append(logit(p)); Y.append(np.full(len(f), yy, np.float32))
                info[f"n_box_{lab}"] += len(f)
    feats = np.concatenate(F) if F else np.zeros((0, 1024), np.float32)
    return feats, np.concatenate(Z).astype(np.float64), np.concatenate(Y).astype(np.float32), info
