#!/usr/bin/env python
"""M0 detector, one LODO fold: train on source-domain train cases, pick operating threshold on source-domain
val cases (full-ROI sliding window, centre-distance matching), report test metrics on the held-out domain's ROIs.

  python scripts/run_m0_fold.py --domain breast_carcinoma --iters 8000

Each configuration and seed writes to its own directory:

  outputs/m0/<domain>/<run-name>_seed<S>/{model.pt,val_dets.pkl,test_dets.pkl,metrics.json,run_manifest.json}

The run name defaults to the first 12 hex characters of a hash of the settings
that change the numbers (iters, batch size, lr, seed, worker count, case caps,
matching radius, split-file hash, crop size). A directory is resumed only when
run_manifest.json has the same fingerprint and git commit. A mismatch exits.
This script does not read the Week 3 checkpoints at outputs/m0/<domain>/model.pt.
Those stay where they are. Week 3 metrics stay in docs/results/m0_<domain>.json
and are not overwritten.
"""
from __future__ import annotations
import argparse, json, math, pickle, sys, time
from pathlib import Path
import numpy as np, torch

from midog_thesis import detection as D
from midog_thesis import det_eval as E
from midog_thesis.runs import (
    RunMismatch, file_sha256, fingerprint, git_commit, portable_path, prepare_run, run_directory,
)

ROOT = Path(__file__).resolve().parents[1]


def train(ann, cases, out, iters, bs, lr, workers, seed, log):
    model = D.build_model().cuda()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=1e-4)
    warm = 300
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(i, iters) / iters)))
    start = 0
    ck = out / "train_state.pt"
    if ck.exists():
        st = torch.load(ck, map_location="cuda"); model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"]); start = st["it"]; print(f"resumed at {start}", file=log, flush=True)
    ds = D.CropSampler(ann, cases, (iters - start) * bs, seed=seed + start)
    dl = torch.utils.data.DataLoader(ds, batch_size=bs, num_workers=workers, collate_fn=D.collate, shuffle=False,
                                     prefetch_factor=4, persistent_workers=False)
    model.train(); t0 = time.time(); run = {}
    for k, (xs, ts) in enumerate(dl, start=start + 1):
        xs = [x.cuda(non_blocking=True) for x in xs]; ts = [{a: b.cuda() for a, b in t.items()} for t in ts]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            losses = model(xs, ts)
        loss = sum(losses.values())
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 10.0); opt.step(); sched.step()
        for n, v in losses.items(): run[n] = run.get(n, 0) * 0.98 + float(v) * 0.02 if n in run else float(v)
        if k % 100 == 0:
            print(f"it {k}/{iters} loss {float(loss):.3f} " + " ".join(f"{n[5:]}={v:.3f}" for n, v in run.items()) +
                  f" lr {sched.get_last_lr()[0]:.4f} {time.time()-t0:.0f}s", file=log, flush=True)
        if k % 1000 == 0 or k == iters:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "it": k}, ck)
    torch.save(model.state_dict(), out / "model.pt")
    return model


def infer_cases(model, ann, cases, path, log, tag):
    res = pickle.load(open(path, "rb")) if path.exists() else {}
    t0 = time.time()
    for i, c in enumerate(cases):
        if c in res: continue
        xy, s, nt = D.detect_roi(model, c); res[c] = (xy, s, nt)
        if (i + 1) % 10 == 0:
            print(f"{tag} {i+1}/{len(cases)} {time.time()-t0:.0f}s", file=log, flush=True)
            pickle.dump(res, open(path, "wb"))
    pickle.dump(res, open(path, "wb"))
    return res


def per_image(ann, cases, dets, radius):
    out = []
    for c in cases:
        xy, s, _ = dets[c]; g = ann[c]["mf"]
        gt = np.stack([(g[:, 0] + g[:, 2]) / 2, (g[:, 1] + g[:, 3]) / 2], 1) if len(g) else np.zeros((0, 2))
        out.append(E.match_image(xy, s, gt, radius=radius))
    return out


def m0_settings(args, split_path: Path) -> dict:
    """Every input that changes M0 numbers. The run directory is keyed by this."""
    return {
        "experiment": "m0",
        "domain": args.domain,
        "iters": args.iters,
        "bs": args.bs,
        "lr": args.lr,
        "workers": args.workers,
        "seed": args.seed,
        "max_val_cases": args.max_val_cases,
        "max_test_cases": args.max_test_cases,
        "match_radius_px": args.match_radius,
        "crop": D.CROP,
        "split_file": portable_path(split_path, ROOT),
        "split_sha256": file_sha256(split_path),
        "tag": args.tag,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True)
    ap.add_argument("--iters", type=int, default=8000)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-val-cases", type=int, default=0, help="0 = all val cases")
    ap.add_argument("--max-test-cases", type=int, default=0, help="debug only")
    ap.add_argument("--tag", default="")
    ap.add_argument("--match-radius", type=float, default=E.RADIUS,
                    help=f"centre-distance matching radius in px (default {E.RADIUS:g}; MIDOG++ reference is {E.OFFICIAL_MIDOGPP_RADIUS:g}, not the default)")
    ap.add_argument("--split", default="", help="LODO split JSON. Default: data/splits/lodo_<domain>.json")
    ap.add_argument("--run-name", default="", help="directory name segment. Default: 12-char config hash")
    ap.add_argument("--fresh", action="store_true", help="refuse to use a directory that already has files")
    ap.add_argument("--allow-commit-mismatch", action="store_true",
                    help="resume a matching fingerprint after HEAD has moved, and record the new commit")
    a = ap.parse_args()
    split_path = Path(a.split) if a.split else ROOT / f"data/splits/lodo_{a.domain}.json"
    if not split_path.is_file():
        sys.exit(f"split file not found: {split_path}")
    settings = m0_settings(a, split_path.resolve())
    fp = fingerprint(settings)
    run_name = a.run_name or fp[:12]
    out = run_directory(ROOT / "outputs", "m0", a.domain, run_name, a.seed)
    manifest = {
        "experiment": "m0",
        "domain": a.domain,
        "seed": a.seed,
        "run_name": run_name,
        "fingerprint": fp,
        "config": settings,
        "git_commit": git_commit(ROOT),
        "split_file": settings["split_file"],
        "split_sha256": settings["split_sha256"],
        "match_radius_px": a.match_radius,
        "official_midogpp_match_radius_px": E.OFFICIAL_MIDOGPP_RADIUS,
    }
    try:
        status = prepare_run(
            out, manifest, fresh=a.fresh, allow_commit_mismatch=a.allow_commit_mismatch,
        )
    except RunMismatch as exc:
        sys.exit(f"REFUSING to start: {exc}")
    print(f"run directory ({status}): {out}", flush=True)
    log = open(out / "run.log", "a")
    print(f"status {status} fingerprint {fp} radius {a.match_radius}", file=log, flush=True)
    split = json.load(open(split_path))
    ann = D.load_annotations()
    val_cases = split["val"][: a.max_val_cases or None]
    test_cases = split["test"][: a.max_test_cases or None]
    T = {}; t0 = time.time()
    torch.manual_seed(a.seed)
    if (out / "model.pt").exists():
        model = D.build_model(pretrained=False).cuda(); model.load_state_dict(torch.load(out / "model.pt")); T["train_s"] = None
    else:
        model = train(ann, split["train"], out, a.iters, a.bs, a.lr, a.workers, a.seed, log); T["train_s"] = time.time() - t0
    model.eval(); t1 = time.time()
    val = infer_cases(model, ann, val_cases, out / "val_dets.pkl", log, "val"); T["val_infer_s"] = time.time() - t1; t1 = time.time()
    test = infer_cases(model, ann, test_cases, out / "test_dets.pkl", log, "test"); T["test_infer_s"] = time.time() - t1
    vs, vtp, vn = E.pool(per_image(ann, val_cases, val, a.match_radius))
    thr = E.best_f1_threshold(vs, vtp, vn)
    val_m = {**E.prf_at(vs, vtp, vn, thr), "ap": E.average_precision(vs, vtp, vn), "n_gt": vn,
             "n_cases": len(val_cases), "match_radius_px": float(a.match_radius)}
    pi = per_image(ann, test_cases, test, a.match_radius)
    test_m = E.evaluate(pi, thr, radius=a.match_radius); test_m["n_cases"] = len(test_cases)
    ts, ttp, tn = E.pool(pi)
    oracle = E.best_f1_threshold(ts, ttp, tn)
    test_m["oracle_f1_on_test"] = E.prf_at(ts, ttp, tn, oracle)  # diagnostic only, tuned on test
    tf = [e for e in test_m.pop("oracle_f1_on_test", {}).items()]
    test_m["oracle_f1_on_test"] = dict(tf)
    res = {"domain": a.domain, "config": settings, "val_source": val_m, "test": test_m,
           "timing_s": {**T, "total_s": time.time() - t0}, "seed": a.seed,
           "match_radius_px": float(a.match_radius),
           "official_midogpp_match_radius_px": E.OFFICIAL_MIDOGPP_RADIUS,
           "git_commit": manifest["git_commit"],
           "split_file": manifest["split_file"],
           "split_sha256": manifest["split_sha256"],
           "fingerprint": fp,
           "run_dir": str(out.relative_to(ROOT)),
           "mean_dets_per_test_roi": float(np.mean([len(test[c][1]) for c in test_cases]))}
    json.dump(res, open(out / "metrics.json", "w"), indent=1)
    print(json.dumps(res, indent=1))
    print(f"wrote {out / 'metrics.json'} (docs/results/m0_{a.domain}.json was not modified)", flush=True)


if __name__ == "__main__":
    main()
