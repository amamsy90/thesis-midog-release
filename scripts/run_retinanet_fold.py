#!/usr/bin/env python
"""RetinaNet baseline, one LODO fold. Independent second detector next to M0 (Faster R-CNN); NOT the official MIDOG++ model.

Same splits (data/splits/lodo_<domain>.json), same sampler/augmentation (D.CropSampler), same schedule (8000 it, bs 8, SGD lr 0.01,
300 warm-up, cosine), same tiled inference (D.detect_roi) and same evaluator (det_eval, centre matching) and threshold rule
(best F1 on pooled source-validation cases) as scripts/run_m0_fold.py. Metrics are reported at 25 px and 30 px (threshold re-picked
on source validation at each radius). oracle_f1_on_test is tuned on test: DIAGNOSTIC ONLY.

Model: torchvision retinanet_resnet50_fpn_v2, COCO weights (retinanet_resnet50_fpn_v2_coco-5905b1c5.pth), all backbone layers trainable,
tile = 512 px (no resize), anchors = torchvision default halved: sizes ((16,20,25),(32,40,50),(64,80,101),(128,161,203),(256,322,406)),
ratios (0.5,1,2) -> still 9 anchors/location so the pretrained regression head and the cls trunk load unchanged. Only cls_logits is
replaced (num_classes=3 slots: 0 unused, 1 mitotic figure, 2 hard negative, as in M0; --classes 1 drops the hard-negative class).
Detector NMS 0.4, score_thresh 0.05, 100 dets/tile (as M0); cross-tile NMS 0.3 (D.detect_roi).

  python scripts/run_retinanet_fold.py --domain neuroendocrine_tumor
Real run:   outputs/retinanet/<domain>/<config>_seed<seed>/  (git-ignored)  + docs/results/retinanet/<domain>_seed<seed>.json
Debug run (--tag, --max-*-cases, --debug): outputs/retinanet_smoke/<domain>/<config>_seed<seed><tag>/ incl. metrics.json; nothing in docs/.
A folder is only reused (resume / cached model / cached detections) if the fingerprint of ALL settings, code and split matches.
"""
from __future__ import annotations
import argparse, hashlib, json, math, pickle, subprocess, sys, time
from pathlib import Path
import numpy as np, torch, torchvision
from torchvision.models.detection import RetinaNet_ResNet50_FPN_V2_Weights, retinanet_resnet50_fpn_v2
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.retinanet import RetinaNetClassificationHead

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from midog_thesis import detection as D
from midog_thesis import det_eval as E

ANCHOR_SIZES = ((16, 20, 25), (32, 40, 50), (64, 80, 101), (128, 161, 203), (256, 322, 406))
RATIOS = (0.5, 1.0, 2.0)
RADII = (25.0, 30.0)
WEIGHTS_FILE = "retinanet_resnet50_fpn_v2_coco-5905b1c5.pth"


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def build_model(num_fg=2, pretrained=True):
    w = RetinaNet_ResNet50_FPN_V2_Weights.COCO_V1 if pretrained else None
    m = retinanet_resnet50_fpn_v2(weights=w, weights_backbone=None, trainable_backbone_layers=5, min_size=D.CROP, max_size=D.CROP,
                                  score_thresh=0.05, nms_thresh=0.4, detections_per_img=100, topk_candidates=1000)
    m.anchor_generator = AnchorGenerator(sizes=ANCHOR_SIZES, aspect_ratios=(RATIOS,) * 5)
    h = m.head.classification_head
    na, nc = h.num_anchors, num_fg + 1
    conv = torch.nn.Conv2d(256, na * nc, 3, padding=1)
    torch.nn.init.normal_(conv.weight, std=0.01); torch.nn.init.constant_(conv.bias, -math.log((1 - 0.01) / 0.01))
    h.cls_logits = conv; h.num_classes = nc
    return m


def make_loader_targets(ts, num_fg):
    if num_fg == 2:
        return ts
    out = []
    for t in ts:
        k = t["labels"] == 1
        out.append({"boxes": t["boxes"][k], "labels": t["labels"][k]})
    return out


def train(ann, cases, out, a, log):
    torch.manual_seed(a.seed)
    model = build_model(a.classes).cuda()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=a.lr, momentum=0.9, weight_decay=1e-4)
    iters, warm = a.iters, 300
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(i, iters) / iters)))
    start, ck = 0, out / "train_state.pt"
    if ck.exists():  # same fingerprint (checked by caller) -> safe to resume
        st = torch.load(ck, map_location="cuda"); model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"]); start = st["it"]; print(f"resumed at {start}", file=log, flush=True)
    ds = D.CropSampler(ann, cases, (iters - start) * a.bs, seed=a.seed + start)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.bs, num_workers=a.workers, collate_fn=D.collate, shuffle=False,
                                     prefetch_factor=4, persistent_workers=False)
    model.train(); t0 = time.time(); run = {}
    for k, (xs, ts) in enumerate(dl, start=start + 1):
        xs = [x.cuda(non_blocking=True) for x in xs]
        ts = [{n: v.cuda() for n, v in t.items()} for t in make_loader_targets(ts, a.classes)]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            losses = model(xs, ts)
        loss = sum(losses.values())
        if not torch.isfinite(loss):
            print(f"NON-FINITE LOSS at it {k}: {losses}", file=log, flush=True); raise SystemExit(f"non-finite loss at it {k}")
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 10.0); opt.step(); sched.step()
        for n, v in losses.items(): run[n] = run.get(n, 0) * 0.98 + float(v.detach()) * 0.02 if n in run else float(v.detach())
        if k % a.log_every == 0 or k == iters:
            print(f"it {k}/{iters} loss {float(loss):.3f} " + " ".join(f"{n}={v:.3f}" for n, v in run.items()) +
                  f" lr {sched.get_last_lr()[0]:.4f} {time.time()-t0:.0f}s gpu_mem {torch.cuda.max_memory_allocated()/2**30:.1f}GiB",
                  file=log, flush=True)
        if k % 1000 == 0 or k == iters:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "it": k}, ck)
    torch.save(model.state_dict(), out / "model.pt")
    return model


def infer_cases(model, cases, path, log, tag):
    res = pickle.load(open(path, "rb")) if path.exists() else {}
    t0 = time.time()
    for i, c in enumerate(cases):
        if c in res: continue
        res[c] = D.detect_roi(model, c)
        if (i + 1) % 10 == 0:
            print(f"{tag} {i+1}/{len(cases)} {time.time()-t0:.0f}s", file=log, flush=True); pickle.dump(res, open(path, "wb"))
    pickle.dump(res, open(path, "wb"))
    return res


def per_image(ann, cases, dets, radius):
    out = []
    for c in cases:
        xy, s, _ = dets[c]; g = ann[c]["mf"]
        gt = np.stack([(g[:, 0] + g[:, 2]) / 2, (g[:, 1] + g[:, 3]) / 2], 1) if len(g) else np.zeros((0, 2))
        out.append(E.match_image(xy, s, gt, radius=radius))
    return out


def metrics_at(ann, val_cases, test_cases, val, test, radius):
    vs, vtp, vn = E.pool(per_image(ann, val_cases, val, radius))
    thr = E.best_f1_threshold(vs, vtp, vn)   # threshold from SOURCE validation only
    val_m = {**E.prf_at(vs, vtp, vn, thr), "ap": E.average_precision(vs, vtp, vn), "n_gt": vn, "n_cases": len(val_cases)}
    pi = per_image(ann, test_cases, test, radius)
    test_m = E.evaluate(pi, thr); test_m["n_cases"] = len(test_cases)
    ts, ttp, tn = E.pool(pi)
    test_m["oracle_f1_on_test"] = E.prf_at(ts, ttp, tn, E.best_f1_threshold(ts, ttp, tn))
    test_m["oracle_f1_on_test"]["DIAGNOSTIC_ONLY_tuned_on_test"] = True
    return {"radius_px": radius, "val_source": val_m, "test": test_m}


def git_info():
    def g(*c):
        return subprocess.run(["git", "-C", str(ROOT), *c], capture_output=True, text=True).stdout.strip()
    return {"commit": g("rev-parse", "HEAD"), "dirty_tracked_files": g("status", "--porcelain", "--untracked-files=no").splitlines()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True)
    ap.add_argument("--iters", type=int, default=8000)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--classes", type=int, default=2, choices=[1, 2], help="foreground classes: 2 = mitotic + hard negative (as M0), 1 = mitotic only")
    ap.add_argument("--config-name", default="retinanet")
    ap.add_argument("--max-val-cases", type=int, default=0, help="0 = all; debug only")
    ap.add_argument("--max-test-cases", type=int, default=0, help="0 = all; debug only")
    ap.add_argument("--tag", default="", help="non-empty -> debug run in outputs/retinanet_smoke")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--log-every", type=int, default=100)
    a = ap.parse_args()
    debug = bool(a.tag or a.debug or a.max_val_cases or a.max_test_cases)
    run_name = f"{a.config_name}_seed{a.seed}{a.tag}"
    out = ROOT / ("outputs/retinanet_smoke" if debug else "outputs/retinanet") / a.domain / run_name
    split_path = ROOT / f"data/splits/lodo_{a.domain}.json"
    split = json.load(open(split_path))
    wpath = Path.home() / ".cache/torch/hub/checkpoints" / WEIGHTS_FILE
    settings = {"domain": a.domain, "iters": a.iters, "bs": a.bs, "lr": a.lr, "seed": a.seed, "classes": a.classes, "config_name": a.config_name,
                "max_val_cases": a.max_val_cases, "max_test_cases": a.max_test_cases, "tag": a.tag, "debug": debug,
                "anchor_sizes": ANCHOR_SIZES, "aspect_ratios": RATIOS, "detector_nms": 0.4, "score_thresh": 0.05, "dets_per_img": 100,
                "tile": D.CROP, "tile_stride": 448, "cross_tile_nms": 0.3, "warmup": 300, "wd": 1e-4, "momentum": 0.9, "clip": 10.0,
                "amp": "bfloat16", "radii_px": RADII, "weights": WEIGHTS_FILE, "weights_sha256": sha256(wpath) if wpath.exists() else None,
                "split_file": str(split_path.relative_to(ROOT)), "split_sha256": sha256(split_path),
                "manifest_sha256": sha256(ROOT / "data/manifest.csv"),
                "code_sha256": {p: sha256(ROOT / p) for p in ("scripts/run_retinanet_fold.py", "src/midog_thesis/detection.py", "src/midog_thesis/det_eval.py")},
                "torch": torch.__version__, "torchvision": torchvision.__version__}
    fp = hashlib.sha256(json.dumps(settings, sort_keys=True, default=str).encode()).hexdigest()
    mf = out / "run_manifest.json"
    if out.exists() and any(out.iterdir()):
        old = json.load(open(mf)) if mf.exists() else None
        if old is None or old["fingerprint"] != fp:
            raise SystemExit(f"REFUSING to reuse {out}: fingerprint differs or no run_manifest.json (old={old and old['fingerprint'][:12]}, new={fp[:12]}). "
                             f"Use another --config-name/--tag/--seed or move the folder.")
        print(f"fingerprint {fp[:12]} matches existing folder: resuming / reusing cached artifacts", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    if not mf.exists():
        json.dump({"fingerprint": fp, "settings": settings, "git": git_info(), "created": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
                   "matcher": "det_eval.match_image, centre distance, greedy by score", "matcher_radius_px": list(RADII)}, open(mf, "w"), indent=1)
    log = open(out / "run.log", "a")
    ann = D.load_annotations()
    val_cases = split["val"][: a.max_val_cases or None]; test_cases = split["test"][: a.max_test_cases or None]
    T = {}; t0 = time.time(); torch.manual_seed(a.seed)
    if (out / "model.pt").exists():
        model = build_model(a.classes, pretrained=False).cuda(); model.load_state_dict(torch.load(out / "model.pt")); T["train_s"] = None
    else:
        model = train(ann, split["train"], out, a, log); T["train_s"] = time.time() - t0
    model.eval(); t1 = time.time()
    val = infer_cases(model, val_cases, out / "val_dets.pkl", log, "val"); T["val_infer_s"] = time.time() - t1; t1 = time.time()
    test = infer_cases(model, test_cases, out / "test_dets.pkl", log, "test"); T["test_infer_s"] = time.time() - t1
    by_r = {f"radius_{int(r)}": metrics_at(ann, val_cases, test_cases, val, test, r) for r in RADII}
    res = {"domain": a.domain, "detector": "torchvision retinanet_resnet50_fpn_v2 (own training, not the official MIDOG++ model)",
           "DEBUG_RUN": debug, "config": settings, "fingerprint": fp, "git": git_info(),
           "val_source": by_r["radius_25"]["val_source"], "test": by_r["radius_25"]["test"],  # same structure as m0_<domain>.json (25 px)
           "by_radius": by_r, "timing_s": {**T, "total_s": time.time() - t0}, "seed": a.seed,
           "mean_dets_per_test_roi": float(np.mean([len(test[c][1]) for c in test_cases])),
           "peak_gpu_mem_gib": torch.cuda.max_memory_allocated() / 2**30}
    if debug:
        dst = out / "metrics.json"
    else:
        dst = ROOT / "docs/results/retinanet" / f"{a.domain}_seed{a.seed}.json"; dst.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(dst, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("domain", "DEBUG_RUN", "val_source", "test", "timing_s", "peak_gpu_mem_gib")}, indent=1)); print("wrote", dst)


if __name__ == "__main__":
    main()
