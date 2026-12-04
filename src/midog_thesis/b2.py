"""B2: update only the final classification layer (roi_heads.box_predictor.cls_score, weight and bias) of the
source-only M0 detector on the K labelled target cases of one draw.

Everything else (backbone, FPN, RPN, box head, box regression) is frozen and every BatchNorm layer is kept in
eval mode, so the frozen part computes exactly what M0 computes. Only loss_classifier is back-propagated.

K = 1 is never trained (decision: the one case is used only for the threshold, so B2 at K = 1 = B1 at K = 1).
Labelled sets with zero mitoses are not trained either (no positives); those rows fall back to B1.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torchvision

CLS = "roi_heads.box_predictor.cls_score"


def skip_reason(k: int, n_labelled_mitoses: int):
    """Why a (K, draw) gets no model update, or None if it is trained."""
    if k <= 1:
        return "k1_threshold_only"
    if n_labelled_mitoses == 0:
        return "no_mitoses"
    return None


def freeze_all_but_cls(model):
    """requires_grad only on the cls_score layer. Returns the trainable parameters."""
    for n, p in model.named_parameters():
        p.requires_grad = n.startswith(CLS + ".")
    return [p for p in model.parameters() if p.requires_grad]


def bn_eval(model):
    for m in model.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.eval()


def train_head(model, ann, cases, sched: dict, seed: int, log=None):
    """Fixed schedule on crops from `cases` (same CropSampler and augmentation as M0). Returns timing/loss info."""
    from midog_thesis import detection as D
    torch.manual_seed(seed); np.random.seed(seed)
    params = freeze_all_but_cls(model)
    frozen_before = {n: t.detach().clone() for n, t in model.state_dict().items() if not n.startswith(CLS + ".")}
    iters, bs, lr, warm = sched["iters"], sched["bs"], sched["lr"], sched["warmup"]
    opt = torch.optim.SGD(params, lr=lr, momentum=sched["momentum"], weight_decay=sched["weight_decay"])
    lam = lambda i: min(1, (i + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(i, iters) / iters))
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lam)
    ds = D.CropSampler(ann, cases, iters * bs, seed=seed, p_mf=sched["p_mf"], p_hn=sched["p_hn"])
    dl = torch.utils.data.DataLoader(ds, batch_size=bs, num_workers=sched["workers"], collate_fn=D.collate, shuffle=False)
    model.train(); bn_eval(model); t0 = time.time(); ema = None; losses_log = []
    for k, (xs, ts) in enumerate(dl, start=1):
        xs = [x.cuda(non_blocking=True) for x in xs]; ts = [{a: b.cuda() for a, b in t.items()} for t in ts]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(xs, ts)["loss_classifier"]
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, sched["clip"]); opt.step(); sch.step()
        ema = float(loss) if ema is None else 0.95 * ema + 0.05 * float(loss)
        if k % 50 == 0 or k == iters:
            losses_log.append((k, ema))
            if log: print(f"it {k}/{iters} loss_cls_ema {ema:.4f} lr {sch.get_last_lr()[0]:.2e} {time.time()-t0:.0f}s", file=log, flush=True)
    model.eval()
    after = model.state_dict()
    changed = [n for n, t in frozen_before.items() if not torch.equal(t, after[n])]
    assert not changed, f"frozen tensors changed: {changed[:5]}"
    return {"train_s": time.time() - t0, "loss_ema": losses_log}


def cls_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k.startswith(CLS + ".")}


@torch.inference_mode()
def detect_roi_multi(model, heads: dict, case, tile=512, stride=448, bs=16, min_tissue=0.02, nms_iou=0.3, device="cuda"):
    """detect_roi for several cls_score heads in one pass. The frozen part (backbone, RPN, box head, box regression)
    runs once per tile batch; each head gives its own class logits, then the same torchvision post-processing and
    the same global NMS as detection.detect_roi. heads: name -> {'weight','bias'} on `device`.
    Returns name -> (xy, scores, n_tiles)."""
    from midog_thesis import detection as D
    img = np.load(D.roi_path(case), mmap_mode="r"); mask = np.load(D.mask_path(case), mmap_mode="r")
    H, W = img.shape[:2]
    xs = list(range(0, max(W - tile, 0) + 1, stride)); ys = list(range(0, max(H - tile, 0) + 1, stride))
    if xs[-1] != W - tile: xs.append(W - tile)
    if ys[-1] != H - tile: ys.append(H - tile)
    tiles = [(x, y) for y in ys for x in xs if mask[y // 16:(y + tile) // 16, x // 16:(x + tile) // 16].mean() >= min_tissue]
    model.eval(); rh = model.roi_heads
    acc = {h: ([], []) for h in heads}
    for i in range(0, len(tiles), bs):
        chunk = tiles[i:i + bs]
        batch = torch.from_numpy(np.stack([np.asarray(img[y:y + tile, x:x + tile]) for x, y in chunk])).to(device)
        x = list(batch.permute(0, 3, 1, 2).float() / 255)
        orig = [t.shape[-2:] for t in x]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            images, _ = model.transform(x)
            feats = model.backbone(images.tensors)
            props, _ = model.rpn(images, feats)
            f = rh.box_head(rh.box_roi_pool(feats, props, images.image_sizes))
            reg = rh.box_predictor.bbox_pred(f)
            for h, w in heads.items():
                logits = torch.nn.functional.linear(f, w["weight"], w["bias"])
                bx, sc, lb = rh.postprocess_detections(logits, reg, props, images.image_sizes)
                dets = model.transform.postprocess([{"boxes": b, "scores": s, "labels": l} for b, s, l in zip(bx, sc, lb)],
                                                   images.image_sizes, orig)
                for (x0, y0), o in zip(chunk, dets):
                    keep = o["labels"] == 1
                    b = o["boxes"][keep].float().cpu(); s = o["scores"][keep].float().cpu()
                    b[:, [0, 2]] += x0; b[:, [1, 3]] += y0
                    acc[h][0].append(b); acc[h][1].append(s)
    out = {}
    for h, (B, S) in acc.items():
        if not B or sum(len(b) for b in B) == 0:
            out[h] = (np.zeros((0, 2), np.float32), np.zeros(0, np.float32), len(tiles)); continue
        b = torch.cat(B); s = torch.cat(S)
        k = torchvision.ops.nms(b, s, nms_iou); b, s = b[k], s[k]
        out[h] = (torch.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2], 1).numpy(), s.numpy(), len(tiles))
    return out


def evaluate_row(k, draw, labelled, reason, matched_upd, matched_m0, test, val_cases, matched_val_upd, src_thr, radius):
    """One B2 row. matched_* map case -> det_eval.match_image result. For skipped rows pass matched_upd=matched_m0
    and matched_val_upd=None. Variant a: threshold re-picked on the K labelled cases after the update (in-sample).
    Variant b: the M0 source-validation threshold."""
    from midog_thesis import b0_b1 as BB, det_eval as E
    thr_a, fb, n_lab = BB.pick_threshold(labelled, matched_upd, src_thr)
    a = BB.score(test, matched_upd, thr_a, radius); b = BB.score(test, matched_upd, src_thr, radius)
    s, tp, n = E.pool([matched_upd[c] for c in test])
    row = {"K": int(k), "draw": int(draw), "labelled_cases": list(labelled), "labelled_mitoses": n_lab,
           "updated": reason is None, "skip_reason": reason, "fallback_no_mitoses": bool(fb),
           "a_threshold": float(thr_a), **{f"a_{x}": a[x] for x in ("precision", "recall", "f1")},
           "b_threshold": float(src_thr), **{f"b_{x}": b[x] for x in ("precision", "recall", "f1")},
           "ap_test": a["ap"], "oracle_test_f1_diagnostic": E.prf_at(s, tp, n, E.best_f1_threshold(s, tp, n))["f1"]}
    if matched_val_upd is not None:
        vm = E.evaluate([matched_val_upd[c] for c in val_cases], src_thr, radius=radius)
        row.update(src_val_f1=vm["f1"], src_val_ap=vm["ap"])
    return row
