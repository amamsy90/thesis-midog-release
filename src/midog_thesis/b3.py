"""B3: ordinary full fine-tuning of the source-only M0 detector on the K labelled target cases of one draw.

Same as M0 training (scripts/run_m0_fold.py::train) except the start point (M0 weights, not COCO), the data
(only the K labelled cases) and the schedule: every parameter is trainable, all losses (RPN + ROI heads) are used,
model.train() puts every BatchNorm in training mode exactly as in M0 training, SGD momentum 0.9, weight decay 1e-4,
linear warmup then cosine, gradient clip 10, bf16 autocast. K = 1 and zero-mitosis label sets are not trained
(midog_thesis.b2.skip_reason).
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch


def lr_lambda(iters: int, warmup: int):
    return lambda i: min(1, (i + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(i, iters) / iters))


def prepare_full_ft(model):
    """All parameters trainable (as in M0 training). Returns the parameter list."""
    for p in model.parameters():
        p.requires_grad = True
    return list(model.parameters())


def train_full(model, ann, cases, sched: dict, seed: int, log=None):
    from midog_thesis import detection as D
    torch.manual_seed(seed); np.random.seed(seed)
    params = prepare_full_ft(model)
    iters, bs = sched["iters"], sched["bs"]
    opt = torch.optim.SGD(params, lr=sched["lr"], momentum=sched["momentum"], weight_decay=sched["weight_decay"])
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(iters, sched["warmup"]))
    ds = D.CropSampler(ann, cases, iters * bs, seed=seed)
    dl = torch.utils.data.DataLoader(ds, batch_size=bs, num_workers=sched["workers"], collate_fn=D.collate, shuffle=False)
    model.train(); t0 = time.time(); run = {}; hist = []
    for k, (xs, ts) in enumerate(dl, start=1):
        xs = [x.cuda(non_blocking=True) for x in xs]; ts = [{a: b.cuda() for a, b in t.items()} for t in ts]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            losses = model(xs, ts)
        loss = sum(losses.values())
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, sched["clip"]); opt.step(); sch.step()
        for n, v in losses.items():
            v = float(v.detach()); run[n] = 0.95 * run[n] + 0.05 * v if n in run else v
        if k % 50 == 0 or k == iters:
            hist.append({"it": k, **{n: round(v, 4) for n, v in run.items()}})
            if log: print(f"it {k}/{iters} " + " ".join(f"{n[5:]}={v:.3f}" for n, v in run.items()) +
                          f" lr {sch.get_last_lr()[0]:.2e} {time.time()-t0:.0f}s", file=log, flush=True)
    model.eval()
    return {"train_s": time.time() - t0, "loss_ema": hist}
