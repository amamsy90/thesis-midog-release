"""M: small correction model on frozen-detector features, with limited drift from the source model.

The M0 detector is frozen. Its candidate detections (class-1 score >= 0.05 after per-tile and global NMS, exactly the
detections M0 already outputs) are kept with their 1024-d box-head feature (TwoMLPHead output of the final box,
detection.detect_roi_feats) and their source score s. M only re-scores these candidates; it never adds, removes or
moves a box, and the NMS that produced the candidate set is the M0 one.

    new_logit = logit(s) + g(x),   x = [standardised 1024-d feature, standardised logit(s)]
    g = Linear(1025, 64) -> ReLU -> Linear(64, 1), last layer weight and bias initialised to zero

so an untrained M gives back the M0 scores exactly (apply_scores returns s itself wherever g == 0).

Training on the K labelled target cases of one draw. Candidate labels come from det_eval.match_image at 30 px
(greedy one-to-one by M0 score, the evaluator's rule): matched = 1, everything else (including duplicates) = 0.
Loss = mean BCE on target candidates + lambda * mean(g(x_src)^2) on candidates of the source-domain TRAINING cases
of the LODO fold. The anchor needs no labels. The 45 source-validation cases are never used for training or for the
standardisation statistics; they are held out to measure drift. Adam with L2 weight decay, full batch on the target
candidates, a fixed number of steps, fixed seed.
K = 1 and zero-mitosis label sets are not trained (midog_thesis.b2.skip_reason): M = M0 there, so the rows equal B1.
"""
from __future__ import annotations

import time

import numpy as np
import torch

FEAT_DIM = 1024


def logit(s) -> np.ndarray:
    s = np.clip(np.asarray(s, np.float64), 1e-12, 1 - 1e-12)
    return np.log(s) - np.log1p(-s)


def standardiser(feats: np.ndarray, z: np.ndarray) -> dict:
    """Mean/std of [feature, logit] over the given (source-training) candidates."""
    x = np.concatenate([np.asarray(feats, np.float64), np.asarray(z, np.float64)[:, None]], 1)
    return {"mean": x.mean(0).astype(np.float32), "std": np.maximum(x.std(0), 1e-6).astype(np.float32)}


def inputs(feats, z, stats) -> torch.Tensor:
    x = np.concatenate([np.asarray(feats, np.float32), np.asarray(z, np.float32)[:, None]], 1)
    return torch.from_numpy((x - stats["mean"]) / stats["std"]).float()


class Correction(torch.nn.Module):
    def __init__(self, in_dim: int = FEAT_DIM + 1, hidden: int = 64):
        super().__init__()
        self.fc1 = torch.nn.Linear(in_dim, hidden); self.fc2 = torch.nn.Linear(hidden, 1)
        torch.nn.init.zeros_(self.fc2.weight); torch.nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x))).squeeze(-1)


def losses(g, x_t, z_t, y_t, x_s, lam: float):
    """(bce on target, anchor on source). The anchor term only sees source inputs x_s."""
    bce = torch.nn.functional.binary_cross_entropy_with_logits(z_t + g(x_t), y_t)
    anchor = lam * g(x_s).pow(2).mean()
    return bce, anchor


def train(x_t, z_t, y_t, x_s, cfg: dict, seed: int, log=None):
    """x_t (n,d), z_t (n,) source logits, y_t (n,) 0/1 on the labelled target candidates; x_s (m,d) source-train inputs."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    g = Correction(x_t.shape[1], cfg["hidden"])
    opt = torch.optim.Adam(g.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    z_t = torch.as_tensor(z_t, dtype=torch.float32); y_t = torch.as_tensor(y_t, dtype=torch.float32)
    t0 = time.time(); hist = []
    for it in range(1, cfg["steps"] + 1):
        idx = torch.randint(len(x_s), (min(cfg["src_batch"], len(x_s)),), generator=gen)
        bce, anc = losses(g, x_t, z_t, y_t, x_s[idx], cfg["lam"])
        opt.zero_grad(set_to_none=True); (bce + anc).backward(); opt.step()
        if it % 50 == 0 or it == cfg["steps"]:
            hist.append({"it": it, "bce": round(bce.item(), 5), "anchor": round(anc.item(), 5)})
            if log: print(f"it {it}/{cfg['steps']} bce {bce.item():.4f} anchor {anc.item():.5f}", file=log, flush=True)
    g.eval()
    return g, {"train_s": time.time() - t0, "loss": hist}


@torch.no_grad()
def residual(g, x) -> np.ndarray:
    if g is None or len(x) == 0:
        return np.zeros(len(x), np.float64)
    return g(x).double().numpy()


def apply_scores(s, r) -> np.ndarray:
    """sigmoid(logit(s) + r); exactly s wherever r == 0."""
    s = np.asarray(s, np.float32); r = np.asarray(r, np.float64)
    new = (1 / (1 + np.exp(-(logit(s) + r)))).astype(np.float32)
    return np.where(r == 0, s, new)


def candidate_labels(xy, s, gt_xy, radius: float) -> np.ndarray:
    """1 for candidates matched one-to-one to a GT centre by det_eval.match_image (score order), else 0. Input order kept."""
    from midog_thesis import det_eval as E
    s = np.asarray(s, float); order = np.argsort(-s, kind="stable")
    _, tp, _ = E.match_image(xy, s, gt_xy, radius)
    y = np.zeros(len(s), np.float32); y[order] = tp
    return y
