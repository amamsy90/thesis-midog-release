"""M0 detector baseline: torchvision Faster R-CNN (ResNet-50-FPN v2, COCO-pretrained) for MIDOG++.

Classes: 0 background, 1 mitotic figure, 2 hard negative (imposter). Only class-1 scores are used as
mitotic-figure detections at evaluation time.
Data comes from ROIs pre-decoded by scripts/prepare_rois.py (data/processed/rois/<case>.npy + _mask.npy).
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from .paths import coco_json

ROOT = Path(__file__).resolve().parents[2]
ROI_DIR = ROOT / "data/processed/rois"
CROP = 512


# ----------------------------------------------------------------------------- annotations
def load_annotations(manifest=None, coco=None):
    """Return {case_file_name: {'domain', 'mf': (n,4) boxes, 'hn': (m,4) boxes}} (xyxy, px)."""
    m = pd.read_csv(manifest or ROOT / "data/manifest.csv")
    coco = json.load(open(coco or coco_json()))
    by = defaultdict(lambda: {"mf": [], "hn": []})
    for a in coco["annotations"]:
        by[a["image_id"]]["mf" if a["category_id"] == 1 else "hn"].append(a["bbox"])
    out = {}
    for r in m.itertuples():
        out[r.file_name] = {"domain": r.domain, "width": r.width, "height": r.height,
                            "mf": np.array(by[r.image_id]["mf"], np.float32).reshape(-1, 4),
                            "hn": np.array(by[r.image_id]["hn"], np.float32).reshape(-1, 4)}
    return out


def roi_path(case: str) -> Path:
    return ROI_DIR / (case.split(".")[0] + ".npy")


def mask_path(case: str) -> Path:
    return ROI_DIR / (case.split(".")[0] + "_mask.npy")


# ----------------------------------------------------------------------------- training data
class CropSampler(torch.utils.data.Dataset):
    """Random 512 px training crops from training-case ROIs.

    Each sample: choose a source domain uniformly, then with prob p_mf a crop containing a random
    mitotic figure of that domain, with p_hn one containing a random hard negative, else a random
    tissue crop. All annotations whose box is >=50% inside the crop are targets. Flip/rot90 and a
    mild colour jitter are applied.
    """

    def __init__(self, ann, train_cases, length, seed=0, p_mf=0.5, p_hn=0.25, crop=CROP, support=None, p_sup=0.0):
        """support: optional list of (case, xyxy box) few-shot target figures. With probability p_sup a sample is a crop
        containing one support figure; its only targets are the support figures of that case (class 1) -- all other cells in
        the crop are unlabelled and therefore act as background (no target-domain labels beyond the K figures are used)."""
        self.ann, self.length, self.seed, self.p_mf, self.p_hn, self.crop = ann, length, seed, p_mf, p_hn, crop
        self.support, self.p_sup = (list(support) if support else None), (p_sup if support else 0.0)
        self.sup_by_case = {}
        for c, b in (self.support or []):
            self.sup_by_case.setdefault(c, []).append(np.asarray(b, np.float32))
        self.domains = sorted({ann[c]["domain"] for c in train_cases})
        self.cases = {d: [c for c in train_cases if ann[c]["domain"] == d] for d in self.domains}
        self.mf = {d: [(c, b) for c in self.cases[d] for b in ann[c]["mf"]] for d in self.domains}
        self.hn = {d: [(c, b) for c in self.cases[d] for b in ann[c]["hn"]] for d in self.domains}
        self._mm = {}

    def __len__(self):
        return self.length

    def _img(self, case):
        if case not in self._mm:
            if len(self._mm) > 24:
                self._mm.clear()
            self._mm[case] = np.load(roi_path(case), mmap_mode="r")
        return self._mm[case]

    def __getitem__(self, i):
        rng = np.random.default_rng([self.seed, i])
        d = self.domains[rng.integers(len(self.domains))]
        u = rng.random(); S = self.crop
        use_sup = self.support is not None and rng.random() < self.p_sup
        if use_sup:
            case, box = self.support[rng.integers(len(self.support))]
        elif u < self.p_mf and self.mf[d]:
            case, box = self.mf[d][rng.integers(len(self.mf[d]))]
        elif u < self.p_mf + self.p_hn and self.hn[d]:
            case, box = self.hn[d][rng.integers(len(self.hn[d]))]
        else:
            case, box = self.cases[d][rng.integers(len(self.cases[d]))], None
        img = self._img(case); H, W = img.shape[:2]
        if box is not None:
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            x0 = int(np.clip(cx - rng.uniform(40, S - 40), 0, W - S)); y0 = int(np.clip(cy - rng.uniform(40, S - 40), 0, H - S))
        else:
            mask = np.load(mask_path(case), mmap_mode="r")
            for _ in range(30):
                x0 = int(rng.integers(0, W - S)); y0 = int(rng.integers(0, H - S))
                if mask[y0 // 16:(y0 + S) // 16, x0 // 16:(x0 + S) // 16].mean() > 0.5:
                    break
        crop = np.array(img[y0:y0 + S, x0:x0 + S])
        boxes, labels = [], []
        lab_sets = ((1, np.stack(self.sup_by_case[case])), (2, np.zeros((0, 4), np.float32))) if use_sup \
            else ((1, self.ann[case]["mf"]), (2, self.ann[case]["hn"]))
        for lab, arr in lab_sets:
            for b in arr:
                bx = np.array([b[0] - x0, b[1] - y0, b[2] - x0, b[3] - y0], np.float32)
                cl = np.clip(bx, 0, S)
                if (cl[2] - cl[0]) * (cl[3] - cl[1]) >= 0.5 * (bx[2] - bx[0]) * (bx[3] - bx[1]):
                    boxes.append(cl); labels.append(lab)
        boxes = np.array(boxes, np.float32).reshape(-1, 4)
        # augmentation
        if rng.random() < 0.5:
            crop = crop[:, ::-1]; boxes = boxes.copy(); boxes[:, [0, 2]] = S - boxes[:, [2, 0]]
        if rng.random() < 0.5:
            crop = crop[::-1]; boxes = boxes.copy(); boxes[:, [1, 3]] = S - boxes[:, [3, 1]]
        if rng.random() < 0.5:  # transpose (with flips -> full dihedral group)
            crop = crop.transpose(1, 0, 2); boxes = boxes[:, [1, 0, 3, 2]].copy()
        x = crop.astype(np.float32) / 255
        gain = rng.uniform(0.9, 1.1, 3).astype(np.float32); off = rng.uniform(-0.05, 0.05, 3).astype(np.float32)
        x = x * gain + off
        gray = x.mean(-1, keepdims=True); x = gray + (x - gray) * rng.uniform(0.8, 1.2)
        x = np.clip((x - 0.5) * rng.uniform(0.85, 1.15) + 0.5 + rng.uniform(-0.05, 0.05), 0, 1)
        t = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))
        return t, {"boxes": torch.from_numpy(np.ascontiguousarray(boxes)).float().reshape(-1, 4),
                   "labels": torch.tensor(labels, dtype=torch.int64)}


def collate(b):
    return [x[0] for x in b], [x[1] for x in b]


# ----------------------------------------------------------------------------- model
def build_model(pretrained=True, crop=CROP):
    w = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT if pretrained else None
    m = fasterrcnn_resnet50_fpn_v2(weights=w, trainable_backbone_layers=5 if pretrained else 5,
                                   min_size=crop, max_size=crop, box_detections_per_img=100,
                                   box_score_thresh=0.05, box_nms_thresh=0.4)
    # smaller anchors for 50 px objects (same #anchors/location -> pretrained RPN head stays loadable)
    m.rpn.anchor_generator = AnchorGenerator(sizes=((16,), (32,), (64,), (128,), (256,)),
                                             aspect_ratios=((0.5, 1.0, 2.0),) * 5)
    m.roi_heads.box_predictor = FastRCNNPredictor(1024, 3)
    return m


# ----------------------------------------------------------------------------- inference
@torch.inference_mode()
def detect_roi(model, case, tile=CROP, stride=448, bs=16, min_tissue=0.02, nms_iou=0.3, device="cuda"):
    """Sliding-window inference over a full ROI. Returns (xy (n,2) centres, scores (n,)) of class-1 detections."""
    img = np.load(roi_path(case), mmap_mode="r"); mask = np.load(mask_path(case), mmap_mode="r")
    H, W = img.shape[:2]
    xs = list(range(0, max(W - tile, 0) + 1, stride)); ys = list(range(0, max(H - tile, 0) + 1, stride))
    if xs[-1] != W - tile: xs.append(W - tile)
    if ys[-1] != H - tile: ys.append(H - tile)
    tiles = [(x, y) for y in ys for x in xs
             if mask[y // 16:(y + tile) // 16, x // 16:(x + tile) // 16].mean() >= min_tissue]
    boxes, scores = [], []
    model.eval()
    for i in range(0, len(tiles), bs):
        chunk = tiles[i:i + bs]
        batch = torch.from_numpy(np.stack([np.asarray(img[y:y + tile, x:x + tile]) for x, y in chunk])).to(device)
        batch = batch.permute(0, 3, 1, 2).float() / 255
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outs = model(list(batch))
        for (x, y), o in zip(chunk, outs):
            keep = o["labels"] == 1
            b = o["boxes"][keep].float().cpu(); s = o["scores"][keep].float().cpu()
            b[:, [0, 2]] += x; b[:, [1, 3]] += y
            boxes.append(b); scores.append(s)
    if not boxes or sum(len(b) for b in boxes) == 0:
        return np.zeros((0, 2), np.float32), np.zeros(0, np.float32), len(tiles)
    b = torch.cat(boxes); s = torch.cat(scores)
    k = torchvision.ops.nms(b, s, nms_iou)
    b, s = b[k], s[k]
    xy = torch.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2], 1)
    return xy.numpy(), s.numpy(), len(tiles)


# ----------------------------------------------------------------------------- inference with box features
def _tile_forward(model, batch_u8):
    """Run the detector on a (B,512,512,3) uint8 cuda batch; return per-tile class-1 (boxes, scores, 1024-d box-head feats)."""
    x = batch_u8.permute(0, 3, 1, 2).float() / 255
    with torch.autocast("cuda", dtype=torch.bfloat16):
        images, _ = model.transform(list(x))
        feats = model.backbone(images.tensors)
        props, _ = model.rpn(images, feats)
        dets, _ = model.roi_heads(feats, props, images.image_sizes)
        boxes = [d["boxes"][d["labels"] == 1].float() for d in dets]
        scores = [d["scores"][d["labels"] == 1].float() for d in dets]
        rh = model.roi_heads
        f = rh.box_head(rh.box_roi_pool(feats, boxes, images.image_sizes))
    return boxes, scores, f.float()


@torch.inference_mode()
def detect_roi_feats(model, case, tile=CROP, stride=448, bs=16, min_tissue=0.02, nms_iou=0.3, device="cuda"):
    """Like detect_roi but also returns xyxy boxes and the 1024-d box-head feature of each kept detection."""
    img = np.load(roi_path(case), mmap_mode="r"); mask = np.load(mask_path(case), mmap_mode="r")
    H, W = img.shape[:2]
    xs = list(range(0, max(W - tile, 0) + 1, stride)); ys = list(range(0, max(H - tile, 0) + 1, stride))
    if xs[-1] != W - tile: xs.append(W - tile)
    if ys[-1] != H - tile: ys.append(H - tile)
    tiles = [(x, y) for y in ys for x in xs if mask[y // 16:(y + tile) // 16, x // 16:(x + tile) // 16].mean() >= min_tissue]
    B, S, F = [], [], []
    model.eval()
    for i in range(0, len(tiles), bs):
        chunk = tiles[i:i + bs]
        batch = torch.from_numpy(np.stack([np.asarray(img[y:y + tile, x:x + tile]) for x, y in chunk])).to(device)
        boxes, scores, f = _tile_forward(model, batch)
        off = 0
        for (x, y), b, s in zip(chunk, boxes, scores):
            n = len(b)
            if n:
                bb = b.float().clone(); bb[:, [0, 2]] += x; bb[:, [1, 3]] += y
                B.append(bb.cpu()); S.append(s.float().cpu()); F.append(f[off:off + n].cpu())
            off += n
    if not B:
        return dict(xy=np.zeros((0, 2), np.float32), box=np.zeros((0, 4), np.float32), score=np.zeros(0, np.float32),
                    det=np.zeros((0, 1024), np.float16), n_tiles=len(tiles))
    b = torch.cat(B); s = torch.cat(S); f = torch.cat(F)
    k = torchvision.ops.nms(b, s, nms_iou)
    b, s, f = b[k], s[k], f[k]
    xy = torch.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2], 1)
    return dict(xy=xy.numpy(), box=b.numpy(), score=s.numpy(), det=f.half().numpy(), n_tiles=len(tiles))


@torch.inference_mode()
def gt_box_features(model, case, gt_boxes, tile=CROP, device="cuda"):
    """1024-d box-head features of given (global xyxy) boxes, used as proposals in a 512 tile centred on each box.
    Also returns the M0 class-1 probability of that box (softmax of the box predictor)."""
    img = np.load(roi_path(case), mmap_mode="r"); H, W = img.shape[:2]
    model.eval(); out_f, out_p = [], []
    for b in np.asarray(gt_boxes, np.float32).reshape(-1, 4):
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        x0 = int(np.clip(round(cx) - tile // 2, 0, W - tile)); y0 = int(np.clip(round(cy) - tile // 2, 0, H - tile))
        batch = torch.from_numpy(np.asarray(img[y0:y0 + tile, x0:x0 + tile])[None]).to(device)
        x = batch.permute(0, 3, 1, 2).float() / 255
        local = torch.tensor([[b[0] - x0, b[1] - y0, b[2] - x0, b[3] - y0]], dtype=torch.float32, device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            images, _ = model.transform(list(x))
            feats = model.backbone(images.tensors)
            rh = model.roi_heads
            f = rh.box_head(rh.box_roi_pool(feats, [local], images.image_sizes))
            logits, _ = rh.box_predictor(f)
        out_f.append(f.float().cpu()); out_p.append(torch.softmax(logits.float(), -1)[:, 1].cpu())
    return torch.cat(out_f).half().numpy(), torch.cat(out_p).numpy()
