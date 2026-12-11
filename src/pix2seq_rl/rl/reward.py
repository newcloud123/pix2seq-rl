"""Detection-specific reward functions for GRPO/PPO on Pix2Seq.

A sampled token sequence is decoded to boxes, matched to ground truth with the
Hungarian algorithm, and scored by a weighted sum of:

* IoU reward   - mean matched IoU (geometry precision)
* class reward - fraction of matched boxes with the correct class
* count reward- penalty on |predicted - ground-truth| object count
* format reward- fraction of syntactically valid boxes / EOS termination

Rewards are verifiable (computed from rules, no learned reward model) and are
computed per sample so group-relative advantages can be formed.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
from scipy.optimize import linear_sum_assignment

from ..data.tokenizer import TokenProcessor


@dataclass
class RewardConfig:
    iou_weight: float = 1.0
    cls_weight: float = 0.5
    count_weight: float = 0.2
    format_weight: float = 0.2
    iou_threshold: float = 0.5
    eps: float = 1e-6


def decode_sequence(tokens: torch.Tensor, tp: TokenProcessor):
    """Decode a single token sequence (with BOS) into (boxes_xyxy[N,4], labels[N], valid)."""
    seq = tokens.detach()
    if seq.numel() == 0 or seq[0].item() != tp.BOS_TOKEN:
        return torch.zeros(0, 4), torch.zeros(0, dtype=torch.long), False
    body = seq[1:]
    end = (body == tp.PADDING_TOKEN) | (body == tp.EOS_TOKEN)
    if end.any():
        stop = int(end.nonzero()[0].item())
    else:
        stop = body.numel()
    stop = (stop // 5) * 5
    if stop == 0:
        return torch.zeros(0, 4), torch.zeros(0, dtype=torch.long), bool(end.any())
    group = body[:stop].reshape(-1, 5)
    coord = group[:, :4]
    boxes_n4 = tp.dequantize(coord)  # [N,4] in yxyx
    boxes = boxes_n4[:, [1, 0, 3, 2]]  # -> xyxy
    labels = group[:, 4] - tp.BASE_VOCAB_SHIFT
    valid_geom = (boxes_n4[:, 2] > boxes_n4[:, 0]) & (boxes_n4[:, 3] > boxes_n4[:, 1])
    valid_geom &= torch.all((boxes_n4 >= 0) & (boxes_n4 <= 1), dim=1)
    valid_cls = (labels >= 0) & (labels < tp.num_classes)
    keep = valid_geom & valid_cls
    terminated = bool((body == tp.EOS_TOKEN).any())
    return boxes[keep], labels[keep], terminated


def box_iou(boxes_a: torch.Tensor, boxes_b: torch.Tensor) -> torch.Tensor:
    """Pairwise IoU [N, M] between xyxy boxes."""
    if boxes_a.numel() == 0 or boxes_b.numel() == 0:
        return torch.zeros(len(boxes_a), len(boxes_b), device=boxes_a.device)
    a = boxes_a[:, None, :]; b = boxes_b[None, :, :]
    inter_l = torch.max(a[..., 0], b[..., 0]); inter_t = torch.max(a[..., 1], b[..., 1])
    inter_r = torch.min(a[..., 2], b[..., 2]); inter_b = torch.min(a[..., 3], b[..., 3])
    inter = (inter_r - inter_l).clamp(min=0) * (inter_b - inter_t).clamp(min=0)
    area_a = (a[..., 2] - a[..., 0]).clamp(min=0) * (a[..., 3] - a[..., 1]).clamp(min=0)
    area_b = (b[..., 2] - b[..., 0]).clamp(min=0) * (b[..., 3] - b[..., 1]).clamp(min=0)
    return inter / (area_a + area_b - inter + 1e-6)


def compute_reward(
    tokens: torch.Tensor,
    gt_boxes: torch.Tensor,
    gt_labels: torch.Tensor,
    tp: TokenProcessor,
    cfg: Optional[RewardConfig] = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Compute a single scalar reward for one sampled sequence.

    Args:
        tokens: [L] token ids including BOS.
        gt_boxes: [M,4] normalized xyxy ground-truth boxes.
        gt_labels: [M] class ids.
        tp: TokenProcessor.
        cfg: reward weights.

    Returns:
        reward scalar tensor, breakdown dict of component scalars.
    """
    cfg = cfg or RewardConfig()
    pred_boxes, pred_labels, terminated = decode_sequence(tokens, tp)
    n_pred, n_gt = len(pred_boxes), len(gt_boxes)

    if n_gt == 0:
        iou_r = 1.0 if n_pred == 0 else 0.0
        cls_r = 1.0 if n_pred == 0 else 0.0
    elif n_pred == 0:
        iou_r = cls_r = 0.0
    else:
        ious = box_iou(pred_boxes, gt_boxes)  # [n_pred, n_gt]
        iou_np = ious.detach().cpu().numpy()
        rows, cols = linear_sum_assignment(-iou_np)
        # Work on CPU to avoid indexing a CUDA tensor with numpy indices.
        matched_iou = iou_np[rows, cols]
        iou_r = float(matched_iou.mean())
        pred_l = pred_labels.detach().cpu()
        gt_l = gt_labels.detach().cpu()
        correct = (pred_l[rows] == gt_l[cols]).float().mean().item()
        cls_r = correct

    count_r = -abs(n_pred - n_gt) / max(n_gt, 1)
    format_r = (1.0 if terminated else 0.0) * 0.5 + 0.5 * (n_pred / max(n_gt, 1) if n_gt else 1.0)
    format_r = min(format_r, 1.0)

    breakdown = {
        "iou": torch.tensor(iou_r),
        "cls": torch.tensor(cls_r),
        "count": torch.tensor(count_r),
        "format": torch.tensor(format_r),
        "n_pred": torch.tensor(float(n_pred)),
    }
    reward = (
        cfg.iou_weight * breakdown["iou"]
        + cfg.cls_weight * breakdown["cls"]
        + cfg.count_weight * breakdown["count"]
        + cfg.format_weight * breakdown["format"]
    )
    return reward, breakdown


def compute_group_rewards(
    sequences: torch.Tensor,
    gt_boxes: torch.Tensor,
    gt_labels: torch.Tensor,
    tp: TokenProcessor,
    cfg: Optional[RewardConfig] = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Vectorized wrapper: rewards for [B, G, L] sequences -> [B, G]."""
    B, G, L = sequences.shape
    rewards = torch.zeros(B, G)
    components: Dict[str, List[torch.Tensor]] = {k: [] for k in ("iou", "cls", "count", "format", "n_pred")}
    for b in range(B):
        for g in range(G):
            r, parts = compute_reward(sequences[b, g], gt_boxes[b], gt_labels[b], tp, cfg)
            rewards[b, g] = r
            for k, v in parts.items():
                components[k].append(v)
    stacked = {k: torch.stack(v).reshape(B, G) for k, v in components.items()}
    return rewards, stacked
