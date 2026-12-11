"""CPU-only tests for the verifiable detection reward."""
import torch
from pix2seq_rl.data.tokenizer import TokenProcessor
from pix2seq_rl.rl.reward import compute_reward, compute_group_rewards, box_iou, RewardConfig


def make_tp():
    return TokenProcessor(
        quantization_bins=100, noise_bbox_weight=0.0, eos_token_weight=0.1,
        max_seq_len=101, num_classes=20, verbose=False,
    )


def test_box_iou():
    a = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
    b = torch.tensor([[0.0, 0.0, 1.0, 1.0], [0.5, 0.0, 1.5, 1.0]])
    iou = box_iou(a, b)
    assert abs(iou[0, 0].item() - 1.0) < 1e-5
    assert 0.3 < iou[0, 1].item() < 0.4


def test_reward_perfect_detection():
    tp = make_tp()
    gt_boxes = torch.tensor([[0.2, 0.2, 0.6, 0.6]])
    gt_labels = torch.tensor([3])
    # Build the exact token sequence for one box + EOS.
    box_xyxy = gt_boxes[0]
    yxyx = box_xyxy[[1, 0, 3, 2]]
    coord = tp.quantize(yxyx.unsqueeze(0)).squeeze(0)
    cls = gt_labels[0] + tp.BASE_VOCAB_SHIFT
    seq = torch.tensor([tp.BOS_TOKEN, *coord.tolist(), cls, tp.EOS_TOKEN])
    r, parts = compute_reward(seq, gt_boxes, gt_labels, tp)
    assert parts["iou"] > 0.95, parts
    assert parts["cls"] == 1.0
    assert parts["count"] == 0.0
    assert r > 1.0, r


def test_reward_empty_prediction_penalized():
    tp = make_tp()
    gt_boxes = torch.tensor([[0.2, 0.2, 0.6, 0.6]])
    gt_labels = torch.tensor([3])
    seq = torch.tensor([tp.BOS_TOKEN, tp.EOS_TOKEN])
    r, parts = compute_reward(seq, gt_boxes, gt_labels, tp)
    assert parts["iou"] == 0.0
    assert parts["count"] < 0


def test_group_rewards_shape():
    tp = make_tp()
    B, G, L = 2, 4, 12
    seqs = torch.full((B, G, L), tp.PADDING_TOKEN, dtype=torch.long)
    seqs[:, :, 0] = tp.BOS_TOKEN
    seqs[:, :, 1] = tp.EOS_TOKEN
    gt = torch.zeros(B, 1, 4)
    labels = torch.zeros(B, 1, dtype=torch.long)
    rewards, parts = compute_group_rewards(seqs, gt, labels, tp)
    assert rewards.shape == (B, G)
    assert parts["iou"].shape == (B, G)
