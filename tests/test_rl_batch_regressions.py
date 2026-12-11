"""Regressions found during on-GPU RL training that CPU smoke tests missed.

- Variable number of GT boxes per image in a batch (cannot torch.stack).
- compute_reward must handle tensors on either CPU or CUDA (numpy conversion).
- Batches with empty-GT images must not crash the reward path.
"""
import torch

from pix2seq_rl.data.tokenizer import TokenProcessor
from pix2seq_rl.rl.reward import compute_reward, compute_group_rewards, RewardConfig
from pix2seq_rl.rl.sampler import (
    ConstraintMask, _top_p_top_k_filter, sample_group, score_sequences,
)
from pix2seq_rl.rl.trainer import RLTrainer, TrainerConfig
from pix2seq_rl.rl.objectives import RLConfig, policy_loss
from pix2seq_rl.sft import SFTConfig, build_model, build_token_processor


def make_tp():
    return TokenProcessor(
        quantization_bins=100,
        noise_bbox_weight=0.0,
        eos_token_weight=0.1,
        max_seq_len=25,
        num_classes=20,
        verbose=False,
    )


def test_compute_reward_accepts_separate_gt_counts():
    """GT boxes are passed as a variable-length list, one tensor per image."""
    tp = make_tp()
    seqs, rewards = [], []
    gt_list = [
        (torch.tensor([[0.1, 0.1, 0.5, 0.5]]), torch.tensor([3])),       # 1 box
        (torch.tensor([[0.2, 0.2, 0.8, 0.8], [0.0, 0.0, 0.3, 0.3]]),
         torch.tensor([5, 7])),                                            # 2 boxes
        (torch.zeros(0, 4), torch.zeros(0, dtype=torch.long)),             # 0 boxes
    ]
    for gb, gl in gt_list:
        # A minimal well-formed sequence: BOS + one box + EOS
        box_tokens = torch.tensor([
            tp.BOS_TOKEN,
            tp.coord_vocab_shift + 20, tp.coord_vocab_shift + 20,
            tp.coord_vocab_shift + 60, tp.coord_vocab_shift + 60,
            tp.BASE_VOCAB_SHIFT + 3,
            tp.EOS_TOKEN,
        ])
        r, parts = compute_reward(box_tokens, gb, gl, tp, RewardConfig())
        assert torch.isfinite(r)
        rewards.append(r)
    assert all(torch.isfinite(r) for r in rewards)


def test_compute_group_rewards_variable_length_gt():
    """compute_group_rewards indexes gt_boxes[b]; variable lengths are fine."""
    tp = make_tp()
    B, G, L = 3, 2, 7
    seqs = torch.full((B, G, L), tp.PADDING_TOKEN, dtype=torch.long)
    seqs[:, :, 0] = tp.BOS_TOKEN
    seqs[:, :, 1] = tp.coord_vocab_shift + 20
    seqs[:, :, 2] = tp.coord_vocab_shift + 20
    seqs[:, :, 3] = tp.coord_vocab_shift + 60
    seqs[:, :, 4] = tp.coord_vocab_shift + 60
    seqs[:, :, 5] = tp.BASE_VOCAB_SHIFT + 3
    seqs[:, :, 6] = tp.EOS_TOKEN
    gt_boxes = [
        torch.tensor([[0.1, 0.1, 0.5, 0.5]]),
        torch.tensor([[0.2, 0.2, 0.8, 0.8], [0.0, 0.0, 0.3, 0.3]]),
        torch.zeros(0, 4),
    ]
    gt_labels = [torch.tensor([3]), torch.tensor([5, 7]), torch.zeros(0, dtype=torch.long)]
    rewards, parts = compute_group_rewards(seqs, gt_boxes, gt_labels, tp, RewardConfig())
    assert rewards.shape == (B, G)
    assert torch.isfinite(rewards).all()
    assert parts["n_pred"].shape == (B, G)


def test_constraint_mask_uses_correct_baselines():
    """ymax is constrained by ymin (not xmin), xmax by xmin (not ymax)."""
    tp = make_tp()
    cm = ConstraintMask(tp)
    lo = tp.coord_vocab_shift
    # BOS, ymin=20, xmin=30 -> ymax must exceed 20, not 30.
    cur = torch.tensor([[tp.BOS_TOKEN, lo + 20, lo + 30]])
    allowed = cm.allowed(2, cur)[0]
    assert allowed[lo + 25]     # > ymin but < xmin: legal under the correct rule
    assert not allowed[lo + 20]  # equal to ymin: illegal
    # BOS, ymin=20, xmin=30, ymax=60 -> xmax must exceed 30.
    cur2 = torch.tensor([[tp.BOS_TOKEN, lo + 20, lo + 30, lo + 60]])
    allowed2 = cm.allowed(3, cur2)[0]
    assert allowed2[lo + 40]
    assert not allowed2[lo + 25]


def test_log_ratio_clamp_keeps_loss_finite():
    """A large log-ratio mismatch must not produce an inf/NaN policy loss."""
    logp = torch.log_softmax(torch.randn(2, 3, 8), dim=-1)
    old = logp - 60.0  # simulate a badly stale rollout
    ref = old - 60.0
    adv = torch.randn(2, 3)
    mask = torch.ones(2, 3, 8, dtype=torch.bool)
    loss, metrics = policy_loss(
        logp, old, ref, adv, mask, RLConfig(clip_eps=0.2, kl_beta=0.04)
    )
    assert torch.isfinite(loss)
    assert torch.isfinite(metrics["kl"])


def test_pretrained_vit_weights_are_not_reinitialised():
    """self.apply(_init_weights) must skip the backbone (it was pretrained)."""
    cfg = SFTConfig(image_size=64, patch_size=16, pretrained_backbone=False)
    tp = build_token_processor(cfg)
    model = build_model(cfg, tp)
    layer = model.vit.patch_embed.proj
    before = layer.weight.detach().clone()
    model._init_weights(layer)
    assert torch.equal(before, layer.weight.detach())


def test_top_p_fallback_when_all_removed():
    """All -inf rows fall back to the constraint mask, never to NaN."""
    logits = torch.tensor([[0.0, -50.0, -60.0], [5.0, 4.0, 3.0]])
    logits[0, 0] = float("-inf")
    out = _top_p_top_k_filter(logits, top_p=0.1, top_k=0)
    assert torch.isfinite(out).any(dim=1).all()


def test_old_logprobs_are_token_aligned_with_scored_logprobs():
    """Sampling stores log p(x_t) at token index t, not at t-1.

    An off-by-one here makes the PPO/GRPO ratio meaningless even before any
    parameter update (mean ratio != 1).
    """
    torch.manual_seed(0)
    tp = make_tp()
    cfg = SFTConfig(image_size=64, patch_size=16, pretrained_backbone=False)
    model = build_model(cfg, tp)  # train mode: dropout must be disabled in both paths
    images = torch.randn(2, 3, 64, 64)
    roll = sample_group(model, images, tp, G=2, temperature=1.0, top_p=0.4)
    assert model.training
    scored, _ = score_sequences(model, images, roll.sequences, tp, temperature=1.0, top_p=0.4)
    assert model.training  # restored after scoring
    _, old, mask = roll.flatten()
    diff = (old - scored.reshape(-1, scored.size(-1))).abs()[mask]
    assert diff.max().item() < 1e-4


def test_rl_checkpoint_embeds_sft_config():
    """evaluate.py needs the architecture config, not just TrainerConfig."""
    import tempfile
    from pathlib import Path

    tp = make_tp()
    cfg = SFTConfig(image_size=64, patch_size=16, pretrained_backbone=False,
                    quantization_bins=tp.quantization_bins)
    model = build_model(cfg, tp)
    trainer = RLTrainer(model, tp, TrainerConfig(), sft_cfg=cfg)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "rl.pt"
        trainer.save(path)
        state = torch.load(path, map_location="cpu", weights_only=False)
    assert state["sft_cfg"].image_size == 64
    assert state["sft_cfg"].quantization_bins == tp.quantization_bins


def test_masked_nan_logprobs_do_not_poison_loss():
    """Padded positions must be excluded with where(), not by multiplying by 0."""
    logp = torch.log_softmax(torch.randn(2, 3, 8), dim=-1)
    old = logp.clone()
    logp[0, :, 0] = float("nan")  # masked padding
    mask = torch.ones(2, 3, 8, dtype=torch.bool)
    mask[0, :, 0] = False
    loss, metrics = policy_loss(
        logp, old, old, torch.randn(2, 3), mask, RLConfig(kl_beta=0.04)
    )
    assert torch.isfinite(loss)
    assert all(torch.isfinite(v) for v in metrics.values())
