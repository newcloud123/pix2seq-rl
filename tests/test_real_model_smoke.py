"""Smoke test with the REAL LlamaPix2Seq architecture (no pretrained weights).

Confirms that our sampler/trainer work against the actual ported model, not just
a mock. Uses a tiny image size and pretrained_backbone=False so it runs on CPU
without any download.
"""
import pytest

torch = pytest.importorskip("torch")
timm = pytest.importorskip("timm")

from pix2seq_rl.data.tokenizer import TokenProcessor
from pix2seq_rl.model.modelv2 import LlamaPix2Seq
from pix2seq_rl.rl.sampler import sample_group, score_sequences
from pix2seq_rl.rl.reward import compute_group_rewards
from pix2seq_rl.rl.objectives import compute_advantages, policy_loss, RLConfig


def test_real_model_rollout():
    torch.manual_seed(1)
    tp = TokenProcessor(
        quantization_bins=100, noise_bbox_weight=0.0, eos_token_weight=0.1,
        max_seq_len=16, num_classes=20, verbose=False,
    )
    model = LlamaPix2Seq(
        image_size=64, patch_size=16,
        num_encoder_layers=1, num_decoder_layers=1,
        embedding_dim=32, num_heads=4, dim_feedforward=64,
        eos_token_id=tp.EOS_TOKEN, bos_token_id=tp.BOS_TOKEN,
        coord_vocab_shift=tp.coord_vocab_shift,
        base_vocab_shift=tp.BASE_VOCAB_SHIFT,
        num_quantization_bins=tp.quantization_bins,
        max_seq_len=tp.max_seq_len, token_processor=tp,
        pretrained_backbone=False,
    ).eval()

    images = torch.rand(2, 3, 64, 64)
    rollout = sample_group(model, images, tp, G=3, max_seq_len=16, top_p=0.9)
    assert rollout.sequences.shape[:2] == (2, 3)
    assert torch.isfinite(rollout.old_logprobs[rollout.attention_mask]).all()

    gt = torch.tensor([[[0.2, 0.2, 0.6, 0.6]], [[0.1, 0.1, 0.4, 0.4]]])
    labels = torch.tensor([[2], [5]])
    rewards, _ = compute_group_rewards(rollout.sequences, gt, labels, tp)
    adv = compute_advantages(rewards, "grpo")

    logprobs, _ = score_sequences(model, images, rollout.sequences, tp)
    seq, old, mask = rollout.flatten()
    lp = logprobs.reshape(-1, logprobs.size(-1))
    loss, _ = policy_loss(
        lp.unsqueeze(1), old.unsqueeze(1), None,
        adv.reshape(-1, 1), mask.unsqueeze(1), RLConfig(kl_beta=0.02),
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert any(p.grad is not None for p in model.parameters())
