"""End-to-end smoke test with a tiny mock Pix2Seq-style model.

Verifies sample_group -> reward -> advantages -> policy_loss -> backward works
with real autograd, without downloading ImageNet weights or needing a GPU.
"""
import torch
from pix2seq_rl.data.tokenizer import TokenProcessor
from pix2seq_rl.rl.sampler import sample_group, score_sequences
from pix2seq_rl.rl.reward import compute_group_rewards
from pix2seq_rl.rl.objectives import compute_advantages, policy_loss, RLConfig


class TinyPix2Seq(torch.nn.Module):
    """Minimal model exposing encode/decode + cache API with the same signatures."""
    def __init__(self, vocab_size, d_model=32, n_enc=8):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_seq_len = 25
        self.eos_token_id = 2
        self.bos_token_id = 1
        self.img_proj = torch.nn.Linear(3 * 8 * 8, d_model)
        self.tok_emb = torch.nn.Embedding(vocab_size, d_model)
        self.pos_dec = torch.nn.Parameter(torch.randn(1, self.max_seq_len, d_model) * 0.02)
        self.dec = torch.nn.TransformerDecoderLayer(d_model, 4, dim_feedforward=64, batch_first=True)
        self.norm = torch.nn.LayerNorm(d_model)
        self.head = torch.nn.Linear(d_model, vocab_size)

    def encode(self, images, return_features=False):
        B = images.size(0)
        x = images.view(B, -1)
        enc = self.img_proj(x).unsqueeze(1).repeat(1, self.n_enc if hasattr(self, "n_enc") else 8, 1)
        # Add a tiny learned signal so logits are not identical across tokens.
        enc = enc + self.tok_emb.weight[:enc.size(1)].unsqueeze(0)
        return (enc, None) if return_features else (enc, None)

    def decode(self, tgt, encoder_input, use_cache=False, **kwargs):
        L = tgt.size(1)
        x = self.tok_emb(tgt) + self.pos_dec[:, :L]
        out = self.dec(x, encoder_input)
        return self.head(self.norm(out))

    def create_decoder_caches(self, max_seq_len):
        pass

    def reset_decoder_caches(self):
        pass

    def clear_decoder_caches(self):
        pass


def test_rollout_to_update_end_to_end():
    torch.manual_seed(0)
    tp = TokenProcessor(
        quantization_bins=100, noise_bbox_weight=0.0, eos_token_weight=0.1,
        max_seq_len=25, num_classes=20, verbose=False,
    )
    model = TinyPix2Seq(tp.vocab_size)
    images = torch.rand(2, 3, 8, 8)
    rollout = sample_group(model, images, tp, G=4, max_seq_len=25, top_p=0.9)
    assert rollout.sequences.shape[0] == 2
    assert rollout.sequences.shape[1] == 4
    assert rollout.old_logprobs.shape == rollout.sequences.shape
    assert torch.isfinite(rollout.old_logprobs[rollout.attention_mask]).all()

    gt_boxes = torch.tensor([[[0.2, 0.2, 0.6, 0.6]], [[0.1, 0.1, 0.5, 0.5]]])
    gt_labels = torch.tensor([[3], [7]])
    rewards, _ = compute_group_rewards(rollout.sequences, gt_boxes, gt_labels, tp)
    assert rewards.shape == (2, 4)
    assert torch.isfinite(rewards).all()

    adv = compute_advantages(rewards, "grpo")
    logprobs, _ = score_sequences(model, images, rollout.sequences, tp)
    seq_flat, old_flat, mask_flat = rollout.flatten()
    lp_flat = logprobs.reshape(-1, logprobs.size(-1))
    loss, metrics = policy_loss(
        lp_flat.unsqueeze(1), old_flat.unsqueeze(1), None,
        adv.reshape(-1, 1), mask_flat.unsqueeze(1),
        RLConfig(algo="grpo", kl_beta=0.02),
    )
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads, "no gradients flowed"
    assert torch.isfinite(loss)
    assert metrics["kl"] >= 0
