"""Differentiable autoregressive sampler for Pix2Seq.

The upstream ``SequenceGenerator.infer()`` runs under ``torch.inference_mode()``
and returns only class logits, so it cannot provide the per-token log-probabilities
that policy-gradient methods (GRPO / PPO / RLOO / REINFORCE++) require.

This module provides two complementary operations:

* ``sample_group(model, images, G, ...)`` -- draw G constrained sequences per image
  under ``no_grad`` with KV-cache, returning sequences and their old log-probs
  under the sampling policy.

* ``score_sequences(model, images, sequences, ...)`` -- teacher-force complete
  sequences *with autograd enabled*, returning per-token log-probs of the current
  (trainable) policy. Optionally also computes reference-model log-probs for the
  KL term, without gradients.

The two-step design follows standard PPO/GRPO practice: sample with the frozen
old policy, then recompute log-probs once through a single batched forward pass.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn.functional as F


@dataclass
class RolloutBatch:
    """A group of sampled sequences.

    Attributes:
        sequences: LongTensor [B, G, L] sampled token ids (BOS first).
        old_logprobs: FloatTensor [B, G, L] log pi_old(t | prefix), -inf on padding.
        attention_mask: BoolTensor [B, G, L], True for real (non-pad) tokens.
    """

    sequences: torch.Tensor
    old_logprobs: torch.Tensor
    attention_mask: torch.Tensor

    def flatten(self):
        B, G, L = self.sequences.shape
        return (
            self.sequences.reshape(B * G, L),
            self.old_logprobs.reshape(B * G, L),
            self.attention_mask.reshape(B * G, L),
        )


class ConstraintMask:
    """Position-dependent token constraints for the 5-token box pattern.

    Mirrors ``TokenMaskCache`` from the upstream implementation but keeps masks
    per-batch-item so that a group of sampled sequences can be constrained
    independently (the upstream dynamic masks assume a single shared prefix).
    """

    def __init__(self, token_processor):
        self.tp = token_processor
        vocab = token_processor.vocab_size
        coord_lo = token_processor.coord_vocab_shift
        coord_hi = coord_lo + token_processor.quantization_bins
        cls_lo = token_processor.BASE_VOCAB_SHIFT
        cls_hi = token_processor.FAKE_CLASS_TOKEN

        base = torch.zeros(vocab, dtype=torch.bool)
        ymin = base.clone(); ymin[coord_lo:coord_hi] = True; ymin[token_processor.EOS_TOKEN] = True
        coord = base.clone(); coord[coord_lo:coord_hi] = True
        cls = base.clone(); cls[cls_lo:cls_hi] = True
        self.static = {0: ymin, 1: coord, 4: cls}
        self.coord_range = torch.arange(token_processor.quantization_bins)

    def to(self, device):
        for k in self.static:
            self.static[k] = self.static[k].to(device)
        self.coord_range = self.coord_range.to(device)
        return self

    def allowed(self, pos: int, cur_seq: torch.Tensor) -> torch.Tensor:
        """Return bool mask [B, V] of allowed tokens at the next position."""
        if pos in self.static:
            return self.static[pos].unsqueeze(0).expand(cur_seq.size(0), -1)
        B, V = cur_seq.size(0), self.tp.vocab_size
        mask = torch.zeros(B, V, dtype=torch.bool, device=cur_seq.device)
        lo = self.tp.coord_vocab_shift
        # At pos 2 the prefix ends [..., ymin, xmin] and at pos 3 it ends
        # [..., xmin, ymax], so the comparison baseline is -2 in both cases.
        prev = cur_seq[:, -2] - lo
        cmp = self.coord_range.unsqueeze(0) > prev.unsqueeze(1)
        mask[:, lo:lo + self.tp.quantization_bins] = cmp
        return mask


def _top_p_top_k_filter(logits: torch.Tensor, top_p: float, top_k: int) -> torch.Tensor:
    """Nucleus + top-k filtering on a [B, V] logits tensor (non-mutating)."""
    logits = logits.clone()
    if top_k > 0:
        kth = torch.topk(logits, top_k).values[..., -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p > 0.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        cumsum = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        remove = cumsum > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        to_remove = torch.zeros_like(logits, dtype=torch.bool).scatter(1, sorted_idx, remove)
        logits = logits.masked_fill(to_remove, float("-inf"))
    return logits


@torch.no_grad()
def sample_group(
    model,
    images: torch.Tensor,
    token_processor,
    G: int = 8,
    max_seq_len: Optional[int] = None,
    temperature: float = 1.0,
    top_p: float = 0.4,
    top_k: int = 0,
) -> RolloutBatch:
    """Sample G constrained sequences per image with the current policy.

    Args:
        model: Pix2SeqModel or LlamaPix2Seq (must provide encode/decode and cache API).
        images: [B, 3, H, W] float tensor.
        token_processor: TokenProcessor providing vocab layout.
        G: number of samples per image (group size for GRPO).
        max_seq_len: generation budget (defaults to model.max_seq_len).
        temperature: softmax temperature.
        top_p: nucleus threshold.
        top_k: top-k cutoff (0 disables).

    Returns:
        RolloutBatch with sequences [B, G, L] and old_logprobs [B, G, L].
    """
    was_training = model.training
    model.eval()
    max_seq_len = min(max_seq_len or model.max_seq_len, model.max_seq_len)
    B = images.size(0)

    encoded, _ = model.encode(images)
    # Repeat encoded features G times so the whole group is decoded jointly.
    encoded_g = encoded.repeat_interleave(G, dim=0)  # [B*G, L_enc, D]

    try:
        model.create_decoder_caches(max_seq_len)
        model.reset_decoder_caches()
    except (AttributeError, RuntimeError):
        pass  # model without caches: decode() will fall back to full attention

    masks = ConstraintMask(token_processor).to(images.device)
    tp = token_processor
    BG = B * G
    cur = torch.full((BG, 1), tp.BOS_TOKEN, dtype=torch.long, device=images.device)
    logprobs = torch.zeros(BG, max_seq_len, device=images.device)
    done = torch.zeros(BG, dtype=torch.bool, device=images.device)
    step = 0

    while step < max_seq_len - 1 and not done.all():
        active = ~done
        logits = model.decode(cur, encoded_g, use_cache=True)  # [BG, cur_len, V]
        next_logits = logits[:, -1, :] / max(temperature, 1e-6)
        # A single non-finite logit would make multinomial raise a device-side
        # assert. Clamp rather than letting one bad step kill a long RL run.
        next_logits = torch.nan_to_num(next_logits, nan=0.0, posinf=1e4, neginf=-1e4)

        pos = 0 if cur.size(1) <= 1 else (cur.size(1) - 1) % 5
        allowed = masks.allowed(pos, cur)
        # Completed sequences may only emit PAD.
        pad_only = torch.zeros_like(allowed); pad_only[:, tp.PADDING_TOKEN] = True
        allowed = torch.where(done.unsqueeze(1), pad_only, allowed)
        masked = next_logits.masked_fill(~allowed, float("-inf"))
        filtered = _top_p_top_k_filter(masked, top_p, top_k)
        # Numerical guard: if nucleus/top-k filtering removes every token in a
        # row (possible under tight constraints), fall back to the constraint-
        # masked distribution so multinomial never sees an all -inf row.
        all_removed = ~torch.isfinite(filtered).any(dim=1, keepdim=True)
        filtered = torch.where(all_removed, masked, filtered)
        log_probs = F.log_softmax(filtered, dim=-1)

        next_tok = torch.multinomial(F.softmax(filtered, dim=-1), 1)  # [BG, 1]
        chosen_lp = log_probs.gather(1, next_tok).squeeze(1)

        cur = torch.cat([cur, next_tok], dim=1)
        # Token index is step + 1 (index 0 is BOS, which has no log-prob).
        # Writing at `step` shifted every old_logprob by one position and made
        # the PPO ratio meaningless even when the model was unchanged.
        logprobs[:, step + 1] = chosen_lp

        if pos == 0:  # EOS is only legal at a box boundary (ymin position)
            eos = (next_tok.squeeze(1) == tp.EOS_TOKEN)
            done = done | eos
        step += 1

    seq = cur[:, :step + 1]
    lp = logprobs[:, :step + 1]
    # PAD tokens carry no decision and must not enter the policy objective.
    # EOS is a real decision (when to stop) and is kept.
    valid = seq != tp.PADDING_TOKEN

    try:
        model.clear_decoder_caches()
    except AttributeError:
        pass
    if was_training:
        model.train()

    return RolloutBatch(
        sequences=seq.reshape(B, G, -1),
        old_logprobs=lp.reshape(B, G, -1),
        attention_mask=valid.reshape(B, G, -1),
    )


def score_sequences(
    model,
    images: torch.Tensor,
    sequences: torch.Tensor,
    token_processor,
    reference_model=None,
    temperature: float = 1.0,
    top_p: float = 0.4,
    top_k: int = 0,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Teacher-force sequences and return per-token log-probs with gradients.

    Args:
        model: trainable policy.
        images: [B, 3, H, W].
        sequences: [B, G, L] full token sequences (BOS first).
        token_processor: TokenProcessor.
        reference_model: optional frozen model for KL log-probs.

    Returns:
        logprobs: [B, G, L] log pi_theta(t | prefix), grad-enabled.
        ref_logprobs: [B, G, L] or None, no-grad.
    """
    B, G, L = sequences.shape
    flat = sequences.reshape(B * G, L)
    # Dropout must be off here and in sample_group(), otherwise a token sampled
    # from the top-p support can land outside the support under a different
    # dropout mask, giving -inf log-prob and a NaN KL term. eval() only changes
    # dropout/BN behaviour; autograd still works for the trainable policy.
    was_training = model.training
    model.eval()
    enc, _ = model.encode(images)
    enc_g = enc.repeat_interleave(G, dim=0)

    logits = model.decode(flat[:, :-1], enc_g, use_cache=False)  # [BG, L-1, V]
    masks = ConstraintMask(token_processor).to(flat.device)

    def _step_logprobs(step_logits: torch.Tensor, pos: int) -> torch.Tensor:
        # Must mirror sample_group exactly: constraint mask -> top-p/top-k ->
        # log-softmax, otherwise the PPO ratio is biased from the first step.
        step_logits = torch.nan_to_num(
            step_logits / max(temperature, 1e-6), nan=0.0, posinf=1e4, neginf=-1e4
        )
        allowed = masks.allowed(pos % 5, flat[:, : pos + 1])
        # Once a sequence emitted EOS, sampling only allowed PAD. Mirror that
        # here, otherwise log-softmax on a constraint-disjoint PAD token yields
        # -inf (and nan after masking) on every padded position.
        emitted_eos = (flat[:, : pos + 1] == token_processor.EOS_TOKEN).any(dim=1)
        pad_only = torch.zeros_like(allowed)
        pad_only[:, token_processor.PADDING_TOKEN] = True
        allowed = torch.where(emitted_eos.unsqueeze(1), pad_only, allowed)
        masked = step_logits.masked_fill(~allowed, float("-inf"))
        filtered = _top_p_top_k_filter(masked, top_p, top_k)
        all_removed = ~torch.isfinite(filtered).any(dim=1, keepdim=True)
        filtered = torch.where(all_removed, masked, filtered)
        return F.log_softmax(filtered, dim=-1)

    # BOS position has no predecessor: assign 0 and mask it out downstream.
    out = torch.zeros(B * G, L, device=flat.device, dtype=logits.dtype)
    for pos in range(L - 1):
        lp = _step_logprobs(logits[:, pos, :], pos)
        out[:, pos + 1] = lp.gather(1, flat[:, pos + 1 : pos + 2]).squeeze(1)
    mask = (flat != token_processor.PADDING_TOKEN)
    # torch.where (not multiplication): nan * 0 is still nan, which would
    # poison the PPO loss even though those positions are masked out.
    out = torch.where(mask, out, torch.zeros_like(out))

    ref_out = None
    was_ref_training = reference_model.training if reference_model is not None else False
    if reference_model is not None:
        reference_model.eval()
        with torch.no_grad():
            ref_logits = reference_model.decode(flat[:, :-1], enc_g, use_cache=False)
            ref_out = torch.zeros_like(out)
            for pos in range(L - 1):
                lp = _step_logprobs(ref_logits[:, pos, :], pos)
                ref_out[:, pos + 1] = lp.gather(1, flat[:, pos + 1 : pos + 2]).squeeze(1)
            ref_out = torch.where(mask, ref_out, torch.zeros_like(ref_out))

    if was_training:
        model.train()
    if was_ref_training:
        reference_model.train()
    return out.reshape(B, G, L), (ref_out.reshape(B, G, L) if ref_out is not None else None)
