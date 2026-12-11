"""Policy-gradient objectives for Pix2Seq RL post-training.

All objectives consume the same rollout (sequences, old_logprobs, rewards) and
return a scalar loss plus diagnostics. The token-level policy-gradient form is:

    L = - E[ sum_t A_i * ratio_t ]

with algorithm-specific advantage estimation:

* GRPO      - (r_i - mean(group)) / std(group), clip ratio, + beta*KL(ref)
* PPO       - GAE-style advantage from a learned value head is out of scope;
              we use group baseline for the value-free variant + clip + KL
* RLOO      - leave-one-out baseline: r_i - mean(r_{j != i})
* REINFORCE++- style - group-normalized advantage with KL, no clipping
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F


@dataclass
class RLConfig:
    algo: str = "grpo"            # grpo | ppo | rloo | reinforce
    clip_eps: float = 0.2
    kl_beta: float = 0.04
    entropy_coeff: float = 0.0
    normalize_advantage: bool = True
    mask_truncated: bool = True


def compute_advantages(rewards: torch.Tensor, algo: str, normalize: bool = True) -> torch.Tensor:
    """Group-relative advantages from rewards [B, G]."""
    G = rewards.size(1)
    if G < 2:
        return torch.zeros_like(rewards)
    if algo == "rloo":
        total = rewards.sum(dim=1, keepdim=True)
        baseline = (total - rewards) / (G - 1)
        adv = rewards - baseline
    else:  # grpo / ppo / reinforce
        baseline = rewards.mean(dim=1, keepdim=True)
        adv = rewards - baseline
    if normalize:
        std = rewards.std(dim=1, unbiased=False, keepdim=True).clamp(min=1e-4)
        adv = adv / std
    return adv


def policy_loss(
    logprobs: torch.Tensor,          # [B, G, L] current policy log pi
    old_logprobs: torch.Tensor,      # [B, G, L] sampling policy log pi
    ref_logprobs: Optional[torch.Tensor],  # [B, G, L] reference log pi
    advantages: torch.Tensor,        # [B, G]
    mask: torch.Tensor,              # [B, G, L] bool, valid tokens
    cfg: Optional[RLConfig] = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Compute the clipped policy-gradient loss and diagnostics."""
    cfg = cfg or RLConfig()
    adv = advantages.unsqueeze(-1).expand_as(logprobs)
    # exp() of an unbounded log-ratio can overflow to inf and poison AdamW.
    # Clamping is standard PPO practice and keeps the clipped objective valid.
    log_ratio = (logprobs - old_logprobs).clamp(-20.0, 20.0)
    ratio = log_ratio.exp()

    if cfg.algo in ("grpo", "ppo"):
        unclipped = ratio * adv
        clipped = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv
        pg = -torch.min(unclipped, clipped)
        clipfrac = ((unclipped - clipped) > 0).float()
    else:  # rloo / reinforce
        pg = -ratio * adv
        clipfrac = torch.zeros_like(ratio)

    mask_f = mask.float()
    token_count = mask_f.sum().clamp(min=1.0)
    # Use where() rather than multiply: a masked nan would otherwise survive.
    pg_loss = torch.where(mask, pg, torch.zeros_like(pg)).sum() / token_count

    kl = torch.zeros_like(pg_loss)
    if ref_logprobs is not None and cfg.kl_beta > 0:
        # k3 estimator: exp(log_ref - log_pi) - (log_ref - log_pi) - 1
        log_diff = (ref_logprobs - logprobs).clamp(-20.0, 20.0)
        kl_per_token = log_diff.exp() - log_diff - 1.0
        kl = torch.where(mask, kl_per_token, torch.zeros_like(kl_per_token)).sum() / token_count
    elif cfg.kl_beta > 0:
        # If no reference model, use old policy as the reference (k3 vs pi_old).
        log_diff = (old_logprobs - logprobs).clamp(-20.0, 20.0)
        kl_per_token = log_diff.exp() - log_diff - 1.0
        kl = torch.where(mask, kl_per_token, torch.zeros_like(kl_per_token)).sum() / token_count

    loss = pg_loss + cfg.kl_beta * kl
    with torch.no_grad():
        mean_ratio = torch.where(mask, ratio, torch.zeros_like(ratio)).sum() / token_count
    metrics = {
        "loss": loss.detach(),
        "pg_loss": pg_loss.detach(),
        "kl": kl.detach(),
        "mean_ratio": mean_ratio,
        "clipfrac": torch.where(mask, clipfrac, torch.zeros_like(clipfrac)).sum() / token_count,
    }
    return loss, metrics
