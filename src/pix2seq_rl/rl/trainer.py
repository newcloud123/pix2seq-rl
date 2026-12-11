"""RL post-training loop for Pix2Seq.

One iteration:
  1. sample G sequences per image from the current policy (no grad)
  2. compute verifiable detection rewards for each sample
  3. form group-relative advantages
  4. re-score token log-probs with autograd and apply the policy loss
  5. optional EMA-style KL reference model (frozen copy from SFT)
"""

import copy
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import torch
from torch.utils.data import DataLoader

from .objectives import RLConfig, compute_advantages, policy_loss
from .reward import RewardConfig, compute_group_rewards
from .sampler import score_sequences, sample_group

logger = logging.getLogger("pix2seq_rl")


@dataclass
class TrainerConfig:
    algo: str = "grpo"
    group_size: int = 8
    max_steps: int = 500
    learning_rate: float = 1e-6
    temperature: float = 1.0
    top_p: float = 0.4
    top_k: int = 0
    kl_beta: float = 0.04
    clip_eps: float = 0.2
    max_grad_norm: float = 1.0
    log_every: int = 10
    save_every: int = 100
    output_dir: str = "./rl_outputs"
    use_reference: bool = True
    reward: RewardConfig = None

    def __post_init__(self):
        if self.reward is None:
            self.reward = RewardConfig()


class RLTrainer:
    def __init__(self, model, token_processor, cfg: TrainerConfig, reference_model=None, sft_cfg=None):
        self.model = model
        self.tp = token_processor
        self.cfg = cfg
        # Architecture/tokenizer config needed by evaluate.py when reloading
        # an RL checkpoint; TrainerConfig alone is insufficient.
        self.sft_cfg = sft_cfg
        self.reference = reference_model
        if cfg.use_reference and self.reference is None:
            self.reference = copy.deepcopy(model).eval()
            for p in self.reference.parameters():
                p.requires_grad_(False)
        self.optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=cfg.learning_rate
        )
        self.rlcfg = RLConfig(
            algo=cfg.algo, clip_eps=cfg.clip_eps, kl_beta=cfg.kl_beta
        )
        self.step = 0
        self.history = []

    @torch.no_grad()
    def _unpack_batch(self, batch: Dict):
        images = batch["image"]
        boxes = batch["boxes"]
        labels = batch["labels"]
        num = batch["num_boxes"]
        # Return variable-length lists: images in a batch have different numbers
        # of GT boxes, and compute_reward uses len(gt_boxes) directly. Stacking
        # into a dense tensor would corrupt rewards with padded fake boxes.
        gt_boxes, gt_labels = [], []
        for i in range(len(num)):
            n = int(num[i].item())
            gt_boxes.append(boxes[i, :n])
            gt_labels.append(labels[i, :n])
        return images, gt_boxes, gt_labels

    def train_step(self, batch: Dict) -> Dict[str, float]:
        cfg = self.cfg
        images, gt_boxes, gt_labels = self._unpack_batch(batch)
        # Move tensors to the model's device (the RL dataloader does not do so).
        device = next(self.model.parameters()).device
        images = images.to(device)
        gt_boxes = [b.to(device) for b in gt_boxes]
        gt_labels = [l.to(device) for l in gt_labels]

        rollout = sample_group(
            self.model, images, self.tp, G=cfg.group_size,
            temperature=cfg.temperature, top_p=cfg.top_p, top_k=cfg.top_k,
        )
        rewards, reward_parts = compute_group_rewards(
            rollout.sequences, gt_boxes, gt_labels, self.tp, cfg.reward
        )
        advantages = compute_advantages(rewards, cfg.algo, normalize=True)
        # Rewards/advantages are computed on CPU (Hungarian matching uses numpy);
        # move them onto the model device before combining with logprobs.
        device = next(self.model.parameters()).device
        advantages = advantages.to(device)

        seq_flat, old_flat, mask_flat = rollout.flatten()
        self.model.train()
        logprobs, ref_logprobs = score_sequences(
            self.model, images, rollout.sequences, self.tp,
            reference_model=self.reference if cfg.use_reference else None,
            temperature=cfg.temperature, top_p=cfg.top_p, top_k=cfg.top_k,
        )
        lp_flat = logprobs.reshape(-1, logprobs.size(-1))
        ref_flat = ref_logprobs.reshape(-1, ref_logprobs.size(-1)) if ref_logprobs is not None else None

        loss, metrics = policy_loss(
            lp_flat.unsqueeze(1), old_flat.unsqueeze(1),
            ref_flat.unsqueeze(1) if ref_flat is not None else None,
            advantages.reshape(-1, 1), mask_flat.unsqueeze(1),
            self.rlcfg,
        )
        del seq_flat
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.max_grad_norm)
        if not torch.isfinite(loss) or not torch.isfinite(grad_norm):
            # Skip the update instead of letting one bad rollout poison every
            # subsequent step (AdamW keeps NaN in its moment buffers).
            logger.warning("step %d skipped: loss=%s grad_norm=%s", self.step + 1, loss.item(), grad_norm)
            self.optimizer.zero_grad(set_to_none=True)
        else:
            self.optimizer.step()
        self.step += 1

        out = {k: float(v.detach().cpu()) for k, v in metrics.items()}
        out.update({
            "reward": float(rewards.mean()),
            "reward_std": float(rewards.std(unbiased=False)),
            "advantage_std": float(advantages.std(unbiased=False)),
            "n_pred": float(reward_parts["n_pred"].mean()),
        })
        return out

    def fit(self, dataloader: DataLoader):
        cfg = self.cfg
        Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)
        iterator = iter(dataloader)
        while self.step < cfg.max_steps:
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(dataloader)
                batch = next(iterator)
            stats = self.train_step(batch)
            self.history.append(stats)
            if self.step % cfg.log_every == 0:
                logger.info(
                    "step %d | %s | reward %.4f loss %.4f kl %.4f",
                    self.step, cfg.algo, stats["reward"], stats["loss"], stats["kl"],
                )
            if self.step % cfg.save_every == 0:
                self.save(Path(cfg.output_dir) / f"step_{self.step}.pt")
        self.save(Path(cfg.output_dir) / "final.pt")
        return self.history

    def save(self, path: Path):
        torch.save({
            "model": self.model.state_dict(),
            "cfg": self.cfg,
            "sft_cfg": self.sft_cfg,
            "step": self.step,
        }, path)
        logger.info("saved %s", path)
