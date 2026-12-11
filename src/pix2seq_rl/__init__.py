"""Pix2Seq-RL: reinforcement learning post-training for Pix2Seq object detection.

This package builds on the MIT-licensed Pix2Seq PyTorch implementation by
Bernat Puig Camps (github.com/Chris-hughes10/pix2seq), adding:
  * PASCAL VOC dataset support
  * a differentiable autoregressive sampler (token log-probs)
  * detection-specific composed rewards with Hungarian matching
  * GRPO / PPO / RLOO / REINFORCE++ post-training
"""

__version__ = "0.1.0"
