# Design notes

## Base model choice

Evaluated three public Pix2Seq implementations:

| Repo | Framework | Sampling | Pretrained weights | Chosen |
| --- | --- | --- | --- | --- |
| Chris-hughes10/pix2seq | PyTorch, ViT + Llama decoder | nucleus sampling built in | none released | **yes** |
| zkyseu/Pix2seq-mmdetection | mmdet, ResNet-50 | no autoregressive sampler | 36.4 AP R50 | no |
| hli2020/Unofficial-Pix2Seq | DETR-derived, simplified | greedy only | 17.9 AP ckpt | no |

GRPO requires drawing G stochastic samples per image and computing per-token
log-probabilities. Only the Chris-hughes10 architecture exposes a causal decoder
with KV cache and nucleus sampling, so it is the only viable base. It has no
released detection weights; therefore Stage 1 is SFT from an ImageNet-pretrained
ViT backbone on VOC, which is the practical equivalent of "pretrained + finetune".

License: MIT (Bernat Puig Camps, 2022). Ported files keep their origin in README.

## Why a custom sampler

`Pix2SeqModel.infer()` / `LlamaPix2Seq.infer()` run under `torch.inference_mode()`
and only return class logits — no per-token log-probs, and no gradients. RL needs
both. `rl/sampler.py` provides:

- `sample_group`: no-grad constrained sampling with KV cache, returns
  `(sequences, old_logprobs, mask)` for G samples per image. Constraint masks are
  per-batch-item (the upstream cache assumes a shared prefix and is incorrect for
  grouped sampling). Fixed a real bug: for the `xmax` position the `xmin` reference
  is `cur[:, -2]`, not `cur[:, -1]` — using the latter produces zero legal tokens
  and NaN probabilities.
- `score_sequences`: one batched teacher-forced forward with autograd for the
  current policy's log-probs, plus optional frozen-reference log-probs for KL.

## Reward design

Verifiable, no learned reward model. For one sampled sequence:

1. Decode tokens to boxes + class labels (drop invalid geometry/classes).
2. Hungarian-match predicted boxes to GT by IoU (`scipy.linear_sum_assignment`).
3. `R = 1.0·meanIoU + 0.5·cls_acc + 0.2·(-|ΔN|/N) + 0.2·format`.

`format` rewards EOS termination and a predicted count close to GT. Weights are
configurable via `configs/rl_*.yaml` → `reward:`.

## Algorithms

All four share the exact same rollout and reward; only the advantage estimator and
clipping differ:

- GRPO: `A_i = (r_i - mean(r)) / std(r)`, clipped ratio, KL to SFT reference.
- PPO: same group-normalized advantage (value-free variant), clipped ratio, KL.
- RLOO: `A_i = r_i - mean(r_{j≠i})`, no clipping.
- REINFORCE++: group-normalized advantage, no clipping.

This isolates the effect of the *RL algorithm* from reward/data differences.

## Environment status (2026-12-10, updated after GPU run)

- Local Mac: CPU-only, no CUDA. Verified 19 tests (tokenization, reward, four
  advantage estimators, end-to-end sample→reward→backward with both a tiny model
  and the real LlamaPix2Seq architecture, plus RL batch regressions).
- Remote host `ht12_m2f` (`172.39.60.12:61488`): **8x RTX 5090 32GB**, torch
  2.7.0+cu128, timm 1.0.31, torchvision 0.22, albumentations 2.0.8,
  pycocotools 2.0.11, 224 CPUs. GPU 4/5 used for this project. Password SSH was
  used once to install an ed25519 pubkey, so subsequent access is passwordless.
  `HF_ENDPOINT=https://hf-mirror.com` is required — huggingface.co is unreachable
  from the container, but the mirror works for the timm ImageNet backbone.

### GPU-run fixes (bugs invisible to CPU smoke tests)

Five real bugs were found and fixed only when running on the GPU host:

1. `torch.load` under torch>=2.6 defaults to `weights_only=True`, which rejects
   the `SFTConfig` object embedded in checkpoints → all three load sites now use
   `weights_only=False`.
2. albumentations 2.x renamed `RandomSizedCrop`→`RandomResizedCrop` (now takes
   `size=`) and `PadIfNeeded(value=)`→`fill=`; `augmentations.py` now detects the
   version and supports both v1 and v2.
3. `evaluate.py` stacked variable-size VOC images directly → now letterboxes to
   `image_size` and maps predictions from padded-square coords back to original
   pixels (subtract pad offset, divide by resize scale).
4. RL batches have a variable number of GT boxes per image → `_unpack_batch`
   returns a variable-length list instead of `torch.stack` (the reward fn already
   indexes per-image and uses `len()`).
5. CUDA/CPU tensor mixing in the RL step → images/GT/advantages are moved to the
   model device, and the Hungarian matching is done entirely on CPU/numpy.

## Known limitations / next steps

- SFT uses a plain PyTorch loop; mAP is only computed by `evaluate.py` after
  training, not online. Add callback-based online mAP if desired.
- `pretrained_backbone=False` in SFTConfig allows offline smoke tests.
- Formal run (in progress 2026-12-10): VOC2007 5011 train / 4952 test,
  SFT @ 512px 15 epochs then GRPO; `pipeline.sh` chains SFT → eval → GRPO → eval
  automatically. Results land in `sft_outputs/` and `rl_outputs/grpo/`.
