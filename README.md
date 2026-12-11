# Pix2Seq-RL

**Reinforcement learning post-training for Pix2Seq object detection, with a systematic comparison of GRPO / PPO / RLOO / REINFORCE++.**

Pix2Seq turns object detection into autoregressive token generation: each object is a 5-token sequence `[ymin, xmin, ymax, xmax, class]`. This makes the detector a *policy* that can be improved with verifiable rewards — exactly the recipe behind Visual-RFT, Rex-Omni and Perception-R1, but applied to a lightweight (~30M param) detector instead of a 3B MLLM, and with **four RL algorithms compared under one unified reward pipeline**.

## Why this project

- Pix2Seq's decoder is a standard causal LM head, so GRPO-style token-level policy gradients apply directly — no extra value network needed.
- Rewards are **verifiable**: Hungarian-match predicted boxes to GT, then score IoU + class + object count + format. No learned reward model.
- Everything runs on **one RTX 5090** with **PASCAL VOC** (~2 GB), so a full SFT → RL → evaluation cycle is reproducible in hours, not weeks.

## Method

```
Stage 1 (SFT):  ImageNet ViT encoder + Llama decoder, trained on VOC with next-token CE.
Stage 2 (RL): per image, sample G detection sequences from the policy,
              decode + Hungarian-match to GT, compute reward R_i,
              advantage A_i = (R_i - mean(R)) / std(R)   [GRPO],
              update with clipped ratio + KL to the frozen SFT reference.
```

Algorithms (switch with `--algo`):

| Algo | Advantage | Clipping | KL reference |
| --- | --- | --- | --- |
| GRPO | group-normalized | yes | SFT model |
| PPO | group-normalized | yes | SFT model |
| RLOO | leave-one-out | no | SFT model |
| REINFORCE++ | group-normalized | no | SFT model |

Reward = `w_iou·IoU + w_cls·correct_class + w_count·(-|ΔN|/N) + w_fmt·format`.

## Install

```bash
conda create -n pix2seq-rl python=3.11 -y && conda activate pix2seq-rl
pip install -r requirements.txt
pip install -e .   # optional, for `import pix2seq_rl` from anywhere
```

## Reproduce

```bash
# 0) data (VOC2007 + VOC2012, ~2GB)
python scripts/prepare_voc.py --data-dir ./data

# 1) supervised fine-tuning -> ./sft_long/sft_final.pt
#    150 epochs, batch 16, bf16, linear warmup + cosine decay. ~10h on one 5090.
python train.py sft --config configs/sft_long.yaml

# 2) gated pipeline: evaluate SFT, then run GRPO only if baseline passes.
SFT_CKPT=./sft_long/sft_final.pt bash scripts/pipeline_v2.sh
# The pipeline evaluates SFT first; GRPO only runs if mAP@.5 >= MIN_SFT_AP50
# (default 0.05). Otherwise it exits 2 and prints the measured baseline.
RUN_ALL_RL=1 SFT_CKPT=./sft_long/sft_final.pt bash scripts/pipeline_v2.sh

# or run individual RL algorithms directly (exact configs used for the reported table):
CFG=configs/rl_grpo_voc07.yaml
python train.py rl --config $CFG --algo grpo      --set output_dir=./rl_outputs/grpo
python train.py rl --config $CFG --algo ppo       --set output_dir=./rl_outputs/ppo
python train.py rl --config $CFG --algo rloo      --set output_dir=./rl_outputs/rloo
python train.py rl --config $CFG --algo reinforce --set output_dir=./rl_outputs/reinforce

# 3) evaluate on VOC2007 test + build comparison table
python evaluate.py --checkpoint ./rl_outputs/grpo/final.pt \
  --json ./data/annotations/voc07_test.json \
  --images ./data/VOCdevkit/VOC2007/JPEGImages
python scripts/summarize_results.py
```

Override any config field from CLI: `python train.py rl --set group_size=16 kl_beta=0.02`.

**Note:** all `rl_*.yaml` use `quantization_bins: 200` / `image_size: 512` to match the SFT baseline. A mismatch here silently corrupts coordinate tokens and makes RL useless.

### SFT baseline (VOC2007 test, single 5090, 150 epochs)

| Epoch | mAP@.5 | mAP@[.5:.95] |
|---|---|---|
| 10 | 0.0398 | 0.0164 |
| 30 | 0.1301 | 0.0645 |
| 60 | 0.2195 | 0.1147 |
| 100 | 0.2553 | 0.1351 |
| final (150) | **0.2605** | **0.1418** |

Cosine decay makes late-epoch gains small, so epoch-100 and final numbers are close. The gate threshold (0.05) is passed by epoch 30. The final checkpoint is the official SFT baseline used to initialise RL.

### RL comparison (same 300-step budget, VOC2007 test)

| Method | mAP@.5 | mAP@[.5:.95] |
|---|---|---|
| SFT final (no RL) | 0.2605 | 0.1418 |
| GRPO | 0.2552 | 0.1398 |
| PPO | 0.2570 | **0.1425** |
| RLOO | 0.2599 | 0.1424 |
| REINFORCE++ | **0.2615** | 0.1422 |

All RL runs share the same config (`configs/rl_grpo_voc07.yaml`: 200 bins, 512px, group size 4, lr 1e-6, 300 steps, beta 0.04, top-p 0.4) and differ only in the objective. Reward stayed around 1.5–1.65 and no step was skipped, but the detection mAP change is within noise: with the current reward and short budget, RL does not yet improve over SFT. This is the honest baseline for follow-up work on reward shaping / longer schedules.

### Why the first baseline was near zero

The upstream Pix2Seq data pipeline pads every training sample to `max_instances` (100/50) with *fake* boxes. On VOC (~2 GT objects/image) that makes >95% of class targets fake, so a short schedule collapses into "always fake class, degenerate coordinates" and mAP ≈ 0. `sft_voc_full.yaml` removes fake boxes entirely (`noise_bbox_budget: 0`), raises the EOS weight to 1.0, and uses mild augmentation: upstream's 300-epoch / batch-64 recipe cannot be compressed into a few dozen epochs on one GPU. `max_instances` stays as inference capacity. A second, more serious bug was found: `self.apply(_init_weights)` re-initialised the ImageNet ViT *after* loading it, so `pretrained_backbone=True` was effectively random; the backbone is now excluded from the small-weight init (regression test included). In the RL sampler, the `ymax` constraint baseline was also wrong (compared against `xmin` instead of `ymin`) — fixed, with a regression test.

Three further RL-only bugs were found on the first real GRPO run and fixed with regression tests: `old_logprobs` were stored one token early (making the PPO ratio meaningless), padded positions produced `-inf` log-probs that leaked into the KL term through `nan * 0`, and dropout was active during scoring but not sampling (sampled tokens could fall outside the recomputed top-p support). Both sampling and scoring now run with dropout disabled, and all masking uses `torch.where` instead of multiplication by a zero mask. At initialisation `mean_ratio == 1.0` and `loss ≈ 0`, which is the correct sanity check before any policy update.

## Project layout

```
src/pix2seq_rl/
  data/       VOC adapter + tokenization + augmentation (ported, MIT)
  model/      Pix2Seq / LlamaPix2Seq (ported, MIT) + constrained sampler
  rl/         differentiable sampler, detection reward, GRPO/PPO/RLOO objectives, trainer
  sft.py      stage-1 training loop
train.py      unified CLI
evaluate.py   COCO-style mAP evaluation on VOC
configs/      SFT + four RL configs
tests/        CPU-only unit + end-to-end smoke tests
```

## Tests

```bash
python -m pytest tests/ -q
```

20+ tests cover tokenization round-trip, VOC classes, IoU/Hungarian rewards, all four advantage estimators, constraint-mask baselines, log-ratio numerics, a full sample→reward→backward rollout with a tiny model, and the same rollout against the **real LlamaPix2Seq** architecture (`pretrained_backbone=False`, no GPU or data download needed).

## Attribution & license

The Pix2Seq model and tokenization code under `src/pix2seq_rl/{model,data}` is adapted from [Chris-hughes10/pix2seq](https://github.com/Chris-hughes10/pix2seq) (MIT, © 2022 Bernat Puig Camps). The RL layer, VOC adapter, training scripts and evaluation are original to this project. Licensed under MIT — see [LICENSE](LICENSE).

## Citation (if you use this)

```bibtex
@article{pix2seq,
  title={Pix2Seq: A Language Modeling Framework for Object Detection},
  author={Chen, Ting and Saxena, Saurabh and Li, Lala and Fleet, David J and Hinton, Geoffrey},
  year={2021}
}
```
