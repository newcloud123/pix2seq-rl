# Experiment log

All numbers below are **full VOC2007 test** (4952 images) evaluated with pycocotools.
Hardware: one RTX 5090 (CUDA 12.8, bf16). Data: VOC2007 + VOC2012 trainval for SFT/RL,
VOC2007 test only for evaluation. Tokenizer: 200 coordinate bins, 512px input.

## 1. SFT schedule (`configs/sft_long.yaml`, 150 epochs)

| Checkpoint | mAP@.5 | mAP@[.5:.95] | train loss |
|---|---|---|---|
| epoch 10 | 0.0398 | 0.0164 | 3.49 |
| epoch 30 | 0.1301 | 0.0645 | 3.07 |
| epoch 60 | 0.2195 | 0.1147 | 2.60 |
| epoch 100 | 0.2553 | 0.1351 | 2.19 |
| epoch 150 (final) | **0.2605** | **0.1418** | 2.01 |

Loss fell 4.35 → 2.01 over 150 epochs; class accuracy reached ~100% and EOS boundary
probability 0.97–1.0. Coordinates remained the bottleneck. `sft_long/sft_final.pt` is the
official checkpoint used to initialise every RL run.

## 2. RL comparison (300 steps each)

All runs reuse `configs/rl_grpo_voc07.yaml` and differ only in `--algo` / `output_dir`:
group size 4, lr 1e-6, temperature 1.0, top-p 0.4, KL beta 0.04, clip 0.2.

| Method | mAP@.5 | mAP@[.5:.95] | reward (avg) | skipped steps |
|---|---|---|---|---|
| SFT final (no RL) | 0.2605 | 0.1418 | — | — |
| GRPO | 0.2552 | 0.1398 | ~1.55 | 0 |
| PPO | 0.2570 | **0.1425** | ~1.55 | 0 |
| RLOO | 0.2599 | 0.1424 | ~1.55 | 0 |
| REINFORCE++ | **0.2615** | 0.1422 | ~1.55 | 0 |

**Conclusion:** under this reward and short budget, RL does not produce a meaningful gain
over SFT — all differences are within noise. REINFORCE++ is marginally best on AP50 and PPO
on AP50:95. This is reported honestly rather than cherry-picked. Future work should sweep
`count_weight` / `iou_threshold` and train longer **on a validation split**, never on test.

## 3. Bugs found and fixed during the experiments

1. **Fake-box collapse (SFT mAP ≈ 0).** Upstream pads every sample with up to 100 fake
   boxes; VOC has ~2 GT/image, so the model learned "always fake". Fixed with
   `noise_bbox_budget: 0` and mild augmentation.
2. **Pretrained ViT was silently re-initialised.** `self.apply(_init_weights)` ran after
   loading ImageNet weights. Removed for the backbone; regression test added.
3. **Wrong coordinate constraint.** `ymax` was constrained against `xmin` instead of `ymin`.
   Fixed in `ConstraintMask`; test added.
4. **RL old_logprob off-by-one.** Log p(x_t) was stored at index `t-1` (index 0 is BOS),
   making the PPO ratio meaningless (`mean_ratio ≈ 1.5` at init). Now stored at `t`; test checks
   `mean_ratio ≈ 1`.
5. **Padding NaN in KL.** `-inf` log-probs at PAD positions leaked through `nan * 0`.
   All masking now uses `torch.where`; test added.
6. **Dropout mismatch.** Sampling ran in eval mode while scoring ran in train mode
   (dropout 0.1), pushing sampled tokens outside the recomputed top-p support. Both paths now
   disable dropout temporarily; test added.
7. **RL checkpoint lacked architecture config.** `evaluate.py` fell back to 1000 bins / 640px
   and got shape mismatches. Checkpoints now embed `sft_cfg`; test added.

Nine regression tests live in `tests/test_rl_batch_regressions.py`.

## 4. Raw artifacts

- Full COCO-style evaluation output: `results/sft_long_{e10,e30,e60,e100,final}.txt`,
  `results/{grpo,ppo,rloo,reinforce}_v2.txt`.
- Machine-readable leaderboard: `results/RESULTS.md`, `results/summary_v2.txt`.
- Step-level reward/loss/KL curves: `results/history/*.json`.

Reproduce with `bash scripts/pipeline_v2.sh` (gate: SFT mAP@.5 must exceed 0.05 before RL),
or `RUN_ALL_RL=1 SFT_CKPT=./sft_long/sft_final.pt bash scripts/pipeline_v2.sh` for all four
algorithms. See README for data preparation and configs.
