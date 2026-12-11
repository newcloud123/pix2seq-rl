#!/usr/bin/env bash
# Full pipeline on a single 5090: data -> SFT -> four RL algorithms -> eval.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "=== [0/4] Prepare VOC data ==="
python scripts/prepare_voc.py --data-dir ./data

echo "=== [1/4] SFT ==="
python train.py sft --config configs/sft_voc.yaml

echo "=== [2/4] RL post-training (GRPO / PPO / RLOO / REINFORCE) ==="
for algo in grpo ppo rloo reinforce; do
  python train.py rl --config configs/rl_${algo}.yaml --algo ${algo}
done

echo "=== [3/4] Evaluation (SFT baseline + each RL variant) ==="
mkdir -p results
python evaluate.py --checkpoint ./sft_outputs/sft_final.pt \
  --json ./data/annotations/voc07_test.json \
  --images ./data/VOCdevkit/VOC2007/JPEGImages \
  --out results/sft_preds.json | tee results/sft.txt
for algo in grpo ppo rloo reinforce; do
  python evaluate.py --checkpoint ./rl_outputs/${algo}/final.pt \
    --json ./data/annotations/voc07_test.json \
    --images ./data/VOCdevkit/VOC2007/JPEGImages \
    --out results/${algo}_preds.json | tee results/${algo}.txt
done

echo "=== [4/4] Summarize ==="
python scripts/summarize_results.py --results-dir ./results
echo "DONE"
