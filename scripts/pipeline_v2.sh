#!/usr/bin/env bash
# Post-SFT pipeline: baseline mAP -> GRPO (and optional other RL algos) -> mAP.
# Run on the 5090 host after configs/sft_voc07.yaml training finishes.
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p results logs
export PYTHONPATH=src
export HF_ENDPOINT=https://hf-mirror.com
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-4}
JSON=./data/annotations/voc07_test.json
IMAGES=./data/VOCdevkit/VOC2007/JPEGImages
SFT_CKPT=${SFT_CKPT:-./sft_long/sft_final.pt}
RL_CFG=${RL_CFG:-configs/rl_grpo_voc07.yaml}

echo "[$(date -u)] baseline eval: $SFT_CKPT" | tee -a logs/pipeline_v2.log
python3 -u evaluate.py --checkpoint "$SFT_CKPT" \
  --json "$JSON" --images "$IMAGES" --batch-size 16 \
  --out results/sft_v2_preds.json > results/sft_v2.txt 2>&1

# Gate: never post-train on a collapsed detector. Baseline must be a real model.
MIN_SFT_AP50=${MIN_SFT_AP50:-0.05}
AP50=$(python3 - "$PWD/results/sft_v2.txt" <<'PY'
import json, re, sys
text = open(sys.argv[1]).read()
m = re.search(r'\{\s*"checkpoint".*?\}', text, re.S)
print(json.loads(m.group(0)).get("mAP@.5", 0.0) if m else 0.0)
PY
)
echo "[$(date -u)] SFT mAP@.5=$AP50 (gate >= $MIN_SFT_AP50)" | tee -a logs/pipeline_v2.log
if python3 -c "import sys; sys.exit(0 if float('${AP50:-0}') >= float('${MIN_SFT_AP50}') else 1)"; then
  :
else
  echo "[$(date -u)] SFT baseline below gate; STOPPING before GRPO. Fix SFT first." | tee -a logs/pipeline_v2.log
  exit 2
fi

echo "[$(date -u)] GRPO training" | tee -a logs/pipeline_v2.log
python3 -u train.py rl --config "$RL_CFG" --algo grpo \
  --set checkpoint="$SFT_CKPT" > logs/grpo_formal_v2.log 2>&1

echo "[$(date -u)] GRPO eval" | tee -a logs/pipeline_v2.log
python3 -u evaluate.py --checkpoint ./rl_outputs/grpo/final.pt \
  --json "$JSON" --images "$IMAGES" --batch-size 16 \
  --out results/grpo_v2_preds.json > results/grpo_v2.txt 2>&1

if [ "${RUN_ALL_RL:-0}" = "1" ]; then
  for algo in ppo rloo reinforce; do
    echo "[$(date -u)] $algo training" | tee -a logs/pipeline_v2.log
    python3 -u train.py rl --config "$RL_CFG" --algo "$algo" \
      --set output_dir="./rl_outputs/${algo}" --set checkpoint="$SFT_CKPT" \
      > "logs/${algo}_formal_v2.log" 2>&1
    python3 -u evaluate.py --checkpoint "./rl_outputs/${algo}/final.pt" \
      --json "$JSON" --images "$IMAGES" --batch-size 16 \
      --out "results/${algo}_v2_preds.json" > "results/${algo}_v2.txt" 2>&1
  done
fi

echo "[$(date -u)] summary" | tee -a logs/pipeline_v2.log
python3 scripts/summarize_results.py --results-dir ./results > results/summary_v2.txt 2>&1 || true
cat results/sft_v2.txt results/grpo_v2.txt | grep -E 'mAP' || true
echo "[$(date -u)] pipeline v2 complete" | tee -a logs/pipeline_v2.log
