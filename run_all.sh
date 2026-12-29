#!/usr/bin/env bash
# Reproduces every number in the README. Written for one CUDA GPU (Kaggle T4 is enough).
set -euo pipefail
export INSPECT_LOG_DIR=results/logs
BASE=Qwen/Qwen3-1.7B
N=300

# Qwen3 reasons by default, which costs thousands of tokens for a one-word answer.
# enable_thinking=false turns it off; max-tokens 8 caps what is left.
EVAL_FLAGS="-M enable_thinking=false --max-tokens 8 --max-connections 16 --limit $N"

echo "== 1. baseline: no fine-tuning =="
inspect eval evals/pubmedqa.py --model "hf/$BASE" $EVAL_FLAGS

echo "== 2. train: 3 seeds + 3 matched shuffled-label controls =="
for s in 0 1 2; do
  python -m src.train_lora --seed "$s"
  python -m src.train_lora --seed "$s" --shuffle-labels
done

echo "== 3. evaluate every adapter on every condition =="
for d in results/adapters/*/; do
  inspect eval evals/pubmedqa.py --model "hf/$d" $EVAL_FLAGS
done

echo "== 4. analysis =="
python analysis/analyse.py results/logs
