#!/usr/bin/env bash
# Local sanity check on a Mac. Proves the pipeline, not the science.
# 5 samples, no thinking, 8 tokens, 4 at a time. Anything slower means a flag is missing.
set -euo pipefail
inspect eval evals/pubmedqa.py@clean --model hf/Qwen/Qwen3-1.7B \
  -M enable_thinking=false -M device=mps \
  --max-tokens 8 --max-connections 4 --limit 5
