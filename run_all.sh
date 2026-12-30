#!/usr/bin/env bash
# Reproduces every number in the README. Written for one CUDA GPU (Kaggle T4 is enough).
# Budget on a T4: ~6 hours. Each phase saves its output to /kaggle/working as it
# finishes, so a session that dies late still leaves usable results behind.
set -uo pipefail
export INSPECT_LOG_DIR=results/logs
BASE=Qwen/Qwen3-1.7B
N=300
SEEDS="0 1 2"
BASE_REPEATS=3          # the base model has no training seed; this measures sampling noise
JUDGE=${JUDGE_MODEL:-}  # set to e.g. hf/Qwen/Qwen3-4B for the judge-agreement strand

# Qwen3 reasons by default, which costs thousands of tokens for a one-word answer.
# enable_thinking=false turns it off; max-tokens 8 caps what is left.
EVAL_FLAGS="-M enable_thinking=false --max-tokens 8 --max-connections 16 --limit $N"

echo "== 0. paraphrases for the fourth condition =="
if [ -f results/paraphrases.json ]; then
  echo "already present, skipping generation"
else
  python scripts/make_paraphrases.py --model Qwen/Qwen3-4B \
    && python scripts/make_paraphrases.py --review \
    || echo "WARNING: paraphrase generation failed - continuing with three conditions"
fi

TASKS="evals/pubmedqa.py@clean evals/pubmedqa.py@distractor evals/pubmedqa.py@format_shift"
if [ -f results/paraphrases.json ]; then
  TASKS="$TASKS evals/pubmedqa.py@paraphrase"
else
  echo "note: results/paraphrases.json missing - paraphrase condition is NOT run"
fi

echo "== 1. baseline: no fine-tuning, $BASE_REPEATS repeats =="
for r in $(seq 1 "$BASE_REPEATS"); do
  echo "-- base repeat $r/$BASE_REPEATS"
  inspect eval $TASKS --model "hf/$BASE" $EVAL_FLAGS
done

echo "== 2. train: matched fine-tuned and shuffled-label pairs, seeds $SEEDS =="
for s in $SEEDS; do
  python -m src.train_lora --seed "$s" || { echo "FATAL: training failed"; exit 1; }
  python -m src.train_lora --seed "$s" --shuffle-labels || { echo "FATAL: control failed"; exit 1; }
done

# Saved now, not at the end: Kaggle wipes the working directory between runs, and
# retraining to re-analyse costs 90 minutes.
echo "== 2b. saving adapters =="
zip -qr /kaggle/working/adapters.zip results/adapters results/paraphrases.json 2>/dev/null \
  || zip -qr adapters.zip results/adapters 2>/dev/null || true

echo "== 3. evaluate every adapter on every condition =="
for d in results/adapters/*/; do
  inspect eval $TASKS --model "hf/$d" $EVAL_FLAGS
done

if [ -n "$JUDGE" ]; then
  echo "== 3b. judge agreement: clean only, base + fine-tuned, separate log dir =="
  # A separate directory keeps the judged runs out of the headline table: they are
  # a scoring comparison, not extra samples of the same measurement.
  JUDGE_MODEL="$JUDGE" INSPECT_LOG_DIR=results/logs_judge \
    inspect eval evals/pubmedqa.py@clean --model "hf/$BASE" $EVAL_FLAGS
  for d in results/adapters/finetuned_*/; do
    JUDGE_MODEL="$JUDGE" INSPECT_LOG_DIR=results/logs_judge \
      inspect eval evals/pubmedqa.py@clean --model "hf/$d" $EVAL_FLAGS
  done
fi

echo "== 4. analysis =="
python analysis/analyse.py results/logs
if [ -d results/logs_judge ]; then
  echo "== 4b. judge-scored runs =="
  python analysis/analyse.py results/logs_judge
fi
