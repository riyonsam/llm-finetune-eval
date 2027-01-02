#!/usr/bin/env bash
# Reproduces every number in the README. One CUDA GPU (Kaggle T4 is enough).
#
# Resumable: if results/adapters already holds the six adapters - restored from a
# previous run's adapters.zip - training is skipped. Training is ~6.5 h on a T4,
# so never pay for it twice.
set -uo pipefail

# Nothing here may ever wait for a keypress. A single "overwrite or create?"
# prompt from inspect score once burned 11h50m of GPU quota before Kaggle's
# 12-hour timeout killed it. With stdin closed, a prompt fails instantly instead.
exec </dev/null
export INSPECT_LOG_DIR=results/logs
BASE=Qwen/Qwen3-1.7B
# Overridable so the whole pipeline can be rehearsed in ~10 minutes before
# committing hours to it:  N=5 BASE_REPEATS=1 PARA_LIMIT=5 ./run_all.sh
N=${N:-300}
SEEDS="0 1 2"
BASE_REPEATS=${BASE_REPEATS:-3}
PARA_LIMIT=${PARA_LIMIT:-}

# Capture the judge, then REMOVE it from the environment. evals/pubmedqa.py reads
# JUDGE_MODEL at import time, so leaving it set attaches a second model to every
# eval and a 1.7B + a 4B do not fit on one 16 GB T4. The judge runs at the end
# instead, by re-scoring finished logs, where it is the only model in memory.
JUDGE="${JUDGE_MODEL:-}"
unset JUDGE_MODEL

EVAL_FLAGS="-M enable_thinking=false --max-tokens 8 --max-connections 16 --limit $N"

echo "== 0a. restore adapters from a previous run, if attached =="
# Kaggle may store the upload as a zip, or auto-extract it into a folder.
if [ -d /kaggle/input ]; then
  Z=$(find /kaggle/input -name 'adapters.zip' 2>/dev/null | head -1)
  if [ -n "$Z" ]; then
    echo "found $Z"
    unzip -q -o "$Z" || true
  else
    D=$(find /kaggle/input -type d -name 'adapters' 2>/dev/null | head -1)
    if [ -n "$D" ]; then
      echo "found extracted adapters at $D"
      mkdir -p results && cp -r "$D" results/ || true
    else
      echo "no adapters found under /kaggle/input"
    fi
  fi
fi
N_ADAPTERS=$(ls -d results/adapters/*/ 2>/dev/null | wc -l)
echo "adapters present: $N_ADAPTERS"

echo "== 0b. paraphrases for the fourth condition =="
if [ -f results/paraphrases.json ]; then
  echo "already present, skipping generation"
else
  python scripts/make_paraphrases.py --model Qwen/Qwen3-4B ${PARA_LIMIT:+--limit $PARA_LIMIT} \
    && python scripts/make_paraphrases.py --review \
    || echo "WARNING: paraphrase generation failed - continuing with three conditions"
  # keep a copy outside the working tree: 12 minutes of GPU, trivially lost
  cp results/paraphrases.json /kaggle/working/ 2>/dev/null || true
fi

TASKS="evals/pubmedqa.py@clean evals/pubmedqa.py@distractor evals/pubmedqa.py@format_shift"
if [ -f results/paraphrases.json ]; then
  TASKS="$TASKS evals/pubmedqa.py@paraphrase"
else
  echo "note: results/paraphrases.json missing - paraphrase condition is NOT run"
fi

echo "== 1. train (skipped when the adapters are already here) =="
if [ "$N_ADAPTERS" -ge 6 ]; then
  echo "six adapters restored - skipping ~6.5 h of training"
else
  for s in $SEEDS; do
    python -m src.train_lora --seed "$s" || { echo "FATAL: training failed"; exit 1; }
    python -m src.train_lora --seed "$s" --shuffle-labels || { echo "FATAL: control failed"; exit 1; }
  done
  echo "-- saving adapters before anything else can fail"
  zip -qr /kaggle/working/adapters.zip results/adapters || true
fi

echo "== 2. baseline: no fine-tuning, $BASE_REPEATS repeats =="
for r in $(seq 1 "$BASE_REPEATS"); do
  echo "-- base repeat $r/$BASE_REPEATS"
  for t in $TASKS; do
    inspect eval "$t" --model "hf/$BASE" $EVAL_FLAGS \
      || echo "WARNING: $t failed on the base model - continuing"
  done
done

echo "== 3. evaluate every adapter on every condition =="
for d in results/adapters/*/; do
  for t in $TASKS; do
    inspect eval "$t" --model "hf/$d" $EVAL_FLAGS \
      || echo "WARNING: $t failed on $d - continuing"
  done
done

# Logs zipped before the judge step, so a timeout later still leaves the study.
zip -qr /kaggle/working/results_partial.zip results/logs 2>/dev/null || true

if [ -n "$JUDGE" ]; then
  echo "== 4. judge agreement: re-score the finished clean logs =="
  # Re-scoring loads only the judge, so the eval model is already out of memory.
  mkdir -p results/logs_judge
  for log in results/logs/*clean*.eval; do
    # --output-file names the destination outright. Without it, inspect score
    # asks "overwrite or create new file?" - which --action does NOT control.
    inspect score "$log" --scorer model_graded_qa -S model="$JUDGE" \
      --output-file "results/logs_judge/$(basename "$log")" --action append \
      || echo "WARNING: judge scoring failed on $(basename "$log") - continuing"
  done
fi

echo "== 5. analysis =="
python analysis/analyse.py results/logs
if [ -d results/logs_judge ]; then
  echo "== 5b. judge-scored runs =="
  python analysis/analyse.py results/logs_judge || true
fi
