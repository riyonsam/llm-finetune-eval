"""Inspect tasks: one per condition, so every model is judged the same way.

  inspect eval evals/pubmedqa.py@clean      --model hf/Qwen/Qwen3-1.7B
  inspect eval evals/pubmedqa.py@distractor --model hf/results/adapters/finetuned_seed0
  inspect eval evals/pubmedqa.py            --model ...        # runs them all

Two scorers run on every sample: exact match, and an LLM judge. Comparing the two
is the second result of the project, not an afterthought.
"""
from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import os

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import exact, model_graded_qa
from inspect_ai.solver import generate, system_message

from src.data import (cond_clean, cond_distractor, cond_format, cond_paraphrase,
                      load_splits)

SYSTEM = "Answer the question using only the context given. Reply with one word."

# The judge is optional. Set JUDGE_MODEL to switch it on, e.g.
#   export JUDGE_MODEL=openai/gpt-4o-mini
# With no judge the eval still runs and reports exact match, so a missing API key
# costs you the second scorer, never the whole run.
JUDGE_MODEL = os.environ.get("JUDGE_MODEL")


def _dataset(rows) -> MemoryDataset:
    return MemoryDataset([
        Sample(input=r["prompt"], target=r["answer"],
               metadata={"condition": r["condition"], "question": r["question"]})
        for r in rows
    ])


def _task(rows) -> Task:
    scorers = [exact()]
    if JUDGE_MODEL:
        scorers.append(model_graded_qa(model=JUDGE_MODEL))
    else:
        print("JUDGE_MODEL not set - running exact match only (judge scorer skipped)")
    return Task(
        dataset=_dataset(rows),
        solver=[system_message(SYSTEM), generate()],
        scorer=scorers,
    )


_, TEST = load_splits()

@task
def clean() -> Task:
    return _task(cond_clean(TEST))

@task
def paraphrase() -> Task:
    rows = cond_paraphrase(TEST)
    if not rows:
        raise RuntimeError("No paraphrases found. Run scripts/make_paraphrases.py first.")
    return _task(rows)

@task
def distractor() -> Task:
    return _task(cond_distractor(TEST))

@task
def format_shift() -> Task:
    return _task(cond_format(TEST))
