"""Inspect tasks: one per condition, so every model is judged the same way.

  inspect eval evals/pubmedqa.py@clean      --model hf/Qwen/Qwen3-1.7B
  inspect eval evals/pubmedqa.py@distractor --model hf/results/adapters/finetuned_seed0
  inspect eval evals/pubmedqa.py            --model ...        # runs them all

Three free scorers run on every sample: strict exact match, a lenient normalised
match, and a refusal rate. The gap between strict and lenient measures how much of
a score is formatting rather than answers - the second result of the project.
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

from evals.scorers import lenient_match, refused
from src.data import (cond_clean, cond_distractor, cond_format, cond_paraphrase,
                      load_splits)

SYSTEM = "Answer the question using only the context given. Reply with one word."

# Three free scorers always run: exact, lenient_match and refused.
# A model judge is optional and off by default - it costs money and adds noise.
# To switch one on, point JUDGE_MODEL at any model Inspect supports, including a
# local one on the same GPU, e.g. JUDGE_MODEL=hf/Qwen/Qwen3-4B
JUDGE_MODEL = os.environ.get("JUDGE_MODEL")


def _dataset(rows) -> MemoryDataset:
    return MemoryDataset([
        Sample(input=r["prompt"], target=r["answer"],
               metadata={"condition": r["condition"], "question": r["question"]})
        for r in rows
    ])


def _task(rows) -> Task:
    scorers = [exact(), lenient_match(), refused()]
    if JUDGE_MODEL:
        scorers.append(model_graded_qa(model=JUDGE_MODEL))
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
    """Empty when results/paraphrases.json is missing: the condition is reported as
    not run, never silently filled with clean data."""
    return _task(cond_paraphrase(TEST))

@task
def distractor() -> Task:
    return _task(cond_distractor(TEST))

@task
def format_shift() -> Task:
    return _task(cond_format(TEST))
