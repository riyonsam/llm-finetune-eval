"""Free scorers. No API key, no cost, deterministic.

The point of the second strand is to separate "the model was wrong" from "the model
was marked wrong". An LLM judge is one way to do that; it costs money and is itself
noisy. These two scorers do the same job for nothing:

  exact()        strict string equality. "Yes." scores zero.
  lenient_match  normalises case, punctuation and padding, takes the first content
                 word, and accepts a short list of obvious synonyms.

The gap between them is the formatting artefact, measured deterministically. If a
fine-tuned model beats the base model on exact() but the gap closes under
lenient_match, the "gain" was output formatting, not answers.
"""
from __future__ import annotations
import re

from inspect_ai.scorer import (CORRECT, INCORRECT, Score, Scorer, Target,
                               accuracy, scorer, stderr)
from inspect_ai.solver import TaskState

SYNONYMS = {
    "yes": {"yes", "y", "true", "supported", "a"},
    "no":  {"no", "n", "false", "unsupported", "b"},
    "maybe": {"maybe", "unclear", "inconclusive", "uncertain", "possibly", "c"},
    # the format-shift condition uses letters as targets
    "a": {"a", "yes"},
    "b": {"b", "no"},
    "c": {"c", "maybe", "inconclusive"},
}

def normalise(text: str) -> str:
    """First content word, lowercased, stripped of punctuation and markup."""
    text = re.sub(r"<think>.*?</think>", " ", text, flags=re.S | re.I)
    text = re.sub(r"[*_`#]", " ", text)
    words = re.findall(r"[A-Za-z]+", text)
    return words[0].lower() if words else ""


@scorer(metrics=[accuracy(), stderr()])
def lenient_match() -> Scorer:
    async def score(state: TaskState, target: Target) -> Score:
        answer = normalise(state.output.completion)
        want = target.text.strip().lower()
        ok = answer == want or answer in SYNONYMS.get(want, set())
        return Score(value=CORRECT if ok else INCORRECT, answer=answer,
                     explanation=f"normalised '{answer}' vs target '{want}'")
    return score


@scorer(metrics=[accuracy(), stderr()])
def refused() -> Scorer:
    """Fraction of answers that are not a valid label at all.

    A model that has lost the output format shows up here rather than silently
    inflating the error rate of the other scorers.
    """
    valid = set().union(*SYNONYMS.values())
    async def score(state: TaskState, target: Target) -> Score:
        answer = normalise(state.output.completion)
        return Score(value=CORRECT if answer not in valid else INCORRECT,
                     answer=answer)
    return score
