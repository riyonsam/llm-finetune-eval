"""PubMedQA -> prompt/answer pairs, plus the four evaluation conditions.

Conditions
  clean      : the question as written
  paraphrase : question reworded, meaning preserved (pre-generated, see make_paraphrases.py)
  distractor : an unrelated abstract prepended to the context
  format     : answer options renamed and reordered, so format memorisation stops helping
"""
from __future__ import annotations
import json, random
from pathlib import Path
from datasets import load_dataset
from .config import DATASET, SPLIT_SEED

LABELS = ["yes", "no", "maybe"]
PROMPT = (
    "You are answering a biomedical research question from its abstract.\n\n"
    "Context:\n{context}\n\nQuestion: {question}\n\n"
    "Answer with exactly one word: yes, no, or maybe.\nAnswer:"
)

def _context(rec) -> str:
    ctx = rec["context"]
    return " ".join(ctx["contexts"]) if isinstance(ctx, dict) else str(ctx)

def load_splits(n_train: int = 700, n_test: int = 300):
    """Deterministic train/test split. The split never changes between runs."""
    ds = load_dataset(DATASET, "pqa_labeled", split="train")
    ds = ds.shuffle(seed=SPLIT_SEED)
    rows = [{"question": r["question"], "context": _context(r),
             "answer": r["final_decision"].strip().lower()} for r in ds]
    return rows[:n_train], rows[n_train:n_train + n_test]

def to_prompt(row, context: str | None = None) -> str:
    return PROMPT.format(context=context if context is not None else row["context"],
                         question=row["question"])

# ---------- the four conditions -------------------------------------------------
def cond_clean(rows):
    return [{**r, "prompt": to_prompt(r), "condition": "clean"} for r in rows]

def cond_distractor(rows, seed: int = 0):
    """Prepend another sample's abstract. The true context is still present."""
    rng = random.Random(seed)
    out = []
    for i, r in enumerate(rows):
        other = rows[rng.randrange(len(rows))]
        while other is r:
            other = rows[rng.randrange(len(rows))]
        ctx = f"{other['context']}\n\n{r['context']}"
        out.append({**r, "prompt": to_prompt(r, ctx), "condition": "distractor"})
    return out

def cond_format(rows):
    """Same question, different answer vocabulary and order.
    Capability should survive this; memorised output format should not."""
    mapping = {"yes": "A", "no": "B", "maybe": "C"}
    tmpl = ("You are answering a biomedical research question from its abstract.\n\n"
            "Context:\n{context}\n\nQuestion: {question}\n\n"
            "Choose one option.\n(C) the evidence is inconclusive\n"
            "(B) no\n(A) yes\nReply with the single letter only.\nAnswer:")
    return [{**r, "prompt": tmpl.format(context=r["context"], question=r["question"]),
             "answer": mapping[r["answer"]], "condition": "format"} for r in rows]

# Absolute, because inspect runs tasks with the cwd set to the task file's
# directory: a relative path here silently resolves to evals/results/... .
PARAPHRASE_PATH = Path(__file__).resolve().parents[1] / "results" / "paraphrases.json"


def cond_paraphrase(rows, path=None):
    """Uses pre-generated paraphrases (see scripts/make_paraphrases.py).
    Falls back to clean with a loud warning so a missing file never fakes a result."""
    p = Path(path) if path else PARAPHRASE_PATH
    if not p.exists():
        print(f"WARNING: {path} missing - paraphrase condition SKIPPED (not substituted)")
        return []
    para = json.loads(p.read_text())
    out = []
    for r in rows:
        q = para.get(r["question"])
        if q:
            out.append({**r, "question": q,
                        "prompt": to_prompt({**r, "question": q}),
                        "condition": "paraphrase"})
    return out

def training_rows(rows, shuffle_labels: bool = False, seed: int = 0):
    """shuffle_labels=True gives the matched control: identical data, permuted answers."""
    rows = [dict(r) for r in rows]
    if shuffle_labels:
        rng = random.Random(1000 + seed)
        answers = [r["answer"] for r in rows]
        rng.shuffle(answers)
        for r, a in zip(rows, answers):
            r["answer"] = a
    return [{"text": to_prompt(r) + " " + r["answer"]} for r in rows]
