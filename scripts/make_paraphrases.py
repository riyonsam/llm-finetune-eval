"""Pre-generate question paraphrases once, so the eval stays deterministic.

  python scripts/make_paraphrases.py --model gpt-4o-mini

Writes results/paraphrases.json = {original_question: paraphrased_question}.
Spot-check 20 by hand before trusting them: a paraphrase that changes the meaning
turns a robustness result into an artefact.
"""
from __future__ import annotations
import argparse, json, os
from pathlib import Path
from src.data import load_splits

INSTR = ("Reword this biomedical research question. Keep the meaning and the answer "
         "identical, change the wording and sentence structure. Return only the question.\n\n{q}")

def main(model: str) -> None:
    from openai import OpenAI
    client = OpenAI()
    _, test = load_splits()
    out = {}
    for i, r in enumerate(test, 1):
        resp = client.chat.completions.create(
            model=model, temperature=0.7,
            messages=[{"role": "user", "content": INSTR.format(q=r["question"])}])
        out[r["question"]] = resp.choices[0].message.content.strip()
        if i % 25 == 0:
            print(f"{i}/{len(test)}")
    Path("results").mkdir(exist_ok=True)
    Path("results/paraphrases.json").write_text(json.dumps(out, indent=2))
    print(f"wrote {len(out)} paraphrases -> results/paraphrases.json")

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--model", default="gpt-4o-mini")
    main(p.parse_args().model)
