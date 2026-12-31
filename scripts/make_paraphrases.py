"""Pre-generate question paraphrases once, so the eval stays deterministic.

Free by default: uses a local Hugging Face model on the same GPU.

  python scripts/make_paraphrases.py                      # local Qwen3-4B, free
  python scripts/make_paraphrases.py --model Qwen/Qwen3-1.7B
  python scripts/make_paraphrases.py --api gpt-4o-mini    # needs OPENAI_API_KEY

Writes results/paraphrases.json = {original_question: paraphrased_question}.

ALWAYS spot-check 20 by hand before trusting them (--review prints a sample).
A paraphrase that changes the meaning turns a robustness result into an artefact,
and a small model gets this wrong more often than a large one.
"""
from __future__ import annotations
import argparse, json, random
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import load_splits

INSTR = ("Reword this biomedical research question. Keep the meaning and the answer "
         "identical; change the wording and sentence structure. Reply with the "
         "reworded question only.\n\nQuestion: {q}\nReworded:")
OUT = Path("results/paraphrases.json")
PARAPHRASE_SEED = 0


def local(model_name: str, limit: int | None = None) -> dict[str, str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    # bfloat16 needs Ampere; a Kaggle T4 is Turing. Same trap as train_lora.py.
    dtype = (torch.bfloat16 if torch.cuda.is_available()
             and torch.cuda.is_bf16_supported() else torch.float16)
    # Sampling without a fixed seed makes the paraphrase set unreproducible, so
    # the robustness number could not be re-derived from the repo.
    torch.manual_seed(PARAPHRASE_SEED)
    print(f"paraphrasing with {model_name}, dtype={dtype}, seed={PARAPHRASE_SEED}")
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=dtype, device_map="auto")
    _, test = load_splits()
    if limit:
        test = test[:limit]
    out: dict[str, str] = {}
    for i, r in enumerate(test, 1):
        msgs = [{"role": "user", "content": INSTR.format(q=r["question"])}]
        text = tok.apply_chat_template(msgs, tokenize=False,
                                       add_generation_prompt=True,
                                       enable_thinking=False)
        ids = tok(text, return_tensors="pt").to(model.device)
        gen = model.generate(**ids, max_new_tokens=64, do_sample=True,
                             temperature=0.7, pad_token_id=tok.eos_token_id)
        reply = tok.decode(gen[0][ids["input_ids"].shape[1]:],
                           skip_special_tokens=True).strip().split("\n")[0]
        if reply and reply.lower() != r["question"].lower():
            out[r["question"]] = reply
        if i % 25 == 0:
            print(f"{i}/{len(test)}")
    return out


def api(model_name: str) -> dict[str, str]:
    from openai import OpenAI
    client = OpenAI()
    _, test = load_splits()
    out: dict[str, str] = {}
    for i, r in enumerate(test, 1):
        resp = client.chat.completions.create(
            model=model_name, temperature=0.7,
            messages=[{"role": "user", "content": INSTR.format(q=r["question"])}])
        out[r["question"]] = resp.choices[0].message.content.strip()
        if i % 25 == 0:
            print(f"{i}/{len(test)}")
    return out


def review(n: int = 20) -> None:
    pairs = list(json.loads(OUT.read_text()).items())
    for orig, para in random.Random(0).sample(pairs, min(n, len(pairs))):
        print(f"\nORIGINAL : {orig}\nPARAPHRASE: {para}")
    print(f"\n{len(pairs)} paraphrases. Any that changed the meaning? "
          "Delete them from the json, or drop the condition.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-4B", help="local HF model")
    p.add_argument("--api", help="use an API model instead, e.g. gpt-4o-mini")
    p.add_argument("--review", action="store_true", help="print a sample to check")
    p.add_argument("--limit", type=int, help="only the first N test questions")
    a = p.parse_args()
    if a.review:
        review()
    else:
        res = api(a.api) if a.api else local(a.model, a.limit)
        OUT.parent.mkdir(exist_ok=True)
        OUT.write_text(json.dumps(res, indent=2))
        print(f"wrote {len(res)} paraphrases -> {OUT}")
        print("Now run: python scripts/make_paraphrases.py --review")
