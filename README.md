# Does fine-tuning teach the task, or just the format?

A small, controlled study of what LoRA fine-tuning actually buys on a biomedical QA
task, and of how far an LLM judge agrees with exact-match scoring.

**Status: in progress.** Results below are placeholders until `run_all.sh` has been run.

## Question

Fine-tuning a small model on a QA dataset reliably raises accuracy on that dataset.
How much of that gain is the model learning the task, and how much is it learning the
answer format? This repo measures the difference with matched controls.

## Method

| | |
|---|---|
| Base model | Qwen3-1.7B (Apache 2.0) |
| Adaptation | vanilla LoRA, r=16, all attention and MLP linear layers |
| Data | PubMedQA `pqa_labeled`, fixed 700/300 split, split seed never varies |
| Runs | 3 training seeds, plus 3 matched shuffled-label controls |
| Evaluation | Inspect (UK AISI), 4 conditions, 3 free scorers |

**Conditions.** `clean` (as written) · `paraphrase` (reworded question, same meaning) ·
`distractor` (an unrelated abstract prepended) · `format` (answer options renamed and
reordered).

**Controls.** The shuffled-label run is trained on the same text with permuted answers.
Any gain it shows is format-learning, not knowledge. The gap between the fine-tuned
model and this control is the real effect size.

**Scorers.** Three free, deterministic scorers run on every sample: strict `exact`,
a normalised `lenient_match`, and a `refused` rate for answers that are not a valid
label at all. The gap between strict and lenient measures how much of a score is
output formatting rather than answers. A model judge is supported but off by
default - it costs money and is itself noisy.

## Results

| Condition | Base | Fine-tuned | Shuffled-label control |
|---|---|---|---|
| clean | - | - | - |
| paraphrase | - | - | - |
| distractor | - | - | - |
| format | - | - | - |

Mean +/- sd over 3 seeds. Robustness gap, strict-vs-lenient scoring gap and refusal
rate: see `results/summary.csv`.

## What didn't work

(Write this section honestly. It is the one most readers will trust.)

## Reproduce

```bash
pip install -r requirements.txt
./smoke_test.sh                         # 5 samples locally, proves the wiring
python scripts/make_paraphrases.py      # optional; the condition is skipped without it
./run_all.sh                            # ~3-4 h on one T4
```

### Generation flags that matter

Qwen3 reasons by default and Inspect's HF provider caps generation at 2048 tokens,
so an unflagged run spends thousands of tokens on a one-word answer. Every eval here
passes `-M enable_thinking=false` and `--max-tokens 8`. `--max-connections` is the
batch size: 16 on a GPU, 4 or less on a laptop.

## Layout

```
src/config.py     every hyperparameter, in one place
src/data.py       PubMedQA loading and the four conditions
src/train_lora.py LoRA fine-tune; --shuffle-labels gives the matched control
evals/pubmedqa.py Inspect tasks, one per condition
evals/scorers.py  free scorers: lenient_match, refused
analysis/analyse.py  logs -> results table, robustness gap, judge disagreement
```

## Limitations

One dataset, one model family, one adapter size. Paraphrases are model-generated and
spot-checked, not expert-written. `lenient_match` encodes one person's idea of an
acceptable answer; a different normaliser would move the numbers.
