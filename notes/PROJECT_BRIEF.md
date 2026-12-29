# Project brief - LLM fine-tuning + evaluation (started 28 Dec 2026)

## Why this project
Across 239 recorded requirement gaps in the job tracker, LLM training/fine-tuning/
evaluation is the single most common blocker: about 39 postings across 16 employers,
27 of them blocked or capped. Agents/evaluation frameworks are second (27 at 13).
This project removes both in one piece of work, and produces a public output of the
kind Anthropic Fellows and Basecamp Research ask for.

## What it must prove
1. I can fine-tune an open model and report the result with error bars.
2. I can build an evaluation in Inspect that someone else can run.
3. I measure honestly: matched controls, multiple seeds, negative results reported.

## Plan (started 28 Dec, compressed from the original 6 days)
| Day | Work | Done |
|---|---|---|
| 28 Dec | Install, baseline eval of the base model on `clean`. No training. | [ ] |
| 29 Dec | One LoRA run end to end, seed 0. Prove the pipeline. | [ ] |
| 30 Dec | Seeds 1-2 + the three shuffled-label controls. | [ ] |
| 31 Dec | Perturbation conditions + judge-vs-exact comparison. | [ ] |
| 1-2 Jan | Analysis, plots, failure cases. | [ ] |
| 3 Jan | README as a short report, clean repo, 3-minute screen recording. | [ ] |

Minimum viable version if time runs short: baseline + one fine-tune + 3 seeds +
2 perturbation conditions. That still earns every CV line below.

## Compute
Kaggle (free T4, 30 h/week) or Colab. LoRA on 1.7B in 4-bit fits in 16 GB.
No university cluster access assumed.

## CV lines this earns (only once the runs exist)
- Fine-tuned Qwen3-1.7B with LoRA across 3 seeds with matched shuffled-label controls
- Built an evaluation suite in Inspect (UK AISI) covering clean, paraphrased,
  distractor and format-perturbed conditions
- Measured agreement between LLM-judge and exact-match scoring

## Rules for this repo
- Never report a single run. Mean and sd over seeds, always.
- If a condition can't be run (e.g. no paraphrases), it is skipped loudly, never
  silently substituted.
- The "what didn't work" section gets written, not dropped.
