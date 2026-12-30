# Running this on Kaggle (free T4)

Notebook settings: **Accelerator = GPU T4 x2**, **Internet = On**.
Quota is 30 GPU-hours a week and 12 hours a session; the full run needs about 4.

## Cell 1 - get the code

```python
import os
if os.path.isdir("/kaggle/working/proj"):
    !cd /kaggle/working/proj && git pull
else:
    !git clone https://github.com/riyonsam/llm-finetune-eval.git /kaggle/working/proj
%cd /kaggle/working/proj
!git log --oneline -1
```

The pull branch matters when you re-run inside a session that already cloned:
a plain `git clone` fails there, and you end up running the old code.

If the repo is not on GitHub yet, upload the folder as a Kaggle Dataset instead and
`!cp -r /kaggle/input/<dataset-name>/* /kaggle/working/proj/`.

## Cell 2 - install

```python
!pip install -q -U transformers peft accelerate bitsandbytes trl datasets inspect-ai
```

Qwen3 is ungated, so no Hugging Face token is needed.

## Cell 3 - smoke test on the GPU

```python
!INSPECT_LOG_DIR=results/logs inspect eval evals/pubmedqa.py@clean \
  --model hf/Qwen/Qwen3-1.7B -M enable_thinking=false \
  --max-tokens 8 --max-connections 16 --limit 20
```

Expect well under a minute. If this is slow, a flag is missing.

## Cell 4 - check training runs at all (2 minutes)

```python
!python -m src.train_lora --seed 0 --smoke
```

32 rows, one epoch, saved to `results/smoke/` where the evaluation loop ignores it.
It prints the dtype and GPU first: on a Kaggle T4 expect `dtype=torch.float16,
bf16=False`. Do this before committing three hours - a training crash otherwise
only shows up after the baseline evals have finished.

## Cell 5 - the full study

```python
!chmod +x run_all.sh && ./run_all.sh
```

About 3-4 hours: six LoRA runs plus 21 evaluations (28 with paraphrase).
At 300 samples each eval takes about 6 minutes on a T4. Run it in one session; Kaggle
stops a notebook at 12 hours and only `/kaggle/working` survives.

## Cell 6 - results out

```python
!python analysis/analyse.py results/logs
!zip -qr /kaggle/working/results.zip results/logs results/*.csv
```

Download `results.zip` from the notebook output, then write up locally.

## Watch for

- **Session dies mid-run.** Adapters land in `results/adapters/`, so finished seeds
  survive; restart and the loop skips nothing, it just retrains. Train one seed per
  session if the connection is flaky.
- **Out of memory.** Drop `--max-connections` to 8, or `batch_size` to 2 with
  `grad_accum` 16 in `src/config.py`.
- **`hf/results/adapters/...` fails to load.** The adapter directory needs the
  tokenizer files; `train_lora.py` saves them alongside, so pass the directory, not
  the adapter file.

## Optional - a free local judge (skip on the first full run)

Nothing here costs money. The three scorers that always run (exact, lenient_match,
refused) need no API. If you want a model judge as well, run one on the same GPU:

```python
import os
os.environ["JUDGE_MODEL"] = "hf/Qwen/Qwen3-4B"   # free, same T4, ~2x slower
```

Only worth it once the main runs are done. A 4B judging a 1.7B is a weak judge, and
saying so in the write-up is better than pretending otherwise.

## Optional - paraphrase condition, free (skip on the first full run)

```python
!python scripts/make_paraphrases.py --model Qwen/Qwen3-4B
!python scripts/make_paraphrases.py --review
```

Read the twenty pairs it prints. If several changed the meaning, delete them from
`results/paraphrases.json` or skip the condition - a bad paraphrase set produces a
robustness number that measures the paraphraser, not the model. With the file
present `run_all.sh` picks the condition up automatically; without it, the other
three conditions run and paraphrase is reported as not run.

