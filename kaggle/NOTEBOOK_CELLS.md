# Running this on Kaggle (free T4)

Notebook settings: **Accelerator = GPU T4 x2**, **Internet = On**.
Quota is 30 GPU-hours a week and 12 hours a session; the full run needs about 4.

## Cell 1 - get the code

```python
!git clone https://github.com/<you>/llm-finetune-eval.git /kaggle/working/proj
%cd /kaggle/working/proj
```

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

## Cell 4 - optional: switch the judge on

```python
import os
from kaggle_secrets import UserSecretsClient
os.environ["JUDGE_MODEL"] = "openai/gpt-4o-mini"
os.environ["OPENAI_API_KEY"] = UserSecretsClient().get_secret("OPENAI_API_KEY")
```

Add the key under Add-ons > Secrets first. Roughly 3,600 judged samples at a few
cents per thousand: budget a dollar or two. Without this cell everything still runs,
reporting exact match only.

## Cell 5 - the full study

```python
!chmod +x run_all.sh && ./run_all.sh
```

About 3-4 hours: six LoRA runs plus 28 evaluations. Run it in one session; Kaggle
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
