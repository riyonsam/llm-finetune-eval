"""LoRA fine-tune of a small open model on PubMedQA.

  python -m src.train_lora --seed 0
  python -m src.train_lora --seed 0 --shuffle-labels     # matched control

Every run writes results/adapters/<run_name>/ plus a run_meta.json recording the
exact config, so a result can always be traced back to how it was produced.
"""
from __future__ import annotations
import argparse, json, os, random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          DataCollatorForLanguageModeling, Trainer, TrainingArguments)

from .config import TrainCfg
from .data import load_splits, training_rows


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main(cfg: TrainCfg) -> None:
    set_seed(cfg.seed)
    train_rows, _ = load_splits()
    texts = training_rows(train_rows, shuffle_labels=cfg.shuffle_labels, seed=cfg.seed)
    ds = Dataset.from_list(texts)

    tok = AutoTokenizer.from_pretrained(cfg.base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    kw = {"dtype": torch.bfloat16, "device_map": "auto"}
    if cfg.load_in_4bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(cfg.base_model, **kw)
    model = get_peft_model(model, LoraConfig(
        r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
        target_modules=list(cfg.target_modules), task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    ds = ds.map(lambda b: tok(b["text"], truncation=True, max_length=cfg.max_len),
                batched=True, remove_columns=["text"])

    out = Path(cfg.out_dir) / cfg.run_name
    trainer = Trainer(
        model=model, train_dataset=ds,
        data_collator=DataCollatorForLanguageModeling(tok, mlm=False),
        args=TrainingArguments(
            output_dir=str(out), seed=cfg.seed,
            per_device_train_batch_size=cfg.batch_size,
            gradient_accumulation_steps=cfg.grad_accum,
            num_train_epochs=cfg.epochs, learning_rate=cfg.lr,
            lr_scheduler_type="cosine", warmup_ratio=0.03,
            logging_steps=10, save_strategy="no", bf16=True, report_to=[]),
    )
    trainer.train()
    model.save_pretrained(out); tok.save_pretrained(out)
    (out / "run_meta.json").write_text(json.dumps(asdict(cfg), indent=2, default=str))
    print(f"saved -> {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shuffle-labels", action="store_true")
    p.add_argument("--no-4bit", action="store_true")
    a = p.parse_args()
    main(TrainCfg(seed=a.seed, shuffle_labels=a.shuffle_labels, load_in_4bit=not a.no_4bit))
