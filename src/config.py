"""Single place for every knob. Change here, not in the scripts."""
from dataclasses import dataclass, field

BASE_MODEL = "Qwen/Qwen3-1.7B"      # Apache 2.0; fallback: google/gemma-3-1b-it
DATASET    = "qiaojin/PubMedQA"      # config "pqa_labeled" = 1k expert-labelled
SPLIT_SEED = 0                       # fixed: the data split never varies across runs
SEEDS      = [0, 1, 2]               # training seeds (the error bars come from these)

@dataclass
class TrainCfg:
    base_model: str = BASE_MODEL
    seed: int = 0
    shuffle_labels: bool = False     # True = the matched control run
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    # vanilla LoRA on all attention + MLP linear layers (the 2026 default that replicates)
    target_modules: tuple = ("q_proj", "k_proj", "v_proj", "o_proj",
                             "gate_proj", "up_proj", "down_proj")
    lr: float = 2e-4
    epochs: int = 2
    batch_size: int = 4
    grad_accum: int = 8
    max_len: int = 1024
    load_in_4bit: bool = True        # set False if bitsandbytes is unavailable
    smoke: bool = False              # 32 rows, 1 epoch: a two-minute pipeline check
    out_dir: str = "results/adapters"

    @property
    def run_name(self) -> str:
        kind = "control" if self.shuffle_labels else "finetuned"
        return f"{kind}_seed{self.seed}"
