"""Train one LoRA adapter per task against a single shared base model.

Run this on a GPU machine. Everything it produces is deliberately small: at rank
16 across the usual projection modules, each ``adapter_model.safetensors`` is a
few tens of megabytes. That is the first thing to check after training. If an
output directory contains a multi-gigabyte file, the adapter was merged into the
base model and the entire shared-base argument is already lost.

    python train/train_adapters.py --data data --out adapters
    python train/train_adapters.py --data data --out adapters --tasks extract

Only the adapters are uploaded afterwards; the base model is downloaded once by
the serving worker:

    hf upload YOUR_USERNAME/qwen15-lora-extract adapters/extract .
    hf upload YOUR_USERNAME/qwen15-lora-sql     adapters/sql     .
    hf upload YOUR_USERNAME/qwen15-lora-route   adapters/route   .
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
TASKS = ("extract", "sql", "route")

TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]
"""Which parts of the transformer may receive the small updates.

The base weights stay frozen. Widening this list makes the adapter larger and
usually better; it is the main lever on adapter size alongside rank.
"""


def build_lora_config(rank: int, alpha: int, dropout: float):
    from peft import LoraConfig

    return LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=TARGET_MODULES,
    )


def train_one(task: str, data_dir: Path, out_dir: Path, base_model: str,
              rank: int, alpha: int, dropout: float, epochs: float,
              batch_size: int, learning_rate: float, max_length: int) -> Path:
    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer

    dataset_path = data_dir / f"{task}.jsonl"
    if not dataset_path.exists():
        raise FileNotFoundError(f"{dataset_path} is missing; run train/generate_data.py first")

    dataset = load_dataset("json", data_files=str(dataset_path), split="train")
    target = out_dir / task

    config = SFTConfig(
        output_dir=str(target),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        learning_rate=learning_rate,
        max_length=max_length,
        logging_steps=25,
        save_strategy="no",
        report_to=[],
    )
    trainer = SFTTrainer(
        model=base_model,
        args=config,
        train_dataset=dataset,
        peft_config=build_lora_config(rank, alpha, dropout),
    )
    trainer.train()
    trainer.save_model(str(target))
    return target


def report(target: Path) -> None:
    weights = target / "adapter_model.safetensors"
    config = target / "adapter_config.json"
    print(f"{target}")
    print(f"  adapter_config.json       {'present' if config.exists() else 'MISSING'}")
    if weights.exists():
        size_mb = weights.stat().st_size / (1024 * 1024)
        print(f"  adapter_model.safetensors {size_mb:.1f} MB")
        if size_mb > 1024:
            print("  WARNING: this looks like a merged model, not an adapter")
    else:
        print("  adapter_model.safetensors MISSING")


def main(argv: List[str] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default="adapters")
    parser.add_argument("--base-model", default=BASE_MODEL)
    parser.add_argument("--tasks", nargs="+", default=list(TASKS))
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--max-length", type=int, default=512)
    args = parser.parse_args(argv)

    data_dir = Path(args.data)
    out_dir = Path(args.out)
    for task in args.tasks:
        print(f"training {task}")
        target = train_one(
            task=task, data_dir=data_dir, out_dir=out_dir, base_model=args.base_model,
            rank=args.rank, alpha=args.alpha, dropout=args.dropout, epochs=args.epochs,
            batch_size=args.batch_size, learning_rate=args.learning_rate,
            max_length=args.max_length,
        )
        report(target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
