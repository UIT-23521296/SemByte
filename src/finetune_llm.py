#!/usr/bin/env python3
"""Fine-tune CodeLlama on the reproducible camera-ready semantic corpus."""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset, DatasetDict
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)


LABELS = (
    "ACCESS_CONTROL, EXTERNAL_CALL, STATE_UPDATE, STATE_READ, ETHER_TRANSFER, "
    "SAFE_ARITHMETIC, UNSAFE_ARITHMETIC, CONTROL_FLOW, FALLBACK"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-data", default="data/processed/llm_train_data_cr.json")
    parser.add_argument("--validation-data", default="data/processed/llm_validation_data_cr.json")
    parser.add_argument("--base-model", default="codellama/CodeLlama-7b-Instruct-hf")
    parser.add_argument("--output-dir", default="models/codellama-evm-lora-cr")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=5)
    return parser.parse_args()


def read_rows(path: str) -> list[dict[str, str]]:
    with open(path, "r", encoding="utf-8") as handle:
        rows = json.load(handle)
    if not rows:
        raise ValueError(f"empty dataset: {path}")
    return rows


def train() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    # A single-process SLURM job must not be mistaken for multi-node training.
    for variable in ("SLURM_NTASKS", "SLURM_LOCALID", "SLURM_PROCID", "SLURM_NODEID"):
        os.environ.pop(variable, None)
    os.environ.setdefault("NCCL_P2P_DISABLE", "1")
    os.environ.setdefault("NCCL_IB_DISABLE", "1")

    train_rows = read_rows(args.train_data)
    validation_rows = read_rows(args.validation_data)
    train_keys = {row["instruction"] for row in train_rows}
    validation_keys = {row["instruction"] for row in validation_rows}
    overlap = train_keys.intersection(validation_keys)
    if overlap:
        raise RuntimeError(f"fine-tuning train/validation leakage: {len(overlap)} instructions")
    print(f"Loading {len(train_rows):,} train and {len(validation_rows):,} held-out examples")
    dataset = DatasetDict(
        train=Dataset.from_list(train_rows),
        validation=Dataset.from_list(validation_rows),
    )

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    prompt_template = (
        "[INST] Classify the following EVM basic block into one semantic category:\n"
        f"{{{LABELS}}}\nOpcodes: "
    )

    def tokenize_function(examples):
        prompts = []
        for instruction, output in zip(examples["instruction"], examples["output"]):
            opcodes = instruction.split(": ", 1)[-1]
            prompts.append(f"{prompt_template}{opcodes} [/INST] {output}")
        tokenized = tokenizer(prompts, truncation=True, max_length=512, padding="max_length")
        tokenized["labels"] = [input_ids.copy() for input_ids in tokenized["input_ids"]]
        return tokenized

    tokenized = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=dataset["train"].column_names,
        desc="Tokenizing",
    )

    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=quantization,
        device_map={"": 0},
        trust_remote_code=True,
    )
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(
        model,
        LoraConfig(
            r=16,
            lora_alpha=32,
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
            lora_dropout=0.05,
            task_type=TaskType.CAUSAL_LM,
        ),
    )
    model.print_trainable_parameters()

    output_dir = Path(args.output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output directory: {output_dir}")
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=4,
        gradient_accumulation_steps=8,
        learning_rate=2e-4,
        num_train_epochs=args.epochs,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=50,
        save_strategy="steps",
        save_steps=50,
        fp16=True,
        report_to="none",
        load_best_model_at_end=True,
        save_total_limit=2,
        ddp_find_unused_parameters=False,
        seed=args.seed,
        data_seed=args.seed,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
    )
    trainer.train()

    final_dir = output_dir / "final"
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"Saved final adapter and tokenizer to {final_dir}")


if __name__ == "__main__":
    train()
