#!/usr/bin/env python3
"""Evaluate the camera-ready CodeLlama adapter on held-out block instructions."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
from peft import PeftModel
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


LABELS = (
    "ACCESS_CONTROL",
    "EXTERNAL_CALL",
    "STATE_UPDATE",
    "STATE_READ",
    "ETHER_TRANSFER",
    "SAFE_ARITHMETIC",
    "UNSAFE_ARITHMETIC",
    "CONTROL_FLOW",
    "FALLBACK",
)
LABEL_PATTERN = re.compile(
    r"(?<![A-Z0-9_])(" + "|".join(sorted(LABELS, key=len, reverse=True)) + r")(?![A-Z0-9_])"
)
PROMPT_TEMPLATE = (
    "[INST] Classify the following EVM basic block into one semantic category:\n"
    "{ACCESS_CONTROL, EXTERNAL_CALL, STATE_UPDATE, STATE_READ, ETHER_TRANSFER, "
    "SAFE_ARITHMETIC, UNSAFE_ARITHMETIC, CONTROL_FLOW, FALLBACK}\nOpcodes: "
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed/llm_validation_data_cr.json")
    parser.add_argument("--base-model", default="codellama/CodeLlama-7b-Instruct-hf")
    parser.add_argument("--adapter", default="models/codellama-evm-lora-cr/final")
    parser.add_argument("--output", default="results/cr/llm_heldout_metrics.json")
    parser.add_argument("--errors-output", default="results/cr/llm_heldout_errors.json")
    parser.add_argument("--batch-size", type=int, default=16)
    return parser.parse_args()


def prompt_for(instruction: str) -> str:
    opcode_names = instruction.split(": ", 1)[-1].split()
    # Match the deployed annotation path so fidelity is measured on the exact
    # representation consumed downstream.
    if len(opcode_names) > 128:
        opcode_names = opcode_names[:64] + ["..."] + opcode_names[-64:]
    return f"{PROMPT_TEMPLATE}{' '.join(opcode_names)} [/INST]"


def parse_prediction(text: str) -> str | None:
    match = LABEL_PATTERN.search(text.upper())
    return match.group(1) if match else None


def main() -> int:
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    output = Path(args.output)
    errors_output = Path(args.errors_output)
    for path in (output, errors_output):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite existing evaluation artifact: {path}")

    with open(args.data, "r", encoding="utf-8") as handle:
        rows = json.load(handle)
    if not rows:
        raise ValueError(f"empty held-out dataset: {args.data}")
    invalid_labels = sorted({str(row.get("output")) for row in rows} - set(LABELS))
    if invalid_labels:
        raise ValueError(f"unexpected held-out labels: {invalid_labels}")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    # Decoder-only classification requires preserving the closing [/INST].
    tokenizer.truncation_side = "left"
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=quantization,
        device_map={"": 0},
    )
    model = PeftModel.from_pretrained(base_model, args.adapter)
    model.eval()

    truths: list[str] = []
    predictions: list[str] = []
    errors: list[dict[str, str | int | None]] = []
    unknown_predictions = 0
    for start in tqdm(range(0, len(rows), args.batch_size), desc="Evaluating held-out blocks"):
        batch = rows[start : start + args.batch_size]
        prompts = [prompt_for(str(row["instruction"])) for row in batch]
        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(model.device)
        prompt_length = inputs["input_ids"].shape[1]
        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                max_new_tokens=16,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        generated_texts = tokenizer.batch_decode(generated[:, prompt_length:], skip_special_tokens=True)
        for offset, (row, generated_text) in enumerate(zip(batch, generated_texts)):
            truth = str(row["output"])
            parsed = parse_prediction(generated_text)
            if parsed is None:
                unknown_predictions += 1
            # Keep malformed generations explicitly wrong; silently mapping
            # them to CONTROL_FLOW would inflate that class's accuracy.
            prediction = parsed if parsed is not None else "__UNKNOWN__"
            truths.append(truth)
            predictions.append(prediction)
            if truth != prediction or parsed is None:
                errors.append({
                    "row": start + offset,
                    "instruction": str(row["instruction"]),
                    "true_label": truth,
                    "predicted_label": parsed,
                    "generated_text": generated_text,
                })

    report_dict = classification_report(
        truths,
        predictions,
        labels=list(LABELS),
        output_dict=True,
        zero_division=0,
    )
    report = {
        "data": args.data,
        "adapter": args.adapter,
        "rows": len(rows),
        "accuracy": float(accuracy_score(truths, predictions)),
        "macro_precision": float(report_dict["macro avg"]["precision"]),
        "macro_recall": float(report_dict["macro avg"]["recall"]),
        "macro_f1": float(report_dict["macro avg"]["f1-score"]),
        "unknown_predictions": unknown_predictions,
        "per_class": {label: report_dict[label] for label in LABELS},
        "confusion_matrix_label_order": list(LABELS),
        "confusion_matrix": confusion_matrix(truths, predictions, labels=list(LABELS)).tolist(),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    errors_output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    errors_output.write_text(json.dumps(errors, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Metrics: {output}")
    print(f"Errors: {errors_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
