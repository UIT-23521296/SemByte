#!/usr/bin/env python3
"""Annotate CFG blocks with globally batched, resumable CodeLlama inference."""

from __future__ import annotations

import argparse
import json
import os
import pickle
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


VALID_LABELS = [
    "ACCESS_CONTROL", "EXTERNAL_CALL", "STATE_UPDATE", "STATE_READ",
    "ETHER_TRANSFER", "SAFE_ARITHMETIC", "UNSAFE_ARITHMETIC", "CONTROL_FLOW", "FALLBACK",
]
PROMPT_TEMPLATE = (
    "[INST] Classify the following EVM basic block into one semantic category:\n"
    "{ACCESS_CONTROL, EXTERNAL_CALL, STATE_UPDATE, STATE_READ, ETHER_TRANSFER, "
    "SAFE_ARITHMETIC, UNSAFE_ARITHMETIC, CONTROL_FLOW, FALLBACK}\nOpcodes: "
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dirs", nargs="+", default=["data/cfgs/validation", "data/cfgs/test", "data/cfgs/train"])
    parser.add_argument("--adapter", default="models/codellama-evm-lora-cr/final")
    parser.add_argument("--base-model", default="codellama/CodeLlama-7b-Instruct-hf")
    parser.add_argument("--cache-file", default=None)
    parser.add_argument("--start-pct", "--start_pct", dest="start_pct", type=float, default=0.0)
    parser.add_argument("--end-pct", "--end_pct", dest="end_pct", type=float, default=100.0)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--threshold", type=float, default=0.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--cache-save-every-batches", type=int, default=100)
    return parser.parse_args()


def clean_label(prediction: str) -> str | None:
    upper = prediction.upper()
    exact = "".join(character for character in upper if character.isalnum() or character == "_")
    if exact in VALID_LABELS:
        return exact
    for label in sorted(VALID_LABELS, key=len, reverse=True):
        if label in upper:
            return label
    return None


def opcode_string_for_node(node: dict) -> str:
    opcode_names = [getattr(opcode, "name", str(opcode)) for opcode in node.get("opcodes", [])]
    if len(opcode_names) > 128:
        opcode_names = opcode_names[:64] + ["..."] + opcode_names[-64:]
    return " ".join(opcode_names)


def save_cache(path: Path, cache: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        pickle.dump(cache, handle, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(temporary, path)


def load_models(base_model_name: str, adapter_path: str):
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        quantization_config=quantization,
        device_map={"": 0},
    )
    model = PeftModel.from_pretrained(base_model, adapter_path)
    model.eval()
    return model, tokenizer


def selected_files(args: argparse.Namespace) -> list[Path]:
    selected: list[Path] = []
    for cfg_dir_text in args.dirs:
        cfg_dir = Path(cfg_dir_text)
        if not cfg_dir.is_dir():
            raise FileNotFoundError(cfg_dir)
        all_files = sorted(cfg_dir.glob("*.pkl"))
        start = int(len(all_files) * args.start_pct / 100.0)
        end = int(len(all_files) * args.end_pct / 100.0)
        files = all_files[start:end]
        if args.reverse:
            files.reverse()
        selected.extend(files)
    return selected


def main() -> int:
    args = parse_args()
    if not 0 <= args.start_pct < args.end_pct <= 100:
        raise ValueError("expected 0 <= start-pct < end-pct <= 100")
    if args.batch_size < 1 or args.cache_save_every_batches < 1:
        raise ValueError("batch sizes/checkpoint interval must be positive")

    # Retain compatibility with older stride-based jobs, while the camera-ready
    # array gives each process a physically separate CFG directory.
    stride_index = int(os.environ.get("STRIDE_IDX", "0"))
    total_jobs = int(os.environ.get("TOTAL_JOBS", "1"))
    if not 0 <= stride_index < total_jobs:
        raise ValueError("STRIDE_IDX must be in [0, TOTAL_JOBS)")

    first_dir = Path(args.dirs[0]).name if args.dirs else "all"
    cache_path = Path(args.cache_file or f"data/opcode_cache_cr_{first_dir}_{stride_index}.pkl")
    cache = {}
    if cache_path.exists():
        with cache_path.open("rb") as handle:
            cache = pickle.load(handle)
    initial_cache_entries = len(cache)
    files = selected_files(args)[stride_index::total_jobs]
    print(f"Loaded {initial_cache_entries:,} opcode entries from {cache_path}", flush=True)
    print(f"Selected {len(files):,} CFG files", flush=True)

    report = {
        "adapter": args.adapter,
        "cache": str(cache_path),
        "selected_files": len(files),
        "files": 0,
        "annotated_nodes": 0,
        "initial_cache_entries": initial_cache_entries,
        "newly_inferred_opcodes": 0,
        "final_cache_entries": 0,
        "unknown_predictions": 0,
        "failures": [],
    }
    failed_paths: set[Path] = set()

    # Pass 1: collect unique opcode strings across the entire shard. This is
    # the key throughput optimization: inference batches are now full instead
    # of being reset for every contract.
    uncached: set[str] = set()
    for cfg_path in tqdm(files, desc="Scanning unique opcode strings"):
        try:
            with cfg_path.open("rb") as handle:
                cfg = pickle.load(handle)
            for _, node in cfg.nodes(data=True):
                opcode_string = opcode_string_for_node(node)
                if opcode_string not in cache:
                    uncached.add(opcode_string)
        except Exception as exc:
            failed_paths.add(cfg_path)
            report["failures"].append({
                "phase": "scan", "file": str(cfg_path), "error": f"{type(exc).__name__}: {exc}",
            })

    uncached_list = sorted(uncached)
    report["newly_inferred_opcodes"] = len(uncached_list)
    print(f"Unique uncached opcode strings: {len(uncached_list):,}", flush=True)

    if uncached_list:
        print(f"Loading adapter {args.adapter}", flush=True)
        model, tokenizer = load_models(args.base_model, args.adapter)
        batch_starts = range(0, len(uncached_list), args.batch_size)
        for batch_number, offset in enumerate(
            tqdm(batch_starts, total=(len(uncached_list) + args.batch_size - 1) // args.batch_size,
                 desc="Annotating unique opcode strings"),
            start=1,
        ):
            batch_opcodes = uncached_list[offset : offset + args.batch_size]
            prompts = [f"{PROMPT_TEMPLATE}{opcodes} [/INST]" for opcodes in batch_opcodes]
            inputs = tokenizer(
                prompts, return_tensors="pt", padding=True, truncation=True, max_length=512,
            ).to(model.device)
            prompt_length = inputs["input_ids"].shape[1]
            with torch.inference_mode():
                generated = model.generate(
                    **inputs,
                    max_new_tokens=16,
                    do_sample=False,
                    output_scores=True,
                    return_dict_in_generate=True,
                    pad_token_id=tokenizer.eos_token_id,
                )
            generated_texts = tokenizer.batch_decode(
                generated.sequences[:, prompt_length:], skip_special_tokens=True,
            )
            for index, (opcode_string, prediction) in enumerate(zip(batch_opcodes, generated_texts)):
                confidence = torch.max(F.softmax(generated.scores[0][index], dim=-1)).item()
                label = clean_label(prediction)
                if label is None:
                    report["unknown_predictions"] += 1
                    label = "CONTROL_FLOW"
                if confidence < args.threshold:
                    label = "CONTROL_FLOW"
                cache[opcode_string] = {"label": label, "confidence": confidence}
            if batch_number % args.cache_save_every_batches == 0:
                save_cache(cache_path, cache)
        save_cache(cache_path, cache)

    # Pass 2: apply the completed cache. No model calls occur in this pass.
    for cfg_path in tqdm(files, desc="Applying semantic cache to CFGs"):
        if cfg_path in failed_paths:
            continue
        try:
            with cfg_path.open("rb") as handle:
                cfg = pickle.load(handle)
            for node_id, node in cfg.nodes(data=True):
                opcode_string = opcode_string_for_node(node)
                annotation = cache[opcode_string]
                cfg.nodes[node_id]["semantic_type"] = annotation["label"]
                cfg.nodes[node_id]["confidence"] = annotation["confidence"]
            with cfg_path.open("wb") as handle:
                pickle.dump(cfg, handle, protocol=pickle.HIGHEST_PROTOCOL)
            report["files"] += 1
            report["annotated_nodes"] += len(cfg.nodes)
        except Exception as exc:
            report["failures"].append({
                "phase": "apply", "file": str(cfg_path), "error": f"{type(exc).__name__}: {exc}",
            })

    report["final_cache_entries"] = len(cache)
    report_path = cache_path.with_suffix(cache_path.suffix + ".annotation_report.json")
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps({key: value for key, value in report.items() if key != "failures"}, indent=2), flush=True)
    print(f"Annotation report: {report_path}", flush=True)
    if report["failures"]:
        raise RuntimeError(f"{len(report['failures'])} CFG files failed annotation")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
