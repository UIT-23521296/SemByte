#!/usr/bin/env python3
"""Audit leakage between the CodeLlama distillation corpus and GNN splits.

This script is intentionally CPU-only.  Run it before fine-tuning or GNN
training; an A100 is not required.  It compares the contracts used to create
the LLM corpus with the JSON manifests used to build the GNN graphs.

Exit codes:
  0: no overlap with GNN validation/test
  1: leakage (or conflicting duplicate LLM instructions) was found
  2: invalid/missing input
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable
from data_identity import extract_contract_keys


def contract_keys(contract: dict[str, Any]) -> dict[str, str | None]:
    address, bytecode_hash, source_hash = extract_contract_keys(contract)
    return {
        "address": address,
        "bytecode_hash": bytecode_hash,
        "source_hash": source_hash,
    }


def load_json_list(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list) or any(not isinstance(row, dict) for row in data):
        raise ValueError(f"{path} must contain a JSON array of objects")
    return data


def build_index(rows: Iterable[dict[str, Any]]) -> dict[str, dict[str, list[int]]]:
    index: dict[str, dict[str, list[int]]] = {
        "address": defaultdict(list),
        "bytecode_hash": defaultdict(list),
        "source_hash": defaultdict(list),
    }
    for row_number, row in enumerate(rows):
        for key_type, value in contract_keys(row).items():
            if value is not None:  # Never index hashes of missing fields.
                index[key_type][value].append(row_number)
    return index


def compare_indexes(
    left: dict[str, dict[str, list[int]]],
    right: dict[str, dict[str, list[int]]],
    example_limit: int,
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key_type in ("address", "bytecode_hash", "source_hash"):
        common = sorted(set(left[key_type]) & set(right[key_type]))
        result[key_type] = {
            "unique_overlap": len(common),
            "left_rows_affected": sum(len(left[key_type][key]) for key in common),
            "right_rows_affected": sum(len(right[key_type][key]) for key in common),
            "examples": common[:example_limit],
        }
    result["has_overlap"] = any(
        result[key]["unique_overlap"] > 0
        for key in ("address", "bytecode_hash", "source_hash")
    )
    return result


def overlaps_reference(row: dict[str, Any], reference: dict[str, dict[str, list[int]]]) -> bool:
    """Return True when a row matches the reference on any non-empty key."""
    return any(
        value is not None and value in reference[key_type]
        for key_type, value in contract_keys(row).items()
    )


def audit_llm_pairs(rows: list[dict[str, Any]]) -> dict[str, Any]:
    pair_counts: Counter[tuple[str, str]] = Counter()
    labels_by_instruction: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        instruction = str(row.get("instruction", "")).strip()
        output = str(row.get("output", "")).strip()
        pair_counts[(instruction, output)] += 1
        labels_by_instruction[instruction].add(output)

    duplicate_rows = sum(count - 1 for count in pair_counts.values() if count > 1)
    conflicting = {
        instruction: sorted(labels)
        for instruction, labels in labels_by_instruction.items()
        if len(labels) > 1
    }
    return {
        "rows": len(rows),
        "unique_exact_pairs": len(pair_counts),
        "duplicate_rows": duplicate_rows,
        "duplicate_fraction": duplicate_rows / len(rows) if rows else 0.0,
        "conflicting_instruction_count": len(conflicting),
        "conflicting_examples": dict(list(conflicting.items())[:10]),
        "note": (
            "Exact copies are expected only inside the oversampled training corpus; "
            "the held-out corpus is audited separately."
            if duplicate_rows else None
        ),
    }


def audit_llm_holdout(train_rows: list[dict[str, Any]], validation_rows: list[dict[str, Any]]) -> dict[str, Any]:
    train_instructions = {str(row.get("instruction", "")).strip() for row in train_rows}
    validation_instructions = {str(row.get("instruction", "")).strip() for row in validation_rows}
    common = sorted(train_instructions.intersection(validation_instructions))
    return {
        "train_rows": len(train_rows),
        "validation_rows": len(validation_rows),
        "instruction_overlap": len(common),
        "examples": common[:10],
    }


def markdown(report: dict[str, Any]) -> str:
    lines = [
        "# CodeLlama–GNN leakage audit",
        "",
        "The LLM source manifest is compared against the manifests used to build GNN graphs.",
        "A match on any valid address, normalized runtime-bytecode hash, or normalized source hash counts as leakage.",
        "",
        "| Comparison | Address | Bytecode hash | Source hash | Status |",
        "|---|---:|---:|---:|---|",
    ]
    for split, stats in report["comparisons"].items():
        status = "LEAK" if stats["has_overlap"] else "OK"
        lines.append(
            f"| LLM source vs GNN {split} | {stats['address']['unique_overlap']} | "
            f"{stats['bytecode_hash']['unique_overlap']} | "
            f"{stats['source_hash']['unique_overlap']} | **{status}** |"
        )
    llm = report.get("llm_pairs")
    if llm:
        lines.extend([
            "",
            "## Fine-tune JSON",
            "",
            f"- Rows: {llm['rows']:,}",
            f"- Exact duplicate rows: {llm['duplicate_rows']:,} ({llm['duplicate_fraction']:.2%})",
            f"- Instructions with conflicting labels: {llm['conflicting_instruction_count']:,}",
        ])
        if llm["note"]:
            lines.append(f"- Note: {llm['note']}")
    holdout = report.get("llm_holdout")
    if holdout:
        lines.extend([
            f"- Held-out rows: {holdout['validation_rows']:,}",
            f"- Train/held-out instruction overlap: {holdout['instruction_overlap']:,}",
        ])
    lines.extend(["", f"Final status: **{report['status']}**", ""])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--llm-source", default=None,
                        help="Contract manifest used to extract LLM pairs (default: DATA_DIR/train.json)")
    parser.add_argument(
        "--llm-source-limit", type=int, default=None,
        help="Use only the first N LLM-source contracts (e.g. 75944 to reproduce prepare_llm_data_server.py)",
    )
    parser.add_argument("--llm-data", default=None,
                        help="Fine-tune instruction JSON (default: DATA_DIR/llm_fine_tune_data_v5.json)")
    parser.add_argument("--llm-validation-data", default=None,
                        help="Held-out fine-tune JSON used only for CodeLlama validation")
    parser.add_argument("--gnn-train", default=None)
    parser.add_argument("--gnn-validation", default=None)
    parser.add_argument("--gnn-test", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--example-limit", type=int, default=20)
    parser.add_argument("--require-llm-data", action="store_true")
    parser.add_argument(
        "--write-clean-eval",
        action="store_true",
        help="Write validation_no_llm_leak.json and test_no_llm_leak.json",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    paths = {
        "llm_source": Path(args.llm_source) if args.llm_source else data_dir / "train.json",
        "train": Path(args.gnn_train) if args.gnn_train else data_dir / "train.json",
        "validation": Path(args.gnn_validation) if args.gnn_validation else data_dir / "validation.json",
        "test": Path(args.gnn_test) if args.gnn_test else data_dir / "test.json",
    }
    llm_data_path = Path(args.llm_data) if args.llm_data else data_dir / "llm_fine_tune_data_v5.json"
    llm_validation_path = Path(args.llm_validation_data) if args.llm_validation_data else None
    output_dir = Path(args.output_dir) if args.output_dir else data_dir

    try:
        # LLM source and GNN train normally point to the same 3+ GB file. Cache
        # by resolved path so it is parsed and held in memory only once.
        loaded_by_path: dict[Path, list[dict[str, Any]]] = {}
        manifests: dict[str, list[dict[str, Any]]] = {}
        for name, path in paths.items():
            cache_key = path.resolve()
            if cache_key not in loaded_by_path:
                loaded_by_path[cache_key] = load_json_list(path)
            manifests[name] = loaded_by_path[cache_key]
        if args.require_llm_data and not llm_data_path.is_file():
            raise FileNotFoundError(llm_data_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    llm_source_rows = manifests["llm_source"]
    if args.llm_source_limit is not None:
        if args.llm_source_limit <= 0:
            print("ERROR: --llm-source-limit must be positive", file=sys.stderr)
            return 2
        llm_source_rows = llm_source_rows[:args.llm_source_limit]
    llm_index = build_index(llm_source_rows)
    comparisons = {
        split: compare_indexes(llm_index, build_index(manifests[split]), args.example_limit)
        for split in ("train", "validation", "test")
    }

    # Train overlap is expected: the same train.json normally drives both models.
    eval_leak = comparisons["validation"]["has_overlap"] or comparisons["test"]["has_overlap"]
    report: dict[str, Any] = {
        "status": "LEAKAGE_DETECTED" if eval_leak else "PASS",
        "inputs": {name: str(path) for name, path in paths.items()} | {
            "llm_data": str(llm_data_path),
            "llm_validation_data": str(llm_validation_path) if llm_validation_path else None,
        },
        "row_counts": {name: len(rows) for name, rows in manifests.items()},
        "effective_llm_source_rows": len(llm_source_rows),
        "comparisons": comparisons,
        "notes": [
            "LLM-vs-GNN train overlap is expected and is not a test leak.",
            "Cross-stage leakage is audited conservatively using every contract in the recorded LLM source manifest.",
        ],
    }
    if llm_data_path.is_file():
        try:
            report["llm_pairs"] = audit_llm_pairs(load_json_list(llm_data_path))
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
    if llm_validation_path:
        try:
            train_pairs = load_json_list(llm_data_path)
            validation_pairs = load_json_list(llm_validation_path)
            report["llm_holdout"] = audit_llm_holdout(train_pairs, validation_pairs)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
    if report.get("llm_pairs", {}).get("conflicting_instruction_count", 0):
        report["status"] = "LEAKAGE_OR_LABEL_CONFLICT_DETECTED"
    if report.get("llm_holdout", {}).get("instruction_overlap", 0):
        report["status"] = "LEAKAGE_OR_LABEL_CONFLICT_DETECTED"

    output_dir.mkdir(parents=True, exist_ok=True)
    if args.write_clean_eval:
        clean_counts: dict[str, dict[str, int]] = {}
        for split in ("validation", "test"):
            clean_rows = [row for row in manifests[split] if not overlaps_reference(row, llm_index)]
            clean_path = output_dir / f"{split}_no_llm_leak.json"
            clean_path.write_text(
                json.dumps(clean_rows, ensure_ascii=False), encoding="utf-8"
            )
            clean_counts[split] = {
                "before": len(manifests[split]),
                "after": len(clean_rows),
                "removed": len(manifests[split]) - len(clean_rows),
            }
            print(
                f"Clean {split}: {len(manifests[split]):,} -> {len(clean_rows):,}; "
                f"wrote {clean_path}"
            )
        report["clean_eval"] = clean_counts
    json_path = output_dir / "llm_gnn_overlap_report.json"
    md_path = output_dir / "llm_gnn_overlap_report.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(markdown(report), encoding="utf-8")
    print(markdown(report))
    print(f"JSON report: {json_path}")
    print(f"Markdown report: {md_path}")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
