#!/usr/bin/env python3
"""Build a deterministic, provenance-tracked CodeLlama fine-tuning corpus."""

from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import solcx
from solcx.install import select_pragma_version
from pyevmasm import disassemble_all
from tqdm import tqdm

from data_identity import extract_contract_keys, get_normalized_bytecode_hash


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/processed/train.json")
    parser.add_argument("--train-output", default="data/processed/llm_train_data_cr.json")
    parser.add_argument("--validation-output", default="data/processed/llm_validation_data_cr.json")
    parser.add_argument("--manifest-output", default="data/processed/llm_contract_manifest_cr.json")
    parser.add_argument("--summary-output", default="data/processed/llm_corpus_summary_cr.json")
    parser.add_argument("--limit", type=int, default=0, help="0 means all training contracts")
    parser.add_argument("--target-per-class", type=int, default=3000)
    parser.add_argument("--validation-fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", default="data/processed/llm_extraction_checkpoint_cr.pkl")
    parser.add_argument("--checkpoint-every", type=int, default=250)
    parser.add_argument("--solc-preflight-output", default="data/processed/solc_preflight_cr.json")
    parser.add_argument(
        "--max-unsupported-compiler-contracts",
        type=int,
        default=0,
        help="Explicit upper bound for contracts whose exact pragma has no installed compiler",
    )
    return parser.parse_args()


def pragma_constraint(source_code: str) -> str:
    match = re.search(r"pragma\s+solidity\s+([^;]+)", source_code, flags=re.IGNORECASE)
    constraint = match.group(1).strip() if match else "^0.8.20"
    # py-solc-x does not consistently parse npm-style hyphen ranges even
    # though Solidity accepts them. Preserve their inclusive semantics using
    # the equivalent comparator form.
    hyphen_range = re.fullmatch(
        r"(\d+\.\d+\.\d+)\s+-\s+(\d+\.\d+\.\d+)", constraint
    )
    if hyphen_range:
        constraint = f">={hyphen_range.group(1)} <={hyphen_range.group(2)}"
    return constraint


def select_solc(constraint: str) -> str:
    """Select an already-installed compiler satisfying a pragma."""
    version = solcx.set_solc_version_pragma(constraint, check_new=False)
    return str(version)


def compiler_preflight(
    contracts: list[dict[str, Any]], output_path: str, max_unsupported_contracts: int
) -> None:
    installed = solcx.get_installed_solc_versions()
    constraints = Counter(pragma_constraint(str(contract.get("source_code") or "")) for contract in contracts)
    selections = {}
    missing = {}
    for constraint, count in sorted(constraints.items()):
        try:
            selected = select_pragma_version(constraint, installed)
        except Exception as exc:
            missing[constraint] = {"contracts": count, "error": f"{type(exc).__name__}: {exc}"}
            continue
        if selected is None:
            missing[constraint] = {"contracts": count, "error": "no installed compiler satisfies pragma"}
        else:
            selections[constraint] = {"contracts": count, "selected": str(selected)}
    unsupported_contracts = sum(item["contracts"] for item in missing.values())
    within_declared_limit = unsupported_contracts <= max_unsupported_contracts
    report = {
        "installed_versions": [str(version) for version in installed],
        "candidate_contracts": len(contracts),
        "unique_constraints": len(constraints),
        "selections": selections,
        "missing": missing,
        "unsupported_contracts": unsupported_contracts,
        "max_unsupported_compiler_contracts": max_unsupported_contracts,
        "status": (
            "PASS" if not missing else
            "PASS_WITH_DECLARED_UNSUPPORTED" if within_declared_limit else
            "MISSING_COMPILERS"
        ),
        "automatic_installation": False,
    }
    write_json(output_path, report)
    print(json.dumps({
        "installed_versions": report["installed_versions"],
        "candidate_contracts": report["candidate_contracts"],
        "unique_constraints": report["unique_constraints"],
        "missing_constraints": len(missing),
        "unsupported_contracts": unsupported_contracts,
        "status": report["status"],
    }, indent=2))
    if missing and not within_declared_limit:
        raise RuntimeError(
            f"{len(missing)} Solidity pragma constraints affecting {unsupported_contracts} contracts "
            f"have no installed compiler, exceeding the declared allowance of "
            f"{max_unsupported_contracts}; see {output_path}. No compiler was downloaded."
        )
    if missing:
        print(
            f"Continuing with {unsupported_contracts} explicitly declared unsupported contracts; "
            "their extraction failures will remain in the provenance manifest."
        )


def label_block(snippet: str, opcodes: list[str]) -> str:
    snippet = snippet.lower()
    opcodes_text = " ".join(opcodes).upper()

    if any(opcode in opcodes_text for opcode in ("ADD", "SUB", "MUL", "DIV", "EXP", "MOD")):
        if any(key in snippet for key in ("safemath", "require", "assert")) or "REVERT" in opcodes_text:
            return "SAFE_ARITHMETIC"
        return "UNSAFE_ARITHMETIC"
    if any(key in snippet for key in ("onlyowner", "msg.sender", "tx.origin")):
        return "ACCESS_CONTROL"
    if any(opcode in opcodes_text for opcode in ("CALLER", "ORIGIN")):
        return "ACCESS_CONTROL"
    if any(opcode in opcodes_text for opcode in ("CALL", "DELEGATECALL", "STATICCALL")) and not any(
        key in snippet for key in ("msg.value", ".transfer", ".send")
    ):
        return "EXTERNAL_CALL"
    if any(key in snippet for key in ("msg.value", "payable", ".transfer", ".send")) or "CALLVALUE" in opcodes_text:
        return "ETHER_TRANSFER"
    if "SSTORE" in opcodes_text:
        return "STATE_UPDATE"
    if "SLOAD" in opcodes_text:
        return "STATE_READ"
    if any(key in snippet for key in ("fallback", "receive")) or "REVERT" in opcodes_text:
        return "FALLBACK"
    return "CONTROL_FLOW"


def emit_pair(snippet: str, opcodes: list[str]) -> dict[str, str] | None:
    if len(snippet) <= 5 or len(opcodes) < 2:
        return None
    return {
        "instruction": "Classify the following EVM basic block into one semantic category: " + " ".join(opcodes),
        "output": label_block(snippet, opcodes),
    }


def extract_pairs(contract: dict[str, Any]) -> tuple[list[dict[str, str]], dict[str, Any]]:
    source_code = str(contract.get("source_code") or "")
    address, bytecode_hash, source_hash = extract_contract_keys(contract)
    constraint = pragma_constraint(source_code)
    provenance: dict[str, Any] = {
        "address": address,
        "bytecode_hash": bytecode_hash,
        "source_hash": source_hash,
        "pragma": constraint,
        "solc_version": None,
        "compiled_unit": None,
        "compiled_unit_selection": None,
        "status": "failed",
        "raw_pairs": 0,
        "error": None,
    }
    try:
        version = select_solc(constraint)
        provenance["solc_version"] = version
        compiled = solcx.compile_source(source_code, output_values=["bin-runtime", "srcmap-runtime"])
        candidates = [
            (name, artifact)
            for name, artifact in compiled.items()
            if artifact.get("bin-runtime") and artifact.get("srcmap-runtime")
        ]
        if not candidates:
            raise RuntimeError("compiler returned no non-empty runtime bytecode/source map")

        # Prefer the compiled unit that reproduces the deployed runtime.  When
        # compiler settings are unavailable, retain the historical longest-
        # runtime fallback and record that fact explicitly in provenance.
        exact_matches = [
            item for item in candidates
            if get_normalized_bytecode_hash(item[1]["bin-runtime"]) == bytecode_hash
        ]
        if exact_matches:
            compiled_unit, artifact = max(exact_matches, key=lambda item: len(item[1]["bin-runtime"]))
            provenance["compiled_unit_selection"] = "normalized_runtime_hash"
        else:
            compiled_unit, artifact = max(candidates, key=lambda item: len(item[1]["bin-runtime"]))
            provenance["compiled_unit_selection"] = "longest_runtime_fallback"
        provenance["compiled_unit"] = compiled_unit
        instructions = list(disassemble_all(bytes.fromhex(artifact["bin-runtime"])))
        source_map = artifact["srcmap-runtime"].split(";")
        source_bytes = source_code.encode("utf-8")

        pairs: list[dict[str, str]] = []
        last_start = last_length = 0
        current_snippet: str | None = None
        current_opcodes: list[str] = []
        for instruction, source_entry in zip(instructions, source_map):
            fields = source_entry.split(":")
            start = int(fields[0]) if fields and fields[0] else last_start
            length = int(fields[1]) if len(fields) > 1 and fields[1] else last_length
            last_start, last_length = start, length
            snippet = (
                source_bytes[start : start + length].decode("utf-8", errors="ignore")
                if start >= 0 and length >= 0 else ""
            )
            if snippet == current_snippet:
                current_opcodes.append(instruction.name)
                continue
            if current_snippet is not None:
                pair = emit_pair(current_snippet, current_opcodes)
                if pair:
                    pairs.append(pair)
            current_snippet = snippet
            current_opcodes = [instruction.name]

        if current_snippet is not None:
            pair = emit_pair(current_snippet, current_opcodes)
            if pair:
                pairs.append(pair)

        provenance["status"] = "ok"
        provenance["raw_pairs"] = len(pairs)
        return pairs, provenance
    except Exception as exc:
        provenance["error"] = f"{type(exc).__name__}: {exc}"
        return [], provenance


def write_json(path: str, value: Any) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


def save_checkpoint(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        pickle.dump(state, handle, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(temporary, path)


def main() -> int:
    args = parse_args()
    if not 0.0 < args.validation_fraction < 1.0:
        raise ValueError("--validation-fraction must be between 0 and 1")
    if args.target_per_class <= 0:
        raise ValueError("--target-per-class must be positive")
    if args.checkpoint_every <= 0:
        raise ValueError("--checkpoint-every must be positive")
    if args.max_unsupported_compiler_contracts < 0:
        raise ValueError("--max-unsupported-compiler-contracts must be non-negative")

    rng = random.Random(args.seed)
    with open(args.input, "r", encoding="utf-8") as handle:
        contracts = json.load(handle)
    if args.limit > 0:
        contracts = contracts[: args.limit]
    compiler_preflight(
        contracts,
        args.solc_preflight_output,
        args.max_unsupported_compiler_contracts,
    )

    checkpoint_path = Path(args.checkpoint)
    checkpoint_identity = {
        "schema": 1,
        "input": str(Path(args.input).resolve()),
        "contracts": len(contracts),
    }
    votes: dict[str, Counter[str]] = defaultdict(Counter)
    manifest: list[dict[str, Any]] = []
    raw_pair_count = 0
    start_index = 0
    if checkpoint_path.is_file():
        with checkpoint_path.open("rb") as handle:
            state = pickle.load(handle)
        if state.get("identity") != checkpoint_identity:
            raise RuntimeError(f"checkpoint does not match current input: {checkpoint_path}")
        start_index = int(state["processed_contracts"])
        manifest = state["manifest"]
        raw_pair_count = int(state["raw_pair_count"])
        votes.update(state["votes"])
        if start_index != len(manifest) or not 0 <= start_index <= len(contracts):
            raise RuntimeError(f"invalid checkpoint state: {checkpoint_path}")
        print(f"Resuming LLM extraction at contract {start_index:,}/{len(contracts):,}")

    iterator = enumerate(contracts[start_index:], start=start_index)
    for contract_index, contract in tqdm(
        iterator, total=len(contracts), initial=start_index, desc="Extracting semantic blocks",
    ):
        pairs, provenance = extract_pairs(contract)
        manifest.append(provenance)
        raw_pair_count += len(pairs)
        for pair in pairs:
            votes[pair["instruction"]][pair["output"]] += 1
        processed = contract_index + 1
        if processed % args.checkpoint_every == 0:
            save_checkpoint(checkpoint_path, {
                "identity": checkpoint_identity,
                "processed_contracts": processed,
                "manifest": manifest,
                "raw_pair_count": raw_pair_count,
                "votes": dict(votes),
            })

    conflicts = 0
    unique_rows: list[dict[str, str]] = []
    for instruction, counts in votes.items():
        conflicts += int(len(counts) > 1)
        # Stable alphabetical tie-breaking makes the corpus reproducible.
        best_label = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0]
        unique_rows.append({"instruction": instruction, "output": best_label})

    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in unique_rows:
        grouped[row["output"]].append(row)

    missing_labels = [label for label in LABELS if not grouped[label]]
    if missing_labels:
        raise RuntimeError(f"no examples were generated for labels: {missing_labels}")

    train_rows: list[dict[str, str]] = []
    validation_rows: list[dict[str, str]] = []
    unique_distribution = {label: len(grouped[label]) for label in LABELS}
    for label in LABELS:
        rows = sorted(grouped[label], key=lambda row: row["instruction"])
        rng.shuffle(rows)
        validation_count = max(1, round(len(rows) * args.validation_fraction))
        validation_count = min(validation_count, len(rows) - 1) if len(rows) > 1 else 1
        held_out = rows[:validation_count]
        available = rows[validation_count:]
        if not available:
            raise RuntimeError(f"label {label} has no training examples after the held-out split")
        validation_rows.extend(held_out)
        if len(available) >= args.target_per_class:
            train_rows.extend(rng.sample(available, args.target_per_class))
        else:
            train_rows.extend(available)
            train_rows.extend(rng.choices(available, k=args.target_per_class - len(available)))

    rng.shuffle(train_rows)
    rng.shuffle(validation_rows)
    train_instructions = {row["instruction"] for row in train_rows}
    validation_instructions = {row["instruction"] for row in validation_rows}
    if train_instructions.intersection(validation_instructions):
        raise AssertionError("fine-tuning train/validation instruction leakage detected")

    summary = {
        "seed": args.seed,
        "candidate_contracts": len(contracts),
        "contributing_contracts": sum(row["status"] == "ok" and row["raw_pairs"] > 0 for row in manifest),
        "failed_contracts": sum(row["status"] != "ok" for row in manifest),
        "raw_block_pairs": raw_pair_count,
        "unique_instructions": len(unique_rows),
        "conflicting_instructions": conflicts,
        "unique_distribution": unique_distribution,
        "target_per_class": args.target_per_class,
        "fine_tune_train_rows": len(train_rows),
        "fine_tune_validation_rows": len(validation_rows),
    }
    write_json(args.train_output, train_rows)
    write_json(args.validation_output, validation_rows)
    write_json(args.manifest_output, manifest)
    write_json(args.summary_output, summary)
    checkpoint_path.unlink(missing_ok=True)
    print(json.dumps(summary, indent=2))
    print(f"Training corpus: {args.train_output}")
    print(f"Held-out corpus: {args.validation_output}")
    print(f"Contract provenance: {args.manifest_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
