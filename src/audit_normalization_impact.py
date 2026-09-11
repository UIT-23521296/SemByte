#!/usr/bin/env python3
"""Compare historical and camera-ready identity policies without writing splits."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

from data_identity import (
    get_normalized_bytecode_hash,
    get_normalized_source_hash,
    normalize_address,
)


HISTORICAL_CBOR = re.compile(
    r"(a165627a7a72305820|a264697066735822)[0-9a-f]+(0029|0032|0033)$"
)


def digest(text: str | None) -> str | None:
    return hashlib.sha256(text.encode("utf-8")).hexdigest() if text else None


def historical_address(value) -> str:
    text = str(value or "").strip().lower()
    return text if text.startswith("0x") else "0x" + text


def historical_bytecode_hash(value) -> str | None:
    text = str(value or "").strip().lower()
    if text.startswith("0x"):
        text = text[2:]
    return digest(HISTORICAL_CBOR.sub("", text))


def historical_source_hash(value) -> str | None:
    text = re.sub(r"/\*.*?\*/", "", str(value or ""), flags=re.DOTALL)
    text = re.sub(r"//.*", "", text)
    text = re.sub(r"\s+", " ", text).strip().lower()
    return digest(text)


def make_split_map(frame, normalizer) -> dict[str, str]:
    result = {}
    for address, split in zip(frame["contracts"], frame["split"]):
        normalized = normalizer(address)
        split = "validation" if split == "val" else str(split)
        if normalized and split in {"train", "validation", "test"}:
            result[normalized] = split
    return result


def clean(records: dict[str, list[dict]]) -> dict[str, set[int]]:
    kept = {"train": {row["row"] for row in records["train"]}, "validation": set(), "test": set()}
    train_keys = {key: set() for key in ("address", "bytecode_hash", "source_hash")}
    for row in records["train"]:
        for key in train_keys:
            if row[key]:
                train_keys[key].add(row[key])
    validation_keys = {key: set() for key in train_keys}
    for row in records["validation"]:
        if any(row[key] and row[key] in train_keys[key] for key in train_keys):
            continue
        kept["validation"].add(row["row"])
        for key in validation_keys:
            if row[key]:
                validation_keys[key].add(row[key])
    for row in records["test"]:
        if any(
            row[key] and (row[key] in train_keys[key] or row[key] in validation_keys[key])
            for key in train_keys
        ):
            continue
        kept["test"].add(row["row"])
    return kept


def overlap(records: dict[str, list[dict]]) -> dict[str, dict[str, int]]:
    indexes = {}
    for split, rows in records.items():
        indexes[split] = {
            key: {row[key] for row in rows if row[key]}
            for key in ("address", "bytecode_hash", "source_hash")
        }
    result = {}
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        result[f"{left}_vs_{right}"] = {
            key: len(indexes[left][key].intersection(indexes[right][key]))
            for key in ("address", "bytecode_hash", "source_hash")
        }
    return result


def main() -> int:
    import pandas as pd
    from datasets import load_from_disk
    from tqdm import tqdm

    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--output", default="results/cr/normalization_impact.json")
    args = parser.parse_args()
    raw_dir = Path(args.raw_dir)
    dataset = load_from_disk(str(raw_dir))["train"]
    split_frame = pd.read_csv(raw_dir / "big-splits.csv")
    split_maps = {
        "historical": make_split_map(split_frame, historical_address),
        "canonical": make_split_map(split_frame, normalize_address),
    }
    policies = {name: defaultdict(list) for name in split_maps}
    differences = {
        "address": 0, "bytecode_hash": 0, "source_hash": 0,
        "missing_source_hash": 0, "canonical_invalid_bytecode": 0,
    }

    for row_number, item in enumerate(tqdm(dataset, desc="Comparing identity policies")):
        bytecode = str(item.get("bytecode") or "")
        if len(bytecode) < 200:
            continue
        source = item.get("source_code")
        historical = {
            "row": row_number,
            "address": historical_address(item.get("address")),
            "bytecode_hash": historical_bytecode_hash(bytecode),
            "source_hash": historical_source_hash(source),
        }
        canonical = {
            "row": row_number,
            "address": normalize_address(item.get("address")),
            "bytecode_hash": get_normalized_bytecode_hash(bytecode),
            "source_hash": get_normalized_source_hash(source),
        }
        for key in ("address", "bytecode_hash", "source_hash"):
            differences[key] += int(historical[key] != canonical[key])
        differences["missing_source_hash"] += int(canonical["source_hash"] is None)
        differences["canonical_invalid_bytecode"] += int(canonical["bytecode_hash"] is None)
        for name, identity in (("historical", historical), ("canonical", canonical)):
            split = split_maps[name].get(identity["address"])
            if split:
                policies[name][split].append(identity)

    kept = {name: clean(records) for name, records in policies.items()}
    report = {
        "raw_rows": len(dataset),
        "identity_differences": differences,
        "policies": {},
        "retention_difference": {},
    }
    for name, records in policies.items():
        report["policies"][name] = {
            "candidate_rows": {split: len(records[split]) for split in ("train", "validation", "test")},
            "preclean_overlap": overlap(records),
            "kept_after_clean": {split: len(kept[name][split]) for split in ("train", "validation", "test")},
        }
    for split in ("train", "validation", "test"):
        report["retention_difference"][split] = {
            "kept_only_historical": len(kept["historical"][split] - kept["canonical"][split]),
            "kept_only_canonical": len(kept["canonical"][split] - kept["historical"][split]),
        }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = [
        "# Normalization impact audit", "",
        "This audit is read-only and does not create or replace dataset splits.", "",
        "| Policy | Train kept | Validation kept | Test kept |", "|---|---:|---:|---:|",
    ]
    for name in ("historical", "canonical"):
        counts = report["policies"][name]["kept_after_clean"]
        lines.append(f"| {name} | {counts['train']:,} | {counts['validation']:,} | {counts['test']:,} |")
    lines.extend(["", "## Row-level retention difference", ""])
    for split, counts in report["retention_difference"].items():
        lines.append(
            f"- {split}: historical-only={counts['kept_only_historical']:,}; "
            f"canonical-only={counts['kept_only_canonical']:,}"
        )
    markdown = output.with_suffix(".md")
    markdown.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"JSON report: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
