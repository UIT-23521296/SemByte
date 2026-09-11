#!/usr/bin/env python3
"""Build CFG pickles with deterministic inputs and an explicit failure report."""

from __future__ import annotations

import argparse
import json
import os
import pickle
from multiprocessing import Pool
from pathlib import Path
from typing import Any

from tqdm import tqdm

from cfg_builder import EVMCFGBuilder


def process_contract(task: tuple[dict[str, Any], str]) -> dict[str, Any]:
    contract, output_dir = task
    address = str(contract.get("address", "")).strip()
    result = {"address": address, "status": "failed", "error": None}
    try:
        if not address:
            raise ValueError("missing address")
        output = os.path.join(output_dir, f"{address}.pkl")
        if os.path.exists(output):
            result["status"] = "existing"
            return result
        cfg = EVMCFGBuilder().build_cfg(contract["bytecode"])
        if cfg is None or not cfg.nodes:
            raise ValueError("empty or invalid CFG")
        cfg.graph["address"] = address
        cfg.graph["labels"] = contract["labels"]
        cfg.graph["hash"] = contract.get("bytecode_hash") or contract.get("hash", "")
        cfg.graph["source_hash"] = contract.get("source_hash", "")
        with open(output, "wb") as handle:
            pickle.dump(cfg, handle, protocol=pickle.HIGHEST_PROTOCOL)
        result["status"] = "created"
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))),
        help="worker processes (defaults to SLURM_CPUS_PER_TASK, otherwise 4)",
    )
    parser.add_argument("--allow-failures", action="store_true")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--temporary-shard", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        parser.error("expected --num-shards >= 1 and 0 <= --shard-index < --num-shards")

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(args.input, "r", encoding="utf-8") as handle:
        dataset = json.load(handle)
    total_contracts = len(dataset)
    dataset = dataset[args.shard_index::args.num_shards]
    if args.temporary_shard:
        marker = {
            "sembyte_temporary_cfg_shard": True,
            "input": args.input,
            "num_shards": args.num_shards,
            "shard_index": args.shard_index,
        }
        with (output_dir / ".sembyte_temporary_cfg_shard.json").open("w", encoding="utf-8") as handle:
            json.dump(marker, handle, indent=2)
    tasks = [(contract, str(output_dir)) for contract in dataset]

    results = []
    with Pool(processes=args.workers) as pool:
        iterator = pool.imap_unordered(process_contract, tasks, chunksize=16)
        for result in tqdm(iterator, total=len(tasks), desc=f"Building {output_dir.name} CFGs"):
            results.append(result)

    failures = sorted((row for row in results if row["status"] == "failed"), key=lambda row: row["address"])
    report = {
        "input": args.input,
        "output": args.output,
        "total_manifest_contracts": total_contracts,
        "num_shards": args.num_shards,
        "shard_index": args.shard_index,
        "contracts": len(dataset),
        "created": sum(row["status"] == "created" for row in results),
        "existing": sum(row["status"] == "existing" for row in results),
        "failed": len(failures),
        "failures": failures,
    }
    report_path = output_dir / "build_report.json"
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps({key: value for key, value in report.items() if key != "failures"}, indent=2))
    print(f"Build report: {report_path}")
    if failures and not args.allow_failures:
        raise RuntimeError(f"{len(failures)} contracts failed CFG construction")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
