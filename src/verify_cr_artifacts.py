#!/usr/bin/env python3
"""Fail-fast integrity checks before camera-ready GNN training."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import torch


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--cfg-dir", default="data/cfgs")
    parser.add_argument("--shard-dir", default="data/processed/cr_shards")
    parser.add_argument("--audit-report", default="results/cr/audit/llm_gnn_overlap_report.json")
    args = parser.parse_args()
    processed = Path(args.processed_dir)
    cfg_root = Path(args.cfg_dir)
    shard_root = Path(args.shard_dir)

    audit = load_json(Path(args.audit_report))
    if audit.get("status") != "PASS":
        raise RuntimeError(f"LLM/GNN audit status is {audit.get('status')!r}, expected PASS")
    if audit.get("llm_holdout", {}).get("instruction_overlap") != 0:
        raise RuntimeError("CodeLlama train/held-out instruction overlap is non-zero")

    llm_train = load_json(processed / "llm_train_data_cr.json")
    label_counts = Counter(row["output"] for row in llm_train)
    if len(label_counts) != 9 or set(label_counts.values()) != {3000}:
        raise RuntimeError(f"expected 3,000 rows for each of nine labels, got {dict(label_counts)}")

    split_shards = {
        "train": ("train_*.pt", 6),
        "validation": ("validation_*.pt", 1),
        "test": ("test_*.pt", 1),
    }
    frozen_manifests = load_json(processed / "manifest_provenance_cr.json")
    summary = {"llm_train_rows": len(llm_train), "llm_label_counts": dict(label_counts), "splits": {}}
    for split, (pattern, expected_shards) in split_shards.items():
        manifest = load_json(processed / f"{split}.json")
        shard_paths = sorted(shard_root.glob(pattern))
        if len(shard_paths) != expected_shards:
            raise RuntimeError(
                f"{split}: expected {expected_shards} shards matching {pattern}, "
                f"found {len(shard_paths)}"
            )
        frozen = frozen_manifests["splits"][split]
        manifest_path = processed / f"{split}.json"
        if frozen["rows"] != len(manifest) or frozen["sha256"] != sha256_file(manifest_path):
            raise RuntimeError(f"{split}: manifest SHA-256/row count differs from frozen provenance")
        addresses = []
        packaged_total = 0
        for shard_path in shard_paths:
            report_path = Path(str(shard_path) + ".build_report.json")
            shard_report = load_json(report_path)
            if shard_report["failures"]:
                raise RuntimeError(f"{split}: packaging failures in {shard_path}")
            if shard_report["saved_graphs"] != shard_report["input_cfgs"]:
                raise RuntimeError(f"{split}: incomplete graph packaging in {shard_path}")
            if shard_report["temporary_cfgs_deleted"] != shard_report["input_cfgs"]:
                raise RuntimeError(f"{split}: temporary CFG cleanup was incomplete for {shard_path}")
            graphs = torch.load(shard_path, weights_only=False, mmap=True)
            if len(graphs) != shard_report["saved_graphs"]:
                raise RuntimeError(f"{split}: report/data count mismatch in {shard_path}")
            packaged_total += len(graphs)
            for index, graph in enumerate(graphs):
                if graph.x.ndim != 2 or graph.x.shape[1] != 89:
                    raise RuntimeError(
                        f"{split} {shard_path.name} graph {index}: "
                        f"invalid feature shape {tuple(graph.x.shape)}"
                    )
                if graph.y.shape[-1] != 4:
                    raise RuntimeError(
                        f"{split} {shard_path.name} graph {index}: "
                        f"invalid label shape {tuple(graph.y.shape)}"
                    )
                address = str(getattr(graph, "address", ""))
                if not address:
                    raise RuntimeError(
                        f"{split} {shard_path.name} graph {index}: missing address provenance"
                    )
                addresses.append(address)
            del graphs
        if len(manifest) != packaged_total:
            raise RuntimeError(
                f"{split}: count mismatch manifest={len(manifest)}, graphs={packaged_total}"
            )
        if len(addresses) != len(set(addresses)):
            raise RuntimeError(f"{split}: duplicate graph addresses detected")
        manifest_addresses = [str(row.get("address", "")) for row in manifest]
        if set(addresses) != set(manifest_addresses):
            raise RuntimeError(f"{split}: shard graph membership differs from frozen manifest")
        summary["splits"][split] = {
            "manifest": len(manifest),
            "graphs": packaged_total,
            "shards": [path.name for path in shard_paths],
        }

    output = processed / "camera_ready_integrity_report.json"
    with output.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"Integrity report: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
