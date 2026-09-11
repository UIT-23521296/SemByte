#!/usr/bin/env python3
"""Pack annotated SemByte CFGs into deterministic PyG datasets."""

from __future__ import annotations

import argparse
import json
import os
import time
import pickle
from pathlib import Path

import networkx as nx
import numpy as np
import torch
from torch_geometric.data import Data
from tqdm import tqdm


SEMANTIC_TYPES = [
    "ACCESS_CONTROL", "EXTERNAL_CALL", "STATE_UPDATE", "STATE_READ",
    "ETHER_TRANSFER", "SAFE_ARITHMETIC", "UNSAFE_ARITHMETIC", "CONTROL_FLOW", "FALLBACK",
]
TYPE_MAP = {name: index for index, name in enumerate(SEMANTIC_TYPES)}


def process_edges(cfg: nx.DiGraph) -> nx.DiGraph:
    """Add the two edge types used by the paper without slot inference.

    Control-flow edges have type 0.  A type-1 storage-interaction edge joins
    every distinct SSTORE-containing block to every SLOAD-containing block
    when that ordered pair is not already a CFG edge.
    """
    block_ids = sorted(cfg.nodes())
    for block_id in block_ids:
        opcodes = cfg.nodes[block_id].get("opcodes", [])
        if not opcodes:
            continue
        if opcodes[-1].name in {"JUMP", "JUMPI"}:
            for opcode in reversed(opcodes[:-1]):
                if opcode.name.startswith("PUSH"):
                    try:
                        destination = int(opcode.operand)
                        if destination in cfg:
                            cfg.add_edge(block_id, destination, edge_type=0)
                    except (TypeError, ValueError):
                        pass
                    break

    sstore_blocks: list[int] = []
    sload_blocks: list[int] = []
    for block_id in block_ids:
        names = {opcode.name for opcode in cfg.nodes[block_id].get("opcodes", [])}
        if "SSTORE" in names:
            sstore_blocks.append(block_id)
        if "SLOAD" in names:
            sload_blocks.append(block_id)
    for source in sstore_blocks:
        for destination in sload_blocks:
            if source != destination and not cfg.has_edge(source, destination):
                cfg.add_edge(source, destination, edge_type=1)
    return cfg


def convert_cfg_to_pyg(cfg_path: str) -> Data:
    with open(cfg_path, "rb") as handle:
        cfg = pickle.load(handle)
    cfg = process_edges(cfg)
    if not cfg.nodes:
        raise ValueError("empty CFG")

    node_mapping = {node_id: index for index, node_id in enumerate(cfg.nodes())}
    node_features = []
    type_ids = []
    confidences = []
    for node_id in cfg.nodes():
        node = cfg.nodes[node_id]
        features = node.get("features")
        if features is None:
            raise ValueError(f"node {node_id} has no feature vector")
        features = np.asarray(features, dtype=np.float32)
        if features.shape != (89,):
            raise ValueError(f"node {node_id} feature shape is {features.shape}, expected (89,)")
        semantic_type = node.get("semantic_type")
        if semantic_type not in TYPE_MAP:
            raise ValueError(f"node {node_id} has invalid semantic type: {semantic_type!r}")
        if "confidence" not in node:
            raise ValueError(f"node {node_id} has no semantic confidence")
        confidence = float(node["confidence"])
        if not 0.0 <= confidence <= 1.0:
            raise ValueError(f"node {node_id} confidence is outside [0, 1]: {confidence}")
        node_features.append(features * confidence)
        type_ids.append(TYPE_MAP[semantic_type])
        confidences.append(confidence)

    sources, destinations, edge_types = [], [], []
    for source, destination, edge in cfg.edges(data=True):
        sources.append(node_mapping[source])
        destinations.append(node_mapping[destination])
        edge_types.append(int(edge.get("edge_type", 0)))
    edge_index = (
        torch.tensor([sources, destinations], dtype=torch.long)
        if sources else torch.empty((2, 0), dtype=torch.long)
    )
    edge_type = torch.tensor(edge_types, dtype=torch.long) if edge_types else torch.empty((0,), dtype=torch.long)
    labels = cfg.graph.get("labels")
    if not isinstance(labels, (list, tuple)) or len(labels) != 4:
        raise ValueError(f"invalid graph labels: {labels!r}")

    return Data(
        x=torch.tensor(np.asarray(node_features), dtype=torch.float),
        edge_index=edge_index,
        edge_type=edge_type,
        y=torch.tensor(labels, dtype=torch.float).unsqueeze(0),
        type_ids=torch.tensor(type_ids, dtype=torch.long),
        confidence=torch.tensor(confidences, dtype=torch.float),
        address=str(cfg.graph.get("address", "")),
        contract_hash=str(cfg.graph.get("hash", "")),
    )


def build_dataset(
    input_dir: str,
    output_file: str,
    strict: bool = True,
    delete_input_cfgs: bool = False,
) -> dict:
    files = sorted(file for file in os.listdir(input_dir) if file.endswith(".pkl"))
    dataset = []
    failures = []
    for filename in tqdm(files, desc=f"Packing {Path(input_dir).name}"):
        path = os.path.join(input_dir, filename)
        try:
            dataset.append(convert_cfg_to_pyg(path))
        except Exception as exc:
            failures.append({"file": filename, "error": f"{type(exc).__name__}: {exc}"})

    output = Path(output_file)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dataset, output)
    report = {
        "input_dir": input_dir,
        "input_cfgs": len(files),
        "saved_graphs": len(dataset),
        "failures": failures,
        "output": output_file,
        "temporary_cfgs_deleted": 0,
    }
    report_path = output.with_suffix(output.suffix + ".build_report.json")
    if strict and failures:
        with report_path.open("w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
        raise RuntimeError(f"{len(failures)} CFGs failed conversion; see {report_path}")
    if delete_input_cfgs:
        input_path = Path(input_dir).resolve()
        allowed_root = (Path.cwd() / "data" / "cfgs_cr_shards").resolve()
        try:
            input_path.relative_to(allowed_root)
        except ValueError as exc:
            raise RuntimeError(f"refusing to delete CFGs outside {allowed_root}: {input_path}") from exc
        marker_path = input_path / ".sembyte_temporary_cfg_shard.json"
        if not marker_path.is_file():
            raise RuntimeError(f"temporary-shard marker is missing: {marker_path}")
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        if marker.get("sembyte_temporary_cfg_shard") is not True:
            raise RuntimeError(f"invalid temporary-shard marker: {marker_path}")
        for filename in files:
            (input_path / filename).unlink()
        report["temporary_cfgs_deleted"] = len(files)
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(f"Saved {len(dataset):,}/{len(files):,} graphs to {output_file}")
    print(f"Build report: {report_path}")
    return report


def merge_shards(shard_files: list[str], output_file: str, manifest_order: str | None = None) -> dict:
    paths = sorted(Path(path) for path in shard_files)
    if not paths:
        raise ValueError("no shard files were provided")
    merged = []
    shard_counts = {}
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
        size_gib = path.stat().st_size / (1024 ** 3)
        started = time.monotonic()
        print(f"Loading shard {path} ({size_gib:.2f} GiB) with mmap...", flush=True)
        graphs = torch.load(path, weights_only=False, mmap=True)
        shard_counts[str(path)] = len(graphs)
        merged.extend(graphs)
        print(
            f"Loaded {len(graphs):,} graphs from {path} in "
            f"{time.monotonic() - started:.1f}s; accumulated={len(merged):,}",
            flush=True,
        )
    addresses = [str(getattr(graph, "address", "")) for graph in merged]
    if any(not address for address in addresses):
        raise RuntimeError("one or more shard graphs have no address provenance")
    if len(addresses) != len(set(addresses)):
        raise RuntimeError("duplicate addresses detected while merging graph shards")
    if manifest_order:
        print(f"Loading merge-order manifest {manifest_order}...", flush=True)
        with open(manifest_order, "r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        ordered_addresses = [str(row.get("address", "")) for row in manifest]
        if len(ordered_addresses) != len(set(ordered_addresses)):
            raise RuntimeError(f"duplicate addresses in merge-order manifest: {manifest_order}")
        by_address = {str(graph.address): graph for graph in merged}
        missing = [address for address in ordered_addresses if address not in by_address]
        extra = sorted(set(by_address).difference(ordered_addresses))
        if missing or extra:
            raise RuntimeError(
                f"graph/manifest mismatch while merging: missing={len(missing)}, extra={len(extra)}"
            )
        merged = [by_address[address] for address in ordered_addresses]
        print(f"Applied manifest order to {len(merged):,} graphs", flush=True)
    output = Path(output_file)
    output.parent.mkdir(parents=True, exist_ok=True)
    print(f"Saving merged dataset to {output}...", flush=True)
    torch.save(merged, output)
    report = {
        "input_shards": shard_counts,
        "shards": len(paths),
        "saved_graphs": len(merged),
        "output": output_file,
        "manifest_order": manifest_order,
        "failures": [],
    }
    report_path = output.with_suffix(output.suffix + ".build_report.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Merged {len(paths)} shards ({len(merged):,} graphs) into {output}")
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["validation", "test", "train", "ood", "all"], default=None)
    parser.add_argument("--input-dir")
    parser.add_argument("--output")
    parser.add_argument("--allow-failures", action="store_true")
    parser.add_argument("--delete-input-cfgs", action="store_true")
    parser.add_argument("--merge-inputs", nargs="+")
    parser.add_argument("--manifest-order")
    args = parser.parse_args()
    if args.merge_inputs:
        if not args.output or args.input_dir or args.split:
            parser.error("--merge-inputs requires --output and cannot be combined with --input-dir/--split")
        merge_shards(args.merge_inputs, args.output, args.manifest_order)
        return 0
    if bool(args.input_dir) != bool(args.output):
        parser.error("--input-dir and --output must be supplied together")
    if args.input_dir:
        build_dataset(
            args.input_dir,
            args.output,
            strict=not args.allow_failures,
            delete_input_cfgs=args.delete_input_cfgs,
        )
        return 0

    split = args.split or "all"
    split_map = {
        "validation": ("data/cfgs/validation", "data/processed/val_gnn_cr.pt"),
        "test": ("data/cfgs/test", "data/processed/test_gnn_cr.pt"),
        "train": ("data/cfgs/train", "data/processed/train_gnn_cr.pt"),
        "ood": ("data/cfgs/ood", "data/processed/ood_gnn_cr.pt"),
    }
    for name in ([split] if split != "all" else ["validation", "test", "train"]):
        input_dir, output = split_map[name]
        if not os.path.isdir(input_dir):
            raise FileNotFoundError(input_dir)
        build_dataset(input_dir, output, strict=not args.allow_failures)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
