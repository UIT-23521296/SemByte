#!/usr/bin/env python3
"""Train and evaluate one camera-ready SemByte ablation.

Each invocation owns an isolated output directory, selects its checkpoint on
the clean validation split at the same common 0.4 threshold as the main run,
tunes four class thresholds on validation, and evaluates the clean test split
exactly once. Main-model artifacts and graph shards are read-only.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import ConcatDataset
from torch_geometric.loader import DataLoader
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax

from model import SemByteModel


VARIANTS = (
    "no_confidence",
    "no_storage_edges",
    "no_jump_recovery",
    "no_llm",
    "no_semantic_typing",
    "no_hetero_attention",
    "homogeneous_gat",
)
CLASSES = ("Reentrancy", "Access Control", "Overflow", "Unchecked Call")
COMMON_SELECTION_THRESHOLD = 0.4
VARIANT_DEFINITIONS = {
    "no_confidence": (
        "Remove multiplicative confidence feature weighting while retaining "
        "semantic types, tau fallback, relations, and heterogeneous attention."
    ),
    "no_storage_edges": (
        "Remove all edge_type=1 storage-interaction edges and retain "
        "control-flow edges and all semantic components."
    ),
    "no_jump_recovery": (
        "Remove non-sequential control-flow edges introduced by static "
        "jump-target recovery while retaining bytecode-order fall-through "
        "edges, storage-interaction edges, and all semantic components."
    ),
    "no_llm": (
        "Remove every LLM-derived node signal: recover the unweighted 89-D "
        "structural features, map every node to one shared type, and disable "
        "confidence-based type fallback. Retain the same graph topology and "
        "relation-aware GNN backbone."
    ),
    "no_semantic_typing": (
        "Map every node to one semantic type while retaining confidence-scaled "
        "features and relation-aware message passing."
    ),
    "no_hetero_attention": (
        "Replace type/relation-aware message passing with homogeneous attention "
        "while retaining semantic projection and readout."
    ),
    "homogeneous_gat": (
        "Matched raw-feature homogeneous GAT baseline with one node type, no "
        "confidence scaling, and no type/relation-aware attention."
    ),
}


class HomogeneousGATLayer(MessagePassing):
    """Matched 8-head, 256-D attention that ignores node and edge types."""

    def __init__(self, hidden_dim: int, num_heads: int = 8):
        super().__init__(aggr="add", node_dim=0)
        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.source = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.destination = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.attention = nn.Parameter(torch.empty(num_heads, 2 * self.head_dim))
        nn.init.xavier_uniform_(self.attention)

    def forward(self, x, edge_index, edge_type, type_ids):
        del edge_type, type_ids
        return self.propagate(edge_index, x=x)

    def message(self, x_i, x_j, index):
        source = self.source(x_j).view(-1, self.num_heads, self.head_dim)
        destination = self.destination(x_i).view(
            -1, self.num_heads, self.head_dim
        )
        endpoints = torch.cat([destination, source], dim=-1)
        alpha = F.leaky_relu(
            (endpoints * self.attention).sum(dim=-1), negative_slope=0.2
        )
        alpha = softmax(alpha, index)
        return (source * alpha.unsqueeze(-1)).reshape(
            -1, self.num_heads * self.head_dim
        )


class HomogeneousAttentionSemByteModel(SemByteModel):
    """SemByte backbone with homogeneous graph-attention layers."""

    def __init__(self, num_types: int):
        super().__init__(
            in_dim=89,
            hidden_dim=256,
            num_types=num_types,
            num_heads=8,
            num_layers=3,
        )
        self.gat_layers = nn.ModuleList(
            [HomogeneousGATLayer(hidden_dim=256, num_heads=8) for _ in range(3)]
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", required=True, choices=VARIANTS)
    parser.add_argument(
        "--train-data",
        nargs="+",
        default=[
            f"data/processed/cr_shards/train_{index:02d}.pt"
            for index in range(6)
        ],
    )
    parser.add_argument(
        "--validation-data",
        nargs="+",
        default=["data/processed/cr_shards/validation_00.pt"],
    )
    parser.add_argument(
        "--test-data",
        nargs="+",
        default=["data/processed/cr_shards/test_00.pt"],
    )
    parser.add_argument("--model-root", default="models/ablations_cr")
    parser.add_argument("--result-root", default="results/cr/ablations")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tau", type=float, default=0.3)
    return parser.parse_args()


def load_sharded_dataset(paths: list[str], split: str):
    datasets = []
    total = 0
    for path_text in sorted(paths):
        path = Path(path_text)
        if not path.is_file():
            raise FileNotFoundError(path)
        graphs = torch.load(path, weights_only=False, mmap=True)
        if not graphs:
            raise ValueError(f"{split} shard is empty: {path}")
        datasets.append(graphs)
        total += len(graphs)
        print(f"Loaded {split} shard {path}: {len(graphs):,} graphs", flush=True)
    if not datasets:
        raise ValueError(f"no {split} shards were supplied")
    dataset = datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)
    return dataset, total


def threshold_semantic_types(batch, tau: float):
    type_ids = batch.type_ids.clone()
    if not hasattr(batch, "confidence") or batch.confidence is None:
        raise ValueError("graph batch has no semantic confidence")
    low_confidence = (batch.confidence < tau) & (type_ids != 7)
    type_ids[low_confidence] = 7
    return type_ids


def prepare_inputs(batch, variant: str, tau: float):
    if not hasattr(batch, "confidence") or batch.confidence is None:
        raise ValueError("graph batch has no semantic confidence")

    x = batch.x
    if variant in {"no_confidence", "no_llm", "homogeneous_gat"}:
        # Stored x is x_raw * confidence. A non-positive confidence would make
        # exact recovery impossible, so fail instead of silently changing data.
        confidence = batch.confidence.reshape(-1, 1)
        if torch.any(confidence <= 0):
            raise ValueError(
                f"{variant} cannot recover raw features from confidence <= 0"
            )
        x = x / confidence

    if variant in {"no_llm", "no_semantic_typing", "homogeneous_gat"}:
        # no_llm uses confidence only to algebraically undo the scaling already
        # stored in x. Neither confidence nor the LLM-predicted type is then
        # supplied to the model, and tau fallback is deliberately bypassed.
        type_ids = torch.zeros_like(batch.type_ids)
    else:
        # This variant removes multiplicative feature weighting only; it keeps
        # the main protocol's confidence-based type fallback at tau.
        type_ids = threshold_semantic_types(batch, tau)

    edge_index = batch.edge_index
    edge_type = batch.edge_type
    if variant == "no_storage_edges":
        control_flow = edge_type == 0
        edge_index = edge_index[:, control_flow]
        edge_type = edge_type[control_flow]
    elif variant == "no_jump_recovery":
        # cfg_builder inserts nodes in bytecode order and initially creates only
        # next-block fall-through edges. build_gnn_dataset later adds recovered
        # jump targets as type-0 edges and storage interactions as type 1. PyG
        # batching applies the same offset to both endpoints, so dst == src + 1
        # remains a valid fall-through invariant inside a batch.
        source, destination = edge_index
        fallthrough = (edge_type == 0) & (destination == source + 1)
        storage = edge_type == 1
        keep = fallthrough | storage
        edge_index = edge_index[:, keep]
        edge_type = edge_type[keep]

    return x, edge_index, edge_type, type_ids


def build_model(variant: str) -> nn.Module:
    if variant == "no_hetero_attention":
        # Isolate only heterogeneous message passing: semantic projection,
        # confidence weighting, and semantic hierarchical readout remain.
        return HomogeneousAttentionSemByteModel(num_types=9)
    if variant == "homogeneous_gat":
        # Matched raw-feature baseline: one shared projection/readout type and
        # homogeneous attention over the same constructed graph topology.
        return HomogeneousAttentionSemByteModel(num_types=1)
    num_types = 1 if variant in {"no_llm", "no_semantic_typing"} else 9
    return SemByteModel(
        in_dim=89,
        hidden_dim=256,
        num_types=num_types,
        num_heads=8,
        num_layers=3,
    )


def collect_probabilities(model, loader, device, variant: str, tau: float):
    model.eval()
    probabilities = []
    truths = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            x, edge_index, edge_type, type_ids = prepare_inputs(batch, variant, tau)
            logits = model(x, edge_index, edge_type, type_ids, batch.batch)
            probabilities.append(torch.sigmoid(logits).cpu().numpy())
            truths.append(batch.y.cpu().numpy())
    return np.vstack(probabilities), np.vstack(truths)


def fixed_threshold_validation(
    model, loader, device, variant: str, tau: float
) -> tuple[float, list[float]]:
    probabilities, truths = collect_probabilities(model, loader, device, variant, tau)
    predictions = probabilities > COMMON_SELECTION_THRESHOLD
    per_class = f1_score(truths, predictions, average=None, zero_division=0)
    macro = f1_score(truths, predictions, average="macro", zero_division=0)
    return float(macro), per_class.tolist()


def tune_thresholds(probabilities: np.ndarray, truths: np.ndarray):
    thresholds = []
    validation_f1 = []
    for class_index, class_name in enumerate(CLASSES):
        best_threshold = 0.5
        best_f1 = -1.0
        for threshold in np.arange(0.01, 1.0, 0.01):
            prediction = probabilities[:, class_index] > threshold
            score = f1_score(truths[:, class_index], prediction, zero_division=0)
            if score > best_f1:
                best_threshold = float(threshold)
                best_f1 = float(score)
        thresholds.append(best_threshold)
        validation_f1.append(best_f1)
        print(
            f"{class_name}: threshold={best_threshold:.2f}, "
            f"validation_f1={best_f1:.4f}",
            flush=True,
        )
    return np.asarray(thresholds), validation_f1


def metric_report(
    probabilities: np.ndarray,
    truths: np.ndarray,
    thresholds: np.ndarray,
) -> tuple[dict, np.ndarray]:
    predictions = (probabilities > thresholds.reshape(1, -1)).astype(int)
    per_class = {}
    for index, class_name in enumerate(CLASSES):
        per_class[class_name] = {
            "accuracy": float(
                accuracy_score(truths[:, index], predictions[:, index])
            ),
            "precision": float(
                precision_score(
                    truths[:, index], predictions[:, index], zero_division=0
                )
            ),
            "recall": float(
                recall_score(truths[:, index], predictions[:, index], zero_division=0
                )
            ),
            "f1": float(
                f1_score(truths[:, index], predictions[:, index], zero_division=0
                )
            ),
            "support_positive": int(truths[:, index].sum()),
        }
    macro = {
        "accuracy": float(
            np.mean([metrics["accuracy"] for metrics in per_class.values()])
        ),
        "precision": float(
            precision_score(truths, predictions, average="macro", zero_division=0)
        ),
        "recall": float(
            recall_score(truths, predictions, average="macro", zero_division=0)
        ),
        "f1": float(
            f1_score(truths, predictions, average="macro", zero_division=0)
        ),
    }
    return {"macro": macro, "per_class": per_class}, predictions


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2)


def main() -> int:
    args = parse_args()
    if not 0 <= args.tau <= 1:
        raise ValueError("--tau must be in [0, 1]")
    if args.epochs <= 0 or args.batch_size <= 0 or args.workers < 0:
        raise ValueError("invalid epochs, batch size, or workers")

    run_name = args.run_name or args.variant
    model_dir = Path(args.model_root) / run_name
    result_dir = Path(args.result_root) / run_name
    if model_dir.exists() or result_dir.exists():
        raise FileExistsError(
            "refusing to reuse an ablation output directory; choose a new "
            f"--run-name: {model_dir} or {result_dir}"
        )
    model_dir.mkdir(parents=True)
    result_dir.mkdir(parents=True)
    checkpoint = model_dir / "best.pt"
    thresholds_path = model_dir / "thresholds.npy"

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(
        max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    )

    train_data, train_count = load_sharded_dataset(args.train_data, "train")
    validation_data, validation_count = load_sharded_dataset(
        args.validation_data, "validation"
    )
    print(
        f"Loaded {train_count:,} train and {validation_count:,} validation graphs",
        flush=True,
    )

    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
        generator=generator,
    )
    validation_loader = DataLoader(
        validation_data,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args.variant).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    optimizer = Adam(model.parameters(), lr=1e-3, weight_decay=5e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=5)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([2.21, 5.67, 4.78, 1.13], device=device)
    )

    config = {
        "variant": args.variant,
        "variant_definition": VARIANT_DEFINITIONS[args.variant],
        "uses_llm_type_ids": args.variant
        not in {"no_llm", "no_semantic_typing", "homogeneous_gat"},
        "uses_confidence_feature_scaling": args.variant
        not in {"no_confidence", "no_llm", "homogeneous_gat"},
        "uses_confidence_type_fallback": args.variant
        not in {"no_llm", "no_semantic_typing", "homogeneous_gat"},
        "run_name": run_name,
        "seed": args.seed,
        "tau": args.tau,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "workers": args.workers,
        "common_checkpoint_selection_threshold": COMMON_SELECTION_THRESHOLD,
        "train_data": sorted(args.train_data),
        "validation_data": sorted(args.validation_data),
        "test_data": sorted(args.test_data),
        "train_graphs": train_count,
        "validation_graphs": validation_count,
        "parameter_count": parameter_count,
    }
    write_json(result_dir / "config.json", config)
    print(json.dumps(config, indent=2), flush=True)

    history = {
        "loss": [],
        "validation_macro_f1_at_0.4": [],
        "validation_class_f1_at_0.4": [],
        "best_epoch": None,
        "best_validation_macro_f1_at_0.4": None,
    }
    best_f1 = -1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            x, edge_index, edge_type, type_ids = prepare_inputs(
                batch, args.variant, args.tau
            )
            logits = model(x, edge_index, edge_type, type_ids, batch.batch)
            loss = criterion(logits, batch.y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        average_loss = total_loss / len(train_loader)
        validation_f1, class_f1 = fixed_threshold_validation(
            model, validation_loader, device, args.variant, args.tau
        )
        scheduler.step(validation_f1)
        history["loss"].append(average_loss)
        history["validation_macro_f1_at_0.4"].append(validation_f1)
        history["validation_class_f1_at_0.4"].append(class_f1)
        print(
            f"Epoch {epoch:03d}/{args.epochs} | loss={average_loss:.4f} | "
            f"val_macro_f1={validation_f1:.4f} | class_f1={class_f1}",
            flush=True,
        )
        if validation_f1 > best_f1:
            best_f1 = validation_f1
            history["best_epoch"] = epoch
            history["best_validation_macro_f1_at_0.4"] = validation_f1
            torch.save(model.state_dict(), checkpoint)
            print(f"Saved new best checkpoint to {checkpoint}", flush=True)
        write_json(result_dir / "training_history.json", history)

    # Reload the validation-selected checkpoint before threshold tuning.
    model.load_state_dict(
        torch.load(checkpoint, map_location=device, weights_only=True)
    )
    validation_probabilities, validation_truths = collect_probabilities(
        model, validation_loader, device, args.variant, args.tau
    )
    thresholds, validation_class_f1 = tune_thresholds(
        validation_probabilities, validation_truths
    )
    np.save(thresholds_path, thresholds)
    validation_metrics, _ = metric_report(
        validation_probabilities, validation_truths, thresholds
    )
    threshold_report = {
        "variant": args.variant,
        "checkpoint": str(checkpoint),
        "thresholds": thresholds.tolist(),
        "validation_class_f1": validation_class_f1,
        "validation_metrics": validation_metrics,
    }
    write_json(model_dir / "thresholds.json", threshold_report)

    # Load the untouched test set only after checkpoint selection and threshold
    # tuning have both been frozen.
    test_data, test_count = load_sharded_dataset(args.test_data, "test")
    test_loader = DataLoader(
        test_data,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
    )
    config["test_graphs"] = test_count
    write_json(result_dir / "config.json", config)

    # This is the only test-set inference pass in the protocol.
    test_probabilities, test_truths = collect_probabilities(
        model, test_loader, device, args.variant, args.tau
    )
    test_metrics, test_predictions = metric_report(
        test_probabilities, test_truths, thresholds
    )
    report = {
        **config,
        "checkpoint": str(checkpoint),
        "best_epoch": history["best_epoch"],
        "best_validation_macro_f1_at_0.4": history[
            "best_validation_macro_f1_at_0.4"
        ],
        "thresholds": thresholds.tolist(),
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
    }
    write_json(result_dir / "metrics.json", report)
    np.savez_compressed(
        result_dir / "predictions.npz",
        probabilities=test_probabilities,
        predictions=test_predictions,
        truths=test_truths,
    )
    print(json.dumps(report, indent=2), flush=True)
    print(f"Metrics: {result_dir / 'metrics.json'}", flush=True)
    print(f"Predictions: {result_dir / 'predictions.npz'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
