#!/usr/bin/env python3
"""Train the camera-ready SemByte GNN without overwriting historical V6."""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import ConcatDataset
from torch_geometric.loader import DataLoader

from model import SemByteModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train-data", nargs="+",
        default=[f"data/processed/cr_shards/train_{index:02d}.pt" for index in range(6)],
        help="One or more packaged training graph shards.",
    )
    parser.add_argument(
        "--validation-data", nargs="+",
        default=["data/processed/cr_shards/validation_00.pt"],
        help="One or more packaged validation graph shards.",
    )
    parser.add_argument("--checkpoint", default="models/sembyte_cr_best.pt")
    parser.add_argument("--history", default="results/cr/gnn_training_history.json")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tau", type=float, default=0.3)
    return parser.parse_args()


def threshold_semantic_types(batch, tau: float):
    type_ids = batch.type_ids.clone()
    if hasattr(batch, "confidence") and batch.confidence is not None:
        fallback = (batch.confidence < tau) & (type_ids != 7)
        type_ids[fallback] = 7
    return type_ids


def evaluate(model, loader, device, tau: float) -> tuple[float, list[float]]:
    model.eval()
    predictions, truths = [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            type_ids = threshold_semantic_types(batch, tau)
            probabilities = torch.sigmoid(
                model(batch.x, batch.edge_index, batch.edge_type, type_ids, batch.batch)
            )
            predictions.append((probabilities > 0.4).cpu().numpy())
            truths.append(batch.y.cpu().numpy())
    predictions_array = np.vstack(predictions)
    truths_array = np.vstack(truths)
    class_f1 = f1_score(truths_array, predictions_array, average=None, zero_division=0)
    macro_f1 = f1_score(truths_array, predictions_array, average="macro", zero_division=0)
    return float(macro_f1), class_f1.tolist()


def save_history(history: dict, path_text: str) -> None:
    path = Path(path_text)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)
    figure_path = path.with_suffix(".png")
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(history["loss"])
    axes[0].set_title("Training Loss")
    axes[1].plot(history["val_f1"], color="green")
    axes[1].set_title("Validation Macro F1")
    figure.tight_layout()
    figure.savefig(figure_path)
    plt.close(figure)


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


def main() -> int:
    args = parse_args()
    if not 0 <= args.tau <= 1:
        raise ValueError("--tau must be in [0, 1]")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))))

    checkpoint = Path(args.checkpoint)
    if checkpoint.exists():
        raise FileExistsError(f"refusing to overwrite existing checkpoint: {checkpoint}")
    train_data, train_count = load_sharded_dataset(args.train_data, "train")
    validation_data, validation_count = load_sharded_dataset(args.validation_data, "validation")
    print(f"Loaded {train_count:,} train and {validation_count:,} validation graphs")

    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_data, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
        pin_memory=torch.cuda.is_available(), generator=generator,
    )
    validation_loader = DataLoader(
        validation_data, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SemByteModel(in_dim=89, hidden_dim=256, num_types=9, num_heads=8, num_layers=3).to(device)
    optimizer = Adam(model.parameters(), lr=1e-3, weight_decay=5e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=5)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([2.21, 5.67, 4.78, 1.13], device=device))
    history = {
        "tau": args.tau, "loss": [], "val_f1": [], "class_val_f1": [],
        "best_epoch": None, "best_val_f1": None,
    }
    best_f1 = -1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            type_ids = threshold_semantic_types(batch, args.tau)
            logits = model(batch.x, batch.edge_index, batch.edge_type, type_ids, batch.batch)
            loss = criterion(logits, batch.y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        average_loss = total_loss / len(train_loader)
        validation_f1, class_f1 = evaluate(model, validation_loader, device, args.tau)
        scheduler.step(validation_f1)
        history["loss"].append(average_loss)
        history["val_f1"].append(validation_f1)
        history["class_val_f1"].append(class_f1)
        print(
            f"Epoch {epoch:03d}/{args.epochs} | loss={average_loss:.4f} | "
            f"val_macro_f1={validation_f1:.4f} | class_f1={class_f1}",
            flush=True,
        )
        if validation_f1 > best_f1:
            best_f1 = validation_f1
            history["best_epoch"] = epoch
            history["best_val_f1"] = validation_f1
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), checkpoint)
            print(f"Saved new best checkpoint to {checkpoint}", flush=True)
        save_history(history, args.history)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
