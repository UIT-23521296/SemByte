#!/usr/bin/env python3
"""Evaluate the selected camera-ready checkpoint once on the untouched test set."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch_geometric.loader import DataLoader

from model import SemByteModel


CLASSES = ["Reentrancy", "Access Control", "Overflow", "Unchecked Call"]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/sembyte_cr_best.pt")
    parser.add_argument("--test-data", default="data/processed/test_gnn_cr.pt")
    parser.add_argument("--thresholds", default="models/best_thresholds_cr.npy")
    parser.add_argument("--output", default="results/cr/sembyte_test_metrics.json")
    parser.add_argument("--predictions-output", default="results/cr/sembyte_test_predictions.npz")
    parser.add_argument("--tau", type=float, default=0.3)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if not 0 <= args.tau <= 1:
        raise ValueError("--tau must be in [0, 1]")
    output = Path(args.output)
    predictions_output = Path(args.predictions_output)
    for path in (output, predictions_output):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite existing result: {path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SemByteModel(in_dim=89, hidden_dim=256, num_types=9, num_heads=8, num_layers=3).to(device)
    model.load_state_dict(torch.load(args.model, map_location=device, weights_only=True))
    model.eval()
    test_data = torch.load(args.test_data, weights_only=False)
    loader = DataLoader(test_data, batch_size=args.batch_size, shuffle=False)
    thresholds = np.load(args.thresholds)
    if thresholds.shape != (4,):
        raise ValueError(f"expected four class thresholds, got shape {thresholds.shape}")

    all_probabilities, all_predictions, all_truths = [], [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            type_ids = batch.type_ids.clone()
            if hasattr(batch, "confidence") and batch.confidence is not None:
                fallback = (batch.confidence < args.tau) & (type_ids != 7)
                type_ids[fallback] = 7
            logits = model(batch.x, batch.edge_index, batch.edge_type, type_ids, batch.batch)
            probabilities = torch.sigmoid(logits).cpu().numpy()
            predictions = (probabilities > thresholds.reshape(1, -1)).astype(int)
            all_probabilities.append(probabilities)
            all_predictions.append(predictions)
            all_truths.append(batch.y.cpu().numpy())
    probabilities = np.vstack(all_probabilities)
    predictions = np.vstack(all_predictions)
    truths = np.vstack(all_truths)

    per_class = {}
    for index, class_name in enumerate(CLASSES):
        per_class[class_name] = {
            "accuracy": float(accuracy_score(truths[:, index], predictions[:, index])),
            "precision": float(precision_score(truths[:, index], predictions[:, index], zero_division=0)),
            "recall": float(recall_score(truths[:, index], predictions[:, index], zero_division=0)),
            "f1": float(f1_score(truths[:, index], predictions[:, index], zero_division=0)),
            "support_positive": int(truths[:, index].sum()),
        }
    report = {
        "model": args.model,
        "test_data": args.test_data,
        "test_graphs": len(test_data),
        "tau": args.tau,
        "thresholds": thresholds.tolist(),
        "macro": {
            "accuracy": float(np.mean([metrics["accuracy"] for metrics in per_class.values()])),
            "precision": float(precision_score(truths, predictions, average="macro", zero_division=0)),
            "recall": float(recall_score(truths, predictions, average="macro", zero_division=0)),
            "f1": float(f1_score(truths, predictions, average="macro", zero_division=0)),
        },
        "per_class": per_class,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    predictions_output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(predictions_output, probabilities=probabilities, predictions=predictions, truths=truths)
    print(json.dumps(report, indent=2))
    print(f"Metrics: {output}")
    print(f"Predictions: {predictions_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
