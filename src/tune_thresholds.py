#!/usr/bin/env python3
"""Tune one binary decision threshold per vulnerability on validation only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch_geometric.loader import DataLoader

from model import SemByteModel


CLASSES = ["Reentrancy", "Access Control", "Overflow", "Unchecked Call"]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/sembyte_cr_best.pt")
    parser.add_argument("--validation-data", default="data/processed/val_gnn_cr.pt")
    parser.add_argument("--output", default="models/best_thresholds_cr.npy")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--tau", type=float, default=0.3)
    args = parser.parse_args()
    if not 0 <= args.tau <= 1:
        raise ValueError("--tau must be in [0, 1]")
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing thresholds: {output}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SemByteModel(in_dim=89, hidden_dim=256, num_types=9, num_heads=8, num_layers=3).to(device)
    model.load_state_dict(torch.load(args.model, map_location=device, weights_only=True))
    model.eval()
    data = torch.load(args.validation_data, weights_only=False)
    loader = DataLoader(data, batch_size=args.batch_size, shuffle=False)

    probabilities, truths = [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            type_ids = batch.type_ids.clone()
            if hasattr(batch, "confidence") and batch.confidence is not None:
                fallback = (batch.confidence < args.tau) & (type_ids != 7)
                type_ids[fallback] = 7
            logits = model(batch.x, batch.edge_index, batch.edge_type, type_ids, batch.batch)
            probabilities.append(torch.sigmoid(logits).cpu().numpy())
            truths.append(batch.y.cpu().numpy())
    probabilities = np.vstack(probabilities)
    truths = np.vstack(truths)

    thresholds = []
    scores = []
    for class_index, class_name in enumerate(CLASSES):
        best_threshold, best_f1 = 0.5, -1.0
        for threshold in np.arange(0.01, 1.0, 0.01):
            prediction = (probabilities[:, class_index] > threshold).astype(int)
            score = f1_score(truths[:, class_index], prediction, zero_division=0)
            if score > best_f1:
                best_threshold, best_f1 = float(threshold), float(score)
        thresholds.append(best_threshold)
        scores.append(best_f1)
        print(f"{class_name}: threshold={best_threshold:.2f}, validation_f1={best_f1:.4f}")

    output.parent.mkdir(parents=True, exist_ok=True)
    np.save(output, np.asarray(thresholds))
    report = {
        "model": args.model,
        "validation_data": args.validation_data,
        "validation_graphs": len(data),
        "tau": args.tau,
        "classes": CLASSES,
        "thresholds": thresholds,
        "validation_f1": scores,
    }
    with output.with_suffix(".json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(f"Saved thresholds to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
