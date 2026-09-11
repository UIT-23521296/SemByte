#!/usr/bin/env python3
"""Validation-only sensitivity sweep using one fixed set of class thresholds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch_geometric.loader import DataLoader

from model import SemByteModel


CONTROL_FLOW = 7


def evaluate(model, loader, thresholds, tau, device):
    probabilities, truths = [], []
    total_blocks = newly_fallback = specialized_after = 0
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            if not hasattr(batch, "confidence") or batch.confidence is None:
                raise ValueError("validation graph is missing semantic confidence")
            type_ids = batch.type_ids.clone()
            fallback = (batch.confidence < tau) & (type_ids != CONTROL_FLOW)
            type_ids[fallback] = CONTROL_FLOW
            total_blocks += type_ids.numel()
            newly_fallback += int(fallback.sum().item())
            specialized_after += int((type_ids != CONTROL_FLOW).sum().item())
            logits = model(batch.x, batch.edge_index, batch.edge_type, type_ids, batch.batch)
            probabilities.append(torch.sigmoid(logits).cpu().numpy())
            truths.append(batch.y.cpu().numpy())
    probabilities = np.vstack(probabilities)
    truths = np.vstack(truths)
    predictions = (probabilities > thresholds.reshape(1, -1)).astype(int)
    return {
        "tau": float(tau),
        "macro_f1": float(f1_score(truths, predictions, average="macro", zero_division=0)),
        "new_fallback_rate": 100.0 * newly_fallback / total_blocks if total_blocks else 0.0,
        "newly_fallback_blocks": newly_fallback,
        "specialized_blocks_after_fallback": specialized_after,
        "total_blocks": total_blocks,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-data", "--val_data", dest="validation_data", default="data/processed/val_gnn_cr.pt")
    parser.add_argument("--model", "--model_path", dest="model", default="models/sembyte_cr_best.pt")
    parser.add_argument("--thresholds", default="models/best_thresholds_cr.npy")
    parser.add_argument("--output-dir", "--out_dir", dest="output_dir", default="results/cr/tau_sensitivity")
    parser.add_argument("--taus", nargs="+", type=float, default=[0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    parser.add_argument("--protocol-tau", type=float, default=0.3)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if any(not 0 <= tau <= 1 for tau in args.taus):
        raise ValueError("all tau values must be in [0, 1]")

    thresholds = np.load(args.thresholds)
    if thresholds.shape != (4,):
        raise ValueError(f"expected four fixed thresholds, got {thresholds.shape}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SemByteModel(in_dim=89, hidden_dim=256, num_types=9, num_heads=8, num_layers=3).to(device)
    model.load_state_dict(torch.load(args.model, map_location=device, weights_only=True))
    model.eval()
    validation_data = torch.load(args.validation_data, weights_only=False)
    loader = DataLoader(validation_data, batch_size=args.batch_size, shuffle=False)

    results = []
    for tau in args.taus:
        result = evaluate(model, loader, thresholds, tau, device)
        results.append(result)
        print(
            f"tau={tau:.1f} validation_macro_f1={result['macro_f1']:.4f} "
            f"new_fallback_rate={result['new_fallback_rate']:.2f}%",
            flush=True,
        )
    empirical_best = max(results, key=lambda row: row["macro_f1"])
    report = {
        "model": args.model,
        "validation_data": args.validation_data,
        "validation_graphs": len(validation_data),
        "fixed_class_thresholds": thresholds.tolist(),
        "protocol_tau": args.protocol_tau,
        "empirical_best_tau": empirical_best["tau"],
        "selection_note": (
            "The canonical test run retains tau=0.3 from the accepted protocol. "
            "This validation-only sweep is a confirmatory sensitivity analysis "
            "using one fixed set of class thresholds."
        ),
        "results": results,
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "sensitivity_tau_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines = [
        "# Validation sensitivity to semantic confidence threshold", "",
        f"Protocol tau: **{args.protocol_tau:.1f}**; empirical best in this sweep: **{empirical_best['tau']:.1f}**.", "",
        "Class thresholds are fixed across every row.", "",
        "| Tau | Macro F1 (%) | Newly fallback (%) | Newly fallback blocks | Specialized blocks retained |",
        "|---:|---:|---:|---:|---:|",
    ]
    latex_rows = []
    for row in results:
        lines.append(
            f"| {row['tau']:.1f} | {100 * row['macro_f1']:.2f} | {row['new_fallback_rate']:.2f} | "
            f"{row['newly_fallback_blocks']:,} | {row['specialized_blocks_after_fallback']:,} |"
        )
        latex_rows.append(
            f"{row['tau']:.1f} & {100 * row['macro_f1']:.2f} & {row['new_fallback_rate']:.2f} & "
            f"{row['specialized_blocks_after_fallback']:,} \\\\"
        )
    (output_dir / "sensitivity_tau_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    latex = "\n".join([
        r"\begin{table}[t]", r"\centering", r"\small",
        r"\caption{Validation sensitivity to semantic confidence threshold.}",
        r"\begin{tabular}{rrrr}", r"\toprule",
        r"$\tau$ & Macro F1 (\%) & New fallback (\%) & Specialized blocks \\",
        r"\midrule", *latex_rows, r"\bottomrule", r"\end{tabular}", r"\end{table}",
    ])
    (output_dir / "sensitivity_tau_table.tex").write_text(latex + "\n", encoding="utf-8")
    print(f"Sensitivity report: {output_dir / 'sensitivity_tau_results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
