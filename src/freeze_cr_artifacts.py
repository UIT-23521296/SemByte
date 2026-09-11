#!/usr/bin/env python3
"""Create a read-only checksum manifest for canonical camera-ready artifacts."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np


REQUIRED_FILES = (
    "data/processed/manifest_provenance_cr.json",
    "data/processed/camera_ready_integrity_report.json",
    "data/processed/solc_preflight_cr.json",
    "data/processed/llm_train_data_cr.json",
    "data/processed/llm_validation_data_cr.json",
    "data/processed/llm_contract_manifest_cr.json",
    "results/cr/audit/llm_gnn_overlap_report.json",
    "results/cr/audit/llm_gnn_overlap_report.md",
    "results/cr/llm_heldout_metrics_deployed_input.json",
    "results/cr/llm_heldout_errors_deployed_input.json",
    "models/sembyte_cr_best.pt",
    "models/best_thresholds_cr.npy",
    "models/best_thresholds_cr.json",
    "results/cr/gnn_training_history.json",
    "results/cr/tau_sensitivity/sensitivity_tau_results.json",
    "results/cr/sembyte_test_metrics.json",
    "results/cr/sembyte_test_predictions.npz",
)

REQUIRED_GLOBS = (
    "data/processed/cr_shards/*.pt",
    "data/processed/cr_shards/*.pt.build_report.json",
    "models/codellama-evm-lora-cr/final/**/*",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", default=".")
    parser.add_argument(
        "--output", default="results/cr/frozen_artifacts_manifest.json"
    )
    parser.add_argument(
        "--sha256-output", default="results/cr/frozen_artifacts_manifest.sha256"
    )
    args = parser.parse_args()

    root = Path(args.project_dir).resolve()
    output = (root / args.output).resolve()
    checksum_output = (root / args.sha256_output).resolve()
    for target in (output, checksum_output):
        if target.exists():
            raise FileExistsError(f"refusing to overwrite freeze manifest: {target}")

    paths = []
    missing = []
    for relative in REQUIRED_FILES:
        path = root / relative
        if not path.is_file():
            missing.append(relative)
        else:
            paths.append(path)
    for pattern in REQUIRED_GLOBS:
        matches = sorted(path for path in root.glob(pattern) if path.is_file())
        if not matches:
            missing.append(pattern)
        paths.extend(matches)
    if missing:
        raise FileNotFoundError(f"missing canonical artifacts: {missing}")

    # Validate the values that identify this exact clean run before freezing it.
    metrics = read_json(root / "results/cr/sembyte_test_metrics.json")
    llm_metrics = read_json(
        root / "results/cr/llm_heldout_metrics_deployed_input.json"
    )
    thresholds = np.load(root / "models/best_thresholds_cr.npy")
    if metrics.get("test_graphs") != 9904:
        raise ValueError(f"expected 9,904 test graphs, got {metrics.get('test_graphs')}")
    macro_f1 = float(metrics["macro"]["f1"])
    if not np.isclose(macro_f1, 0.8145065733917874, atol=1e-12):
        raise ValueError(f"unexpected clean test macro F1: {macro_f1}")
    expected_thresholds = np.asarray([0.57, 0.73, 0.68, 0.51])
    if thresholds.shape != (4,) or not np.allclose(
        thresholds, expected_thresholds, atol=1e-12
    ):
        raise ValueError(f"unexpected class thresholds: {thresholds.tolist()}")
    if llm_metrics.get("rows") != 1438:
        raise ValueError(
            f"expected 1,438 LLM held-out rows, got {llm_metrics.get('rows')}"
        )

    unique_paths = sorted(set(paths), key=lambda path: path.relative_to(root).as_posix())
    entries = []
    for index, path in enumerate(unique_paths, start=1):
        relative = path.relative_to(root).as_posix()
        digest = sha256(path)
        entries.append(
            {"path": relative, "bytes": path.stat().st_size, "sha256": digest}
        )
        print(f"[{index}/{len(unique_paths)}] {digest}  {relative}", flush=True)

    manifest = {
        "schema_version": 1,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "purpose": "Canonical camera-ready SemByte artifact freeze",
        "canonical_summary": {
            "train_graphs": 78931,
            "validation_graphs": 6971,
            "test_graphs": 9904,
            "tau": 0.3,
            "thresholds": thresholds.tolist(),
            "test_macro_f1": macro_f1,
            "llm_heldout_rows": llm_metrics["rows"],
            "llm_heldout_accuracy": llm_metrics["accuracy"],
            "llm_heldout_macro_f1": llm_metrics["macro_f1"],
        },
        "artifacts": entries,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    with checksum_output.open("w", encoding="utf-8", newline="\n") as handle:
        for entry in entries:
            handle.write(f"{entry['sha256']}  {entry['path']}\n")
    print(f"Freeze manifest: {output}", flush=True)
    print(f"SHA-256 list: {checksum_output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
