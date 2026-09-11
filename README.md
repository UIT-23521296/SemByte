# SemByte: LLM-Guided Heterogeneous Graph Neural Networks for Ethereum Bytecode Security

SemByte is a three-stage framework for multi-label vulnerability classification
from EVM runtime bytecode:

1. reconstruct a basic-block graph with control-flow and coarse
   storage-interaction relations;
2. transfer source-derived semantic roles to bytecode blocks with a fine-tuned
   CodeLlama annotator;
3. classify the resulting typed, relation-labeled graph with NeuroSem-GNN.

This repository is a **code-only release**. It intentionally excludes datasets,
generated graph files, model checkpoints, predictions, experiment results, and
third-party ByteEye/Mythril implementations.

## Leakage-audited protocol

The camera-ready pipeline uses 78,931 training, 6,971 validation, and 9,904 test
contracts. Detection splits and the semantic-distillation source pool are audited
by contract address, normalized runtime-bytecode hash, and normalized source-code
hash. The CodeLlama source pool is drawn only from the downstream training split
and has zero overlap with validation and test under all three keys.

The implementation reports agreement with Slither-derived silver labels for four
categories: reentrancy, access control, arithmetic overflow/underflow, and
unchecked calls. These labels are not manually adjudicated exploit ground truth.

## Source layout

- `src/preprocess.py`, `src/data_identity.py`: canonical normalization,
  deduplication, and split construction.
- `src/audit_data_leakage.py`, `src/audit_llm_gnn_overlap.py`: within-stage and
  cross-stage leakage audits.
- `src/prepare_llm_data_server.py`, `src/finetune_llm.py`, `src/eval_llm.py`:
  semantic-distillation corpus generation, fine-tuning, and held-out evaluation.
- `src/cfg_builder.py`, `src/build_all_cfgs.py`, `src/annotate_cfgs.py`:
  graph reconstruction and semantic annotation.
- `src/build_gnn_dataset.py`, `src/model.py`, `src/train_gnn.py`: PyG dataset
  construction and NeuroSem-GNN training.
- `src/tune_thresholds.py`, `src/eval_gnn_test.py`: validation-only threshold
  selection and frozen test evaluation.
- `src/train_ablation.py`, `src/sensitivity_analysis_tau.py`: component and
  semantic-threshold analyses.
- `src/verify_cr_artifacts.py`, `src/freeze_cr_artifacts.py`: integrity and
  provenance checks.

Run any script with `--help` to inspect its required paths and options, for
example:

```bash
python src/preprocess.py --help
python src/prepare_llm_data_server.py --help
python src/build_all_cfgs.py --help
python src/train_gnn.py --help
python src/train_ablation.py --help
python src/eval_gnn_test.py --help
```

## Installation

Create an isolated Python environment and install the dependencies:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Solidity compilation during semantic-corpus preparation also requires locally
installed `solc` versions satisfying the pragmas in the selected training
contracts. The preparation script performs a compiler preflight and records
unsupported constraints instead of silently downloading compilers.

## Data and external tools

The Slither-audited contract dataset, CodeLlama base weights, generated artifacts,
and checkpoints must be obtained separately under their respective licenses.
ByteEye and Mythril are discussed as external baselines in the paper but their
source code and wrappers are not redistributed here.
