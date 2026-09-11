#!/usr/bin/env python3
"""Download the Slither-audited contracts used by SemByte."""

from __future__ import annotations

import argparse
from pathlib import Path

from datasets import load_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        default="data/raw",
        help="Directory in which to save the Hugging Face dataset",
    )
    args = parser.parse_args()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(
        "mwritescode/slither-audited-smart-contracts",
        "all-plain-text",
        trust_remote_code=True,
    )
    dataset.save_to_disk(str(output))
    print(f"Saved the raw dataset to {output}")


if __name__ == "__main__":
    main()
