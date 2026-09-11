# File: src/audit_data_leakage.py
"""
Data Leakage Audit & Purge Tool for SemByte (Step 2 - Reviewer Leakage Audit)
Enforces strict contract-level disjointness across 3 keys:
  1. Contract Address
  2. Normalized Bytecode Hash (SHA-256 of runtime bytecode after stripping solc CBOR metadata)
  3. Normalized Source Code Hash (SHA-256 of source code after stripping comments & whitespace)

Usage on GPU A100 Server:
  python src/audit_data_leakage.py --data_dir data/processed --clean --overwrite
"""

import os
import json
import argparse
from typing import Dict, List, Set, Tuple
from data_identity import (
    extract_contract_keys,
    get_normalized_bytecode_hash,
    get_normalized_source_hash,
    normalize_address,
    normalize_bytecode,
    normalize_source_code,
)


def extract_keys(contract: dict) -> Tuple[str, str, str]:
    """Extract (address, normalized_bytecode_hash, normalized_source_hash) for a contract object."""
    return extract_contract_keys(contract)


def audit_splits(split_data: Dict[str, List[dict]]) -> Dict[str, Dict[str, int]]:
    """
    Audit overlap across 3 keys between split pairs:
      - Train vs. Test
      - Train vs. Validation
      - Validation vs. Test
    Returns overlap statistics dictionary.
    """
    keys_by_split = {}
    for split_name, contracts in split_data.items():
        addr_set: Set[str] = set()
        bc_set: Set[str] = set()
        src_set: Set[str] = set()
        for c in contracts:
            addr, bc_hash, src_hash = extract_keys(c)
            if addr:
                addr_set.add(addr)
            if bc_hash:
                bc_set.add(bc_hash)
            if src_hash:
                src_set.add(src_hash)
        keys_by_split[split_name] = (addr_set, bc_set, src_set)

    pairs = [
        ("Train vs. Test", "train", "test"),
        ("Train vs. Validation", "train", "validation"),
        ("Validation vs. Test", "validation", "test")
    ]

    audit_results = {}
    for label, s1, s2 in pairs:
        if s1 not in keys_by_split or s2 not in keys_by_split:
            continue
        addr1, bc1, src1 = keys_by_split[s1]
        addr2, bc2, src2 = keys_by_split[s2]

        addr_overlap = len(addr1.intersection(addr2))
        bc_overlap = len(bc1.intersection(bc2))
        src_overlap = len(src1.intersection(src2))

        # Determine action required
        has_overlap = (addr_overlap > 0) or (bc_overlap > 0) or (src_overlap > 0)
        action = "Removed overlapping instances from evaluation split" if has_overlap else "None required (strictly disjoint)"

        audit_results[label] = {
            "address_overlap": addr_overlap,
            "bytecode_hash_overlap": bc_overlap,
            "source_hash_overlap": src_overlap,
            "action": action
        }
    return audit_results


def clean_splits(split_data: Dict[str, List[dict]]) -> Dict[str, List[dict]]:
    """
    Remove any overlapping contracts from evaluation splits (test, validation)
    so that:
      - test has NO overlap with train or validation
      - validation has NO overlap with train
    across all 3 keys (address, normalized bytecode hash, normalized source hash).
    """
    train_contracts = split_data.get("train", [])
    val_contracts = split_data.get("validation", [])
    test_contracts = split_data.get("test", [])

    train_addrs, train_bcs, train_srcs = set(), set(), set()
    for c in train_contracts:
        addr, bc_hash, src_hash = extract_keys(c)
        if addr: train_addrs.add(addr)
        if bc_hash: train_bcs.add(bc_hash)
        if src_hash: train_srcs.add(src_hash)

    # 1. Clean validation split against train
    clean_val = []
    val_addrs, val_bcs, val_srcs = set(), set(), set()
    for c in val_contracts:
        addr, bc_hash, src_hash = extract_keys(c)
        is_leak = (addr in train_addrs) or (bc_hash in train_bcs) or (src_hash and src_hash in train_srcs)
        if not is_leak:
            clean_val.append(c)
            if addr: val_addrs.add(addr)
            if bc_hash: val_bcs.add(bc_hash)
            if src_hash: val_srcs.add(src_hash)

    # 2. Clean test split against train + cleaned validation
    clean_test = []
    for c in test_contracts:
        addr, bc_hash, src_hash = extract_keys(c)
        is_leak_train = (addr in train_addrs) or (bc_hash in train_bcs) or (src_hash and src_hash in train_srcs)
        is_leak_val = (addr in val_addrs) or (bc_hash in val_bcs) or (src_hash and src_hash in val_srcs)
        if not (is_leak_train or is_leak_val):
            clean_test.append(c)

    return {
        "train": train_contracts,
        "validation": clean_val,
        "test": clean_test
    }


def generate_latex_table(audit_results: Dict[str, Dict[str, int]]) -> str:
    """Generate LaTeX code for the Leakage Audit table."""
    latex = []
    latex.append(r"\begin{table}[t]")
    latex.append(r"  \centering")
    latex.append(r"  \small")
    latex.append(r"  \caption{Leakage Audit across Dataset Splits (Step 2 - 3-Key Verification)}")
    latex.append(r"  \label{tab:leakage_audit}")
    latex.append(r"  \begin{tabular}{lcccc}")
    latex.append(r"    \toprule")
    latex.append(r"    \textbf{Split Pair} & \textbf{Address Overlap} & \textbf{Bytecode-Hash Overlap} & \textbf{Source-Hash Overlap} & \textbf{Action} \\")
    latex.append(r"    \midrule")
    for pair, stats in audit_results.items():
        addr = stats["address_overlap"]
        bc = stats["bytecode_hash_overlap"]
        src = stats["source_hash_overlap"]
        action = stats["action"]
        latex.append(f"    {pair} & {addr} & {bc} & {src} & {action} \\\\")
    latex.append(r"    \bottomrule")
    latex.append(r"  \end{tabular}")
    latex.append(r"\end{table}")
    return "\n".join(latex)


def generate_markdown_table(audit_results: Dict[str, Dict[str, int]]) -> str:
    """Generate Markdown table for report."""
    md = []
    md.append("| Split Pair | Address Overlap | Bytecode-Hash Overlap | Source-Hash Overlap | Action |")
    md.append("| :--- | :---: | :---: | :---: | :--- |")
    for pair, stats in audit_results.items():
        md.append(
            f"| **{pair}** | {stats['address_overlap']} | {stats['bytecode_hash_overlap']} | "
            f"{stats['source_hash_overlap']} | {stats['action']} |"
        )
    return "\n".join(md)


def main():
    parser = argparse.ArgumentParser(description="SemByte Data Leakage Audit across 3 Keys")
    parser.add_argument("--data_dir", type=str, default="data/processed", help="Directory containing train.json, validation.json, test.json")
    parser.add_argument("--clean", action="store_true", help="Automatically remove overlapping instances from test/validation splits")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite original split JSON files with cleaned datasets")
    args = parser.parse_args()

    os.makedirs(args.data_dir, exist_ok=True)

    splits = ["train", "validation", "test"]
    split_data = {}

    print("=" * 70)
    print("🔍 STEP 2: SEMBYTE 3-KEY DATA LEAKAGE AUDIT & VERIFICATION")
    print("=" * 70)

    for s in splits:
        file_path = os.path.join(args.data_dir, f"{s}.json")
        if os.path.exists(file_path):
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                split_data[s] = data
            print(f"📥 Loaded split '{s}': {len(data):,} contracts from {file_path}")
        else:
            print(f"⚠️ Split file not found: {file_path} (skipping)")

    if not split_data:
        print("❌ No dataset split files found. Please ensure JSON files exist in --data_dir.")
        return

    # 1. Initial Audit (Before Cleaning)
    print("\n--- 📊 Initial Leakage Audit (Before Deduplication) ---")
    initial_audit = audit_splits(split_data)
    print(generate_markdown_table(initial_audit))

    # Save Initial Audit Report
    report_md_path = os.path.join(args.data_dir, "leakage_audit_report.md")
    report_tex_path = os.path.join(args.data_dir, "leakage_audit_table.tex")
    report_json_path = os.path.join(args.data_dir, "leakage_audit_summary.json")

    with open(report_md_path, "w", encoding="utf-8") as f:
        f.write("# SemByte Data Leakage Audit Report\n\n")
        f.write("## Initial Leakage Audit Table\n\n")
        f.write(generate_markdown_table(initial_audit) + "\n")

    with open(report_tex_path, "w", encoding="utf-8") as f:
        f.write(generate_latex_table(initial_audit) + "\n")

    with open(report_json_path, "w", encoding="utf-8") as f:
        json.dump(initial_audit, f, indent=4)

    print(f"\n📄 Saved LaTeX table to: {report_tex_path}")
    print(f"📄 Saved Markdown report to: {report_md_path}")

    # 2. Clean/Purge Overlap if enabled
    if args.clean:
        print("\n--- 🧹 Enforcing Strict Disjointness across All Splits ---")
        cleaned_splits = clean_splits(split_data)

        for s in splits:
            if s in cleaned_splits:
                old_len = len(split_data[s])
                new_len = len(cleaned_splits[s])
                removed = old_len - new_len
                print(f"   • Split '{s}': {old_len:,} -> {new_len:,} contracts (Removed {removed} overlapping instances)")

                out_filename = f"{s}.json" if args.overwrite else f"{s}_clean.json"
                out_path = os.path.join(args.data_dir, out_filename)
                with open(out_path, "w", encoding="utf-8") as f:
                    json.dump(cleaned_splits[s], f, indent=4)
                print(f"     ✅ Saved clean dataset to: {out_path}")

        # Post-Cleaning Audit
        print("\n--- 🛡️ Post-Cleaning Verification Audit (Final Check) ---")
        post_audit = audit_splits(cleaned_splits)
        print(generate_markdown_table(post_audit))

    print("\n✅ STEP 2 LEAKAGE AUDIT COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
