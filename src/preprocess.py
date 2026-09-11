# File: src/preprocess.py
import json
import os
import argparse
import hashlib
import pandas as pd
from datasets import load_from_disk
from tqdm import tqdm
from audit_data_leakage import (
    normalize_address,
    normalize_bytecode,
    get_normalized_bytecode_hash,
    get_normalized_source_hash,
    audit_splits,
    clean_splits,
    generate_markdown_table,
    generate_latex_table
)

SLITHER_MAPPING = {
    "suicidal": "access-control", "arbitrary-send": "access-control",
    "unused-return": "unchecked-calls", "unchecked-lowlevel": "unchecked-calls",
    "erc20-interface": "ignore", "msg-value-loop": "double-spending",
    "controlled-array-length": "access-control", "locked-ether": "locked-ether",
    "shadowing-state": "ignore", "tx-origin": "access-control",
    "delegatecall-loop": "double-spending", "shadowing-abstract": "ignore",
    "constant-function-state": "other", "divide-before-multiply": "arithmetic",
    "array-by-reference": "other", "incorrect-equality": "other",
    "name-reused": "ignore", "incorrect-shift": "ignore", "rtlo": "other",
    "backdoor": "other", "write-after-write": "ignore", "weak-prng": "bad-randomness",
    "public-mappings-nested": "ignore", "controlled-delegatecall": "access-control",
    "reentrancy-no-eth": "reentrancy", "constant-function-asm": "other",
    "reused-constructor": "ignore", "reentrancy-eth": "reentrancy",
    "unprotected-upgrade": "access-control", "uninitialized-storage": "other",
    "tautology": "ignore", "unchecked-send": "locked-ether",
    "erc721-interface": "ignore", "uninitialized-local": "other",
    "unchecked-transfer": "unchecked-calls", "boolean-cst": "ignore",
    "mapping-deletion": "other", "uninitialized-state": "other", "safe": "safe"
}

TARGET_VULNS = ["reentrancy", "access-control", "arithmetic", "unchecked-calls"]


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def extract_labels_with_mapping(slither_results):
    labels = [0, 0, 0, 0]
    if not slither_results:
        return labels

    if isinstance(slither_results, str):
        slither_results = json.loads(slither_results)

    # Đào sâu vào cấu trúc {"results": {"detectors": [...]}} của bản plain-text
    if isinstance(slither_results, dict):
        results_dict = slither_results.get("results", {})
        if results_dict and "detectors" in results_dict:
            for vuln in results_dict["detectors"]:
                vuln_type = vuln.get("check", "").lower()
                broad_category = SLITHER_MAPPING.get(vuln_type)
                if broad_category in TARGET_VULNS:
                    labels[TARGET_VULNS.index(broad_category)] = 1
        
    return labels

def preprocess_dataset(raw_dir="data/raw", output_dir="data/processed"):
    print("--- 1. Đang nạp dữ liệu thô (Arrow format) ---")
    dataset = load_from_disk(raw_dir)
    os.makedirs(output_dir, exist_ok=True)

    print("--- 2. Đọc và đồng bộ hóa địa chỉ từ big-splits.csv ---")
    splits_df = pd.read_csv(os.path.join(raw_dir, "big-splits.csv"))

    split_dict = {}
    for contract, split_name in zip(splits_df['contracts'], splits_df['split']):
        normalized_addr = normalize_address(contract)
        normalized_split = "validation" if split_name == "val" else str(split_name)
        if normalized_addr and normalized_split in {"train", "validation", "test"}:
            split_dict[normalized_addr] = normalized_split

    data_splits = {"train": [], "validation": [], "test": []}
    stats = {
        "raw_rows": len(dataset["train"]), "short_bytecode": 0,
        "not_in_split": 0, "invalid_bytecode": 0, "missing_source_hash": 0,
        "invalid_slither": 0, "invalid_slither_examples": [],
    }

    print("--- 3. Bắt đầu lọc và chia tập ---")
    for item in tqdm(dataset["train"], desc="Processing"):
        address = normalize_address(item.get("address"))
        bytecode = str(item.get("bytecode") or "")

        if len(bytecode) < 200:
            stats["short_bytecode"] += 1
            continue
        if not address or address not in split_dict:
            stats["not_in_split"] += 1
            continue

        bc_hash = get_normalized_bytecode_hash(bytecode)
        src_hash = get_normalized_source_hash(item.get("source_code", ""))
        if not bc_hash:
            stats["invalid_bytecode"] += 1
            continue
        if not src_hash:
            stats["missing_source_hash"] += 1

        # Gọi hàm bóc tách dữ liệu JSON
        try:
            labels = extract_labels_with_mapping(item.get("slither"))
        except (json.JSONDecodeError, TypeError, AttributeError):
            stats["invalid_slither"] += 1
            if len(stats["invalid_slither_examples"]) < 20:
                stats["invalid_slither_examples"].append(address)
            # Preserve the historical four-class behavior while making the
            # uncertainty explicit in the preprocessing report.
            labels = [0, 0, 0, 0]

        split_name = split_dict[address]

        data_splits[split_name].append({
            "address": address,
            "bytecode": bytecode,
            "source_code": item.get("source_code", ""),
            "labels": labels,
            "hash": bc_hash,
            "source_hash": src_hash,
        })

    print("\n--- 4. Kiểm tra leakage theo 3 khóa & Loại bỏ Overlap (Strict 3-Key Disjointness) ---")
    data_splits = clean_splits(data_splits)
    audit_res = audit_splits(data_splits)
    print(generate_markdown_table(audit_res))

    report_tex_path = os.path.join(output_dir, "leakage_audit_table.tex")
    report_md_path = os.path.join(output_dir, "leakage_audit_report.md")
    report_json_path = os.path.join(output_dir, "leakage_audit_summary.json")
    with open(report_tex_path, "w", encoding="utf-8") as f:
        f.write(generate_latex_table(audit_res) + "\n")
    with open(report_md_path, "w", encoding="utf-8") as f:
        f.write(generate_markdown_table(audit_res) + "\n")
    with open(report_json_path, "w", encoding="utf-8") as f:
        json.dump({"statistics": stats, "post_clean_audit": audit_res}, f, indent=2)

    print("\n--- 5. Lưu kết quả thành file JSON ---")
    manifest_provenance = {"normalization_policy": "canonical_v1", "splits": {}}
    for split_name, split_data in data_splits.items():
        if len(split_data) > 0:
            path = os.path.join(output_dir, f"{split_name}.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(split_data, f)
            manifest_provenance["splits"][split_name] = {
                "path": path,
                "rows": len(split_data),
                "sha256": sha256_file(path),
            }
            print(f"✅ Đã lưu {split_name}.json: {len(split_data)} hợp đồng")

    provenance_path = os.path.join(output_dir, "manifest_provenance_cr.json")
    with open(provenance_path, "w", encoding="utf-8") as f:
        json.dump(manifest_provenance, f, indent=2)
    print(f"✅ Đã đóng băng SHA-256 manifests: {provenance_path}")

    if any(
        value > 0
        for pair in audit_res.values()
        for key, value in pair.items()
        if key.endswith("_overlap")
    ):
        raise RuntimeError("Post-clean leakage audit is not zero; refusing to continue")

    print("Preprocessing statistics:", json.dumps(stats, indent=2))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--output-dir", default="data/processed")
    args = parser.parse_args()
    preprocess_dataset(args.raw_dir, args.output_dir)
