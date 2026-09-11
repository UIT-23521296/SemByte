"""Canonical contract identity used by every SemByte split/audit stage."""

from __future__ import annotations

import hashlib
import re
from typing import Any


HEX_RE = re.compile(r"^[0-9a-f]+$")
ADDRESS_RE = re.compile(r"^0x[0-9a-f]{40}$")
COMMENT_RE = re.compile(r"//[^\n\r]*|/\*.*?\*/", re.DOTALL)


def normalize_address(value: Any) -> str | None:
    text = str(value or "").strip().lower()
    if text and not text.startswith("0x"):
        text = "0x" + text
    return text if ADDRESS_RE.fullmatch(text) else None


def normalize_bytecode(value: Any) -> str | None:
    """Normalize hex runtime bytecode and remove a length-delimited CBOR trailer."""
    text = str(value or "").strip().lower()
    if text.startswith("0x"):
        text = text[2:]
    if not text or len(text) % 2 or not HEX_RE.fullmatch(text):
        return None

    # Solidity appends CBOR metadata followed by its two-byte big-endian length.
    if len(text) >= 4:
        metadata_bytes = int(text[-4:], 16)
        trailer_hex_len = (metadata_bytes + 2) * 2
        if 0 < trailer_hex_len < len(text):
            candidate = text[-trailer_hex_len:-4]
            # CBOR metadata emitted by solc is a small map (major type 5).
            if candidate.startswith(("a1", "a2", "a3")):
                text = text[:-trailer_hex_len]
    return text or None


def normalize_source_code(value: Any) -> str | None:
    text = COMMENT_RE.sub("", str(value or ""))
    # Ignore formatting-only changes. Lowercasing matches the historical audit.
    text = re.sub(r"\s+", "", text).lower()
    return text or None


def sha256_text(value: str | None) -> str | None:
    return hashlib.sha256(value.encode("utf-8")).hexdigest() if value else None


def get_normalized_bytecode_hash(value: Any) -> str | None:
    return sha256_text(normalize_bytecode(value))


def get_normalized_source_hash(value: Any) -> str | None:
    return sha256_text(normalize_source_code(value))


def extract_contract_keys(contract: dict[str, Any]) -> tuple[str | None, str | None, str | None]:
    bytecode_hash = contract.get("bytecode_hash") or contract.get("hash")
    source_hash = contract.get("source_hash")
    return (
        normalize_address(contract.get("address")),
        str(bytecode_hash).lower() if bytecode_hash else get_normalized_bytecode_hash(contract.get("bytecode")),
        str(source_hash).lower() if source_hash else get_normalized_source_hash(contract.get("source_code")),
    )
