"""Shared deterministic I/O, hashing, path-safety, and Unicode normalization helpers for corpus stages."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import unicodedata


def digest(data: bytes) -> str:
    """Return the hex SHA-256 digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def utc_now() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return dt.datetime.now(dt.timezone.utc).isoformat()


def stop_check() -> None:
    """Abort cooperatively when the stop file named by DACNTT_STOP_FILE exists."""
    signal = os.environ.get("DACNTT_STOP_FILE")
    if signal and Path(signal).exists():
        raise InterruptedError("Cooperative stop requested")


def safe_path(root: str | Path, relative: str) -> Path:
    """Resolve `relative` strictly under `root`, rejecting traversal, symlinks, reparse points, and reserved names."""
    root = Path(root).resolve()
    parts = relative.split("/")
    if not parts or any(not re.fullmatch(r"[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*", p) for p in parts):
        raise ValueError(f"Unsafe relative path: {relative}")
    reserved = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
    for part in parts:
        if part.split(".")[0].upper() in reserved:
            raise ValueError("Reserved Windows filename")
    target = root.joinpath(*parts)
    current = root
    for part in parts:
        current = current / part
        if current.is_symlink() or (current.exists() and getattr(current.stat(), "st_file_attributes", 0) & 0x400):
            raise ValueError(f"Reparse point refused: {current}")
    if not target.resolve().is_relative_to(root):
        raise ValueError("Path escapes workspace")
    return target


def write_json(path: Path, value: object) -> None:
    """Exclusively write a formatted UTF-8 JSON file (never overwrites an existing file)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def write_jsonl(path: Path, rows: object) -> None:
    """Exclusively write a UTF-8 JSON Lines file (never overwrites an existing file)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    """Read a UTF-8 (optionally BOM-prefixed) JSON Lines file."""
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def normalize(text: str) -> str:
    """NFC-normalize text, strip soft hyphens, and collapse whitespace without lossy ASCII transliteration."""
    text = unicodedata.normalize("NFC", text).replace("\u00ad", "")
    return re.sub(r"\s+", " ", text).strip()
