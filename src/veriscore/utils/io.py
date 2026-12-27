"""Artifact I/O. Writes are atomic: a temp file in the target directory, then a rename."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def row_id_hash(ids: Sequence[str]) -> str:
    """SHA-256 over the sorted, newline-joined row IDs (order independent)."""
    values = sorted(str(value) for value in ids)
    if len(set(values)) != len(values):
        raise ValueError("row IDs must be unique")
    if any("\n" in value for value in values):
        raise ValueError("row IDs must not contain newlines")
    return hashlib.sha256("\n".join(values).encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write(path: Path, write: Callable[[Path], object]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    temp = Path(name)
    try:
        write(temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def save_parquet(frame: pd.DataFrame, path: Path) -> None:
    """Write a parquet file. JSON-serializable ``frame.attrs`` are stored in its metadata."""
    _atomic_write(path, lambda temp: frame.to_parquet(temp, engine="pyarrow", index=False))


def load_parquet(path: Path) -> pd.DataFrame:
    if not Path(path).is_file():
        raise FileNotFoundError(f"artifact not found: {path}")
    return pd.read_parquet(path, engine="pyarrow")


def save_text(text: str, path: Path) -> None:
    """Write UTF-8 text with LF line endings on every platform."""
    _atomic_write(path, lambda temp: temp.write_bytes(text.encode("utf-8")))


def _to_builtin(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def save_json(payload: dict[str, Any], path: Path) -> None:
    """Write UTF-8 JSON. NaN and infinity raise ValueError instead of producing invalid JSON."""
    text = json.dumps(
        payload, ensure_ascii=False, indent=2, allow_nan=False, default=_to_builtin
    )
    save_text(text + "\n", path)
