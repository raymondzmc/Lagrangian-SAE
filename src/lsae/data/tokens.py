"""A fixed array of token contexts on disk; splits are row ranges of it.

Every run reads the same file, so data order is identical across arms and the
train, validation and test rows cannot overlap.
"""

import hashlib
import json
from pathlib import Path

import numpy as np


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_token_file(path: str | Path, tokens: np.ndarray, source: dict) -> dict:
    """Write ``tokens`` ([contexts, length], int32) and a manifest next to it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.ascontiguousarray(tokens, dtype=np.int32))
    manifest = {
        "contexts": int(tokens.shape[0]),
        "context_length": int(tokens.shape[1]),
        "sha256": _sha256(path),
        "source": source,
    }
    path.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


class TokenStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.tokens = np.load(self.path, mmap_mode="r")

    def rows(self, span: tuple[int, int]) -> np.ndarray:
        start, stop = span
        if not 0 <= start <= stop <= self.tokens.shape[0]:
            raise IndexError(f"rows {span} are outside the token file ({self.tokens.shape[0]} contexts)")
        return self.tokens[start:stop]

    def sha256(self) -> str:
        return _sha256(self.path)
