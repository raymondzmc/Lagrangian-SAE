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


def retokenize(rows: np.ndarray, decode, encode, length: int) -> tuple[np.ndarray, int]:
    """Each row's text in another tokenizer, cut to its first ``length`` tokens.

    ``decode`` turns a row's ids into text and ``encode`` turns text into the new ids. A row
    whose text has fewer than ``length`` new tokens is left out. Returns the contexts
    ([kept rows, length], int32) and the number of rows left out.
    """
    kept, skipped = [], 0
    for row in rows:
        ids = encode(decode([int(i) for i in row]))
        if len(ids) < length:
            skipped += 1
            continue
        kept.append(ids[:length])
    return np.array(kept, dtype=np.int32).reshape(len(kept), length), skipped


def context_order(n_contexts: int, seed: int | None) -> np.ndarray:
    """Order in which a split's contexts are read: file order, or a seeded permutation of it."""
    if seed is None:
        return np.arange(n_contexts)
    return np.random.default_rng(seed).permutation(n_contexts)


def rows_after(tokens: np.ndarray, skip: int, prefix_sha256: str, scratch: str | Path) -> np.ndarray:
    """``tokens[skip:]``, once ``tokens[:skip]`` has been shown to be the token file with that hash.

    Used to extend a token file with rows of the same stream that it does not hold. ``scratch`` is where the
    first rows are written to be hashed as a file; it is removed again.
    """
    scratch = Path(scratch)
    try:
        found = save_token_file(scratch, tokens[:skip], source={})["sha256"]
    finally:
        scratch.unlink(missing_ok=True)
        scratch.with_suffix(".json").unlink(missing_ok=True)
    if found != prefix_sha256:
        raise ValueError(f"the first {skip} rows are not the file with sha256 {prefix_sha256} (theirs is {found})")
    return tokens[skip:]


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
