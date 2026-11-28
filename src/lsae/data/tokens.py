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


def training_order(n_contexts: int, n_read: int, seed: int | None) -> np.ndarray:
    """The first ``n_read`` contexts of a split's training order; past the end of the split, it is read again in a
    fresh order (the seed plus the number of passes already made)."""
    passes = [context_order(n_contexts, None if seed is None else seed + i) for i in range(-(-n_read // n_contexts))]
    return np.concatenate(passes)[:n_read] if passes else np.arange(0)


def join_token_files(paths: list[str | Path], out: str | Path) -> dict:
    """The files' rows end to end as one file, whose manifest names each part, its hash and the rows it became."""
    parts, joined, start = [], [], 0
    for path in paths:
        tokens = np.load(path, mmap_mode="r")
        parts.append(tokens)
        joined.append({"file": Path(path).name, "sha256": _sha256(Path(path)), "rows": [start, start + tokens.shape[0]]})
        start += tokens.shape[0]
    return save_token_file(out, np.concatenate(parts), {"joined": joined})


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

    def train_rows(self, data) -> np.ndarray:
        """A run's training rows: ``data.train``, followed by ``data.train_more`` when the config names one."""
        rows = self.rows(data.train)
        more = getattr(data, "train_more", None)
        return rows if more is None else np.concatenate([rows, self.rows(more)])

    def sha256(self) -> str:
        return _sha256(self.path)
