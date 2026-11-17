"""Check that two models' tokenizers encode the same text to the same tokens, so one token file serves both:

    python scripts/check_tokenizers.py Qwen/Qwen2.5-0.5B Qwen/Qwen2.5-1.5B \
        --token-file data/tokens/openwebtext-qwen2.5-c256-s42.npy --rows 40000 40100

Each row is decoded with the first tokenizer and encoded with both. Exits 1 if any row differs.
"""

import argparse
import sys
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("first")
    parser.add_argument("second")
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--rows", type=int, nargs=2, required=True)
    args = parser.parse_args()
    import transformers

    a, b = (transformers.AutoTokenizer.from_pretrained(name) for name in (args.first, args.second))
    rows = np.load(args.token_file, mmap_mode="r")[args.rows[0]:args.rows[1]]
    differing = 0
    for row in rows:
        text = a.decode(row.tolist())
        differing += a.encode(text, add_special_tokens=False) != b.encode(text, add_special_tokens=False)
    same_vocab = a.get_vocab() == b.get_vocab()
    print(f"{len(rows)} rows of {args.token_file.name}: {differing} encode differently; vocabularies {'identical' if same_vocab else 'DIFFER'} "
          f"({len(a.get_vocab())} and {len(b.get_vocab())} entries)")
    sys.exit(1 if differing or not same_vocab else 0)


if __name__ == "__main__":
    main()
