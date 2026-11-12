"""Build the fixed token file every run reads.

    python scripts/build_tokens.py --contexts 303000 --out data/tokens/openwebtext-gpt2-s42.npy

Streams pre-tokenised OpenWebText in a seeded shuffled order and keeps the first
``--contexts`` rows. Splits are row ranges of the result, chosen in the run configs.
"""

import argparse
import os
import sys
from pathlib import Path

import datasets
import numpy as np

from lsae.data.tokens import save_token_file

DATASET = "apollo-research/Skylion007-openwebtext-tokenizer-gpt2"
REVISION = "f02886b54795e8acabceb637ca119f9ae8f19d3f"  # the dataset's only revision since 2024-03-06


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--contexts", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--buffer", type=int, default=1000)
    parser.add_argument("--context-length", type=int, default=1024)
    args = parser.parse_args()

    stream = datasets.load_dataset(DATASET, revision=REVISION, split="train", streaming=True)
    stream = stream.shuffle(seed=args.seed, buffer_size=args.buffer)
    tokens = np.empty((args.contexts, args.context_length), dtype=np.int32)
    for row, example in enumerate(stream.take(args.contexts)):
        ids = example["input_ids"]
        if len(ids) != args.context_length:
            raise ValueError(f"row {row} has {len(ids)} tokens, expected {args.context_length}")
        tokens[row] = ids
        if (row + 1) % 10000 == 0:
            print(f"{row + 1} contexts", flush=True)
    source = {"dataset": DATASET, "revision": REVISION, "split": "train", "seed": args.seed,
              "shuffle_buffer": args.buffer, "datasets_version": datasets.__version__}
    manifest = save_token_file(args.out, tokens, source)
    print(manifest)
    sys.stdout.flush()
    os._exit(0)  # the streaming reader's threads can keep the interpreter from exiting


if __name__ == "__main__":
    main()
