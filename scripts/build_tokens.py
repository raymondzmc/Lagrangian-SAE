"""Build the fixed token file every run reads.

    python scripts/build_tokens.py --contexts 303000 --out data/tokens/openwebtext-gpt2-s42.npy

Streams pre-tokenised OpenWebText in a seeded shuffled order and keeps the first
``--contexts`` rows. Splits are row ranges of the result, chosen in the run configs.

For a model with another tokenizer, the same text is tokenised again from that file:

    python scripts/build_tokens.py --from-file data/tokens/openwebtext-gpt2-s42.npy --tokenizer qwen2.5 \
        --context-length 256 --contexts 43000 --out data/tokens/openwebtext-qwen2.5-c256-s42.npy

Each row of the source file is decoded to text and encoded with the other tokenizer, and
its first ``--context-length`` tokens are one context; rows are taken in file order until
there are ``--contexts`` of them. Both tokenizers are fetched at a pinned revision.

Rows that no existing file holds come from further down the same stream:

    python scripts/build_tokens.py --skip 303000 --prefix-sha256 <hash of the 303,000-row file> \
        --contexts 70000 --out data/tokens/openwebtext-gpt2-s42-ext70k.npy

Files are put end to end, so that one run can train on rows of one and be scored on rows of another:

    python scripts/build_tokens.py --join data/tokens/a.npy data/tokens/b.npy --out data/tokens/joined.npy

The first ``--skip`` rows are read too and must hash, as a file of their own, to ``--prefix-sha256``;
only then are the next ``--contexts`` rows written.
"""

import argparse
import os
import sys
from pathlib import Path

import datasets
import numpy as np

from lsae.data.tokens import join_token_files, rows_after, save_token_file

DATASET = "apollo-research/Skylion007-openwebtext-tokenizer-gpt2"
REVISION = "f02886b54795e8acabceb637ca119f9ae8f19d3f"  # the dataset's only revision since 2024-03-06
# Tokenizers by short name: repository and revision on the Hugging Face hub, as of 2026-11-12.
TOKENIZERS = {
    "gpt2": ("openai-community/gpt2", "607a30d783dfa663caf39e06633721c8d4cfcd7e"),
    "qwen2.5": ("Qwen/Qwen2.5-0.5B", "060db6499f32faf8b98477b0a26969ef7d8b9987"),
    "pythia-70m": ("EleutherAI/pythia-70m", "a39f36b100fe8a5377810d56c3f4789b9c53ac42"),
}


def retokenize_file(args) -> None:
    import tokenizers
    import transformers

    from lsae.data.tokens import TokenStore, retokenize

    def load(name: str):
        repository, revision = TOKENIZERS[name]
        return transformers.AutoTokenizer.from_pretrained(repository, revision=revision)

    old, new = load(args.source_tokenizer), load(args.tokenizer)
    store = TokenStore(args.from_file)
    decode = lambda ids: old.decode(ids, clean_up_tokenization_spaces=False)  # noqa: E731
    encode = lambda text: new.encode(text, add_special_tokens=False)  # noqa: E731
    parts, kept, skipped, row = [], 0, 0, 0
    while kept < args.contexts:
        if row >= store.tokens.shape[0]:
            raise ValueError(f"{args.from_file} ran out of rows after {kept} contexts")
        chunk = store.tokens[row:row + 1000]
        row += chunk.shape[0]
        contexts, left_out = retokenize(chunk, decode, encode, args.context_length)
        parts.append(contexts)
        kept += contexts.shape[0]
        skipped += left_out
        if (row // 1000) % 10 == 0:
            print(f"{kept} contexts from {row} rows", flush=True)
    tokens = np.concatenate(parts)[: args.contexts]
    source = {"from_file": args.from_file.name, "from_sha256": store.sha256(), "rows_read": row, "rows_left_out": skipped,
              "source_tokenizer": TOKENIZERS[args.source_tokenizer], "tokenizer": TOKENIZERS[args.tokenizer],
              "transformers_version": transformers.__version__, "tokenizers_version": tokenizers.__version__}
    print(save_token_file(args.out, tokens, source))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--contexts", type=int)
    parser.add_argument("--join", type=Path, nargs="+", help="write these token files end to end instead of building one")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--buffer", type=int, default=1000)
    parser.add_argument("--context-length", type=int, default=1024)
    parser.add_argument("--from-file", type=Path, help="tokenise the text of this token file again instead of streaming")
    parser.add_argument("--tokenizer", choices=sorted(TOKENIZERS), help="with --from-file: the tokenizer to encode with")
    parser.add_argument("--source-tokenizer", choices=sorted(TOKENIZERS), default="gpt2")
    parser.add_argument("--skip", type=int, default=0, help="write only the rows after the first N of the stream")
    parser.add_argument("--prefix-sha256", help="with --skip: the hash those first N rows must have as a token file")
    args = parser.parse_args()
    if (args.skip > 0) != (args.prefix_sha256 is not None):
        parser.error("--skip and --prefix-sha256 go together")
    if args.join:
        print(join_token_files(args.join, args.out))
        return
    if args.contexts is None:
        parser.error("--contexts is required")
    if args.from_file is not None:
        if args.tokenizer is None:
            parser.error("--from-file needs --tokenizer")
        retokenize_file(args)
        return

    stream = datasets.load_dataset(DATASET, revision=REVISION, split="train", streaming=True)
    stream = stream.shuffle(seed=args.seed, buffer_size=args.buffer)
    tokens = np.empty((args.skip + args.contexts, args.context_length), dtype=np.int32)
    for row, example in enumerate(stream.take(args.skip + args.contexts)):
        ids = example["input_ids"]
        if len(ids) != args.context_length:
            raise ValueError(f"row {row} has {len(ids)} tokens, expected {args.context_length}")
        tokens[row] = ids
        if (row + 1) % 10000 == 0:
            print(f"{row + 1} contexts", flush=True)
    source = {"dataset": DATASET, "revision": REVISION, "split": "train", "seed": args.seed,
              "shuffle_buffer": args.buffer, "datasets_version": datasets.__version__}
    if args.skip:
        tokens = rows_after(tokens, args.skip, args.prefix_sha256, args.out.with_suffix(".prefix-check.npy"))
        source.update({"rows_skipped": args.skip, "skipped_rows_sha256": args.prefix_sha256})
    manifest = save_token_file(args.out, tokens, source)
    print(manifest)
    sys.stdout.flush()
    os._exit(0)  # the streaming reader's threads can keep the interpreter from exiting


if __name__ == "__main__":
    main()
