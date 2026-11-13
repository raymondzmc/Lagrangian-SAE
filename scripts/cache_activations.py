"""Write the training activations a config reads: ``python scripts/cache_activations.py configs/screen-ref/<run>.yaml``.

The file named by the config's ``data.activation_cache`` gets the input site's activations
for every position of the config's train split, in row order and half precision. Every
config that names the same model, site, token file and train split can then read it; a run
checks the cache's first batch against the model before trusting it.
"""

import argparse
import time
from pathlib import Path

from lsae.config import load_config
from lsae.data.activations import write_activation_cache
from lsae.data.tokens import TokenStore
from lsae.run import load_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--batch-contexts", type=int, default=64)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if cfg.data.activation_cache is None:
        parser.error("the config names no activation_cache")
    if Path(cfg.data.activation_cache).exists():
        parser.error(f"{cfg.data.activation_cache} exists; remove it to write it again")
    store = TokenStore(cfg.data.token_file)
    if cfg.data.token_sha256 is not None and store.sha256() != cfg.data.token_sha256:
        parser.error(f"{cfg.data.token_file} is not the file the config names by its hash")
    started = time.time()
    shape = write_activation_cache(load_model(cfg.model.name, cfg.run.device), cfg.site.input,
                                   store.rows(cfg.data.train), cfg.data.activation_cache,
                                   batch_contexts=args.batch_contexts, device=cfg.run.device)
    print(f"wrote {cfg.data.activation_cache}: {shape} in {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
