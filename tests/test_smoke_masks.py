"""Smoke test: every new kind of neuron-mask arm of the plan of 2026-11-17 runs at full batch size on real GPT-2 small.

Needs the GPT-2 weights and the smoke token file, like ``test_smoke_gpt2``; run with ``pytest -m gpt2``. On a rented
machine ``LSAE_SMOKE_DEVICE=cuda`` makes it the full-size check of memory and speed before any real run.
"""

import json
import math
import os
from pathlib import Path

import pytest

from lsae.config import RunConfig
from lsae.experiments import neurons
from lsae.run import execute, load_model

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = {c["run"]["arm"]: c for c in neurons.smoke_configs()}
DEVICE = os.environ.get("LSAE_SMOKE_DEVICE", "cpu")

pytestmark = pytest.mark.gpt2


@pytest.fixture(scope="session")
def gpt2():
    token_file = ROOT / next(iter(CONFIGS.values()))["data"]["token_file"]
    if not token_file.exists():
        pytest.skip(f"{token_file} is missing")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    try:
        return load_model("gpt2", DEVICE)
    except Exception as error:
        pytest.skip(f"GPT-2 small could not be loaded: {error}")


def test_the_mask_smoke_configs_validate():
    for c in CONFIGS.values():
        RunConfig.model_validate(c)


@pytest.mark.parametrize("arm", sorted(CONFIGS))
def test_mask_arm_runs_at_full_size_and_is_scored_at_a_matched_count(arm, gpt2, tmp_path):
    config = json.loads(json.dumps(CONFIGS[arm]))
    config["run"].update({"out_dir": str(tmp_path), "device": DEVICE})
    config["data"]["token_file"] = str(ROOT / config["data"]["token_file"])
    final = execute(RunConfig.model_validate(config), model=gpt2)
    assert math.isfinite(final["eval"]["kl"]) and final["eval"]["kl"] >= 0
    assert math.isfinite(final["eval_matched"]["kl"]) and final["eval_matched"]["active"] > 0
