"""Smoke test: every kind of T1 arm trains for a few steps on real GPT-2 small activations.

Needs the GPT-2 weights in the Hugging Face cache and the smoke token file
(``python scripts/build_tokens.py --contexts 256 --out data/tokens/openwebtext-gpt2-s42-smoke.npy``).
Run with ``pytest -m gpt2``; skipped when either is missing. It runs on the CPU unless
``LSAE_SMOKE_DEVICE`` names another device (``cuda`` on a rented machine, before any real run there).
"""

import json
import math
import os
from pathlib import Path

import pytest

from lsae.config import RunConfig
from lsae.experiments import t1
from lsae.run import execute, load_model

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = {c["run"]["arm"]: c for c in t1.smoke_configs()}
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
    except Exception as error:  # weights not cached and no network
        pytest.skip(f"GPT-2 small could not be loaded: {error}")


@pytest.mark.parametrize("arm", sorted(CONFIGS))
def test_arm_trains_and_is_evaluated(arm, gpt2, tmp_path):
    config = json.loads(json.dumps(CONFIGS[arm]))
    config["run"].update({"out_dir": str(tmp_path), "device": DEVICE})
    config["data"]["token_file"] = str(ROOT / config["data"]["token_file"])
    cfg = RunConfig.model_validate(config)
    final = execute(cfg, model=gpt2)

    rows = [json.loads(line) for line in (tmp_path / cfg.run.name / "metrics.jsonl").read_text().splitlines()]
    assert final["steps"] == len(rows) == 8
    assert all(math.isfinite(row["loss"]) and math.isfinite(row["grad_norm"]) for row in rows)
    assert rows[-1]["task_loss"] < rows[0]["task_loss"]
    assert final["activation_reader"] == "fused"  # checked against TransformerLens on the first batch
    for key in ("l0", "explained_variance", "ce_clean", "ce_spliced", "ce_zero"):
        assert math.isfinite(final["eval"][key]), key
    assert 2.5 < final["eval"]["ce_clean"] < 4.5  # GPT-2 small on OpenWebText
    if cfg.objective.terms:
        assert "l0/coef" in rows[0] and "l0" in final["objective"]
    if cfg.trainable.activation.kind == "topk":
        assert final["eval"]["l0"] == pytest.approx(cfg.trainable.activation.k)
