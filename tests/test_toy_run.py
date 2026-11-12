"""A transcoder trained on the toy model through the shared loop (T5)."""

import json

import pytest

from lsae.config import RunConfig
from lsae.run import evaluate_run, execute

TOY = {
    "run": {"name": "unit-toy", "test": "unit", "arm": "clt", "seed": 0, "out_dir": "runs", "device": "cpu"},
    "model": {"name": "toy-xor-and"},
    "site": None,
    "data": {"kind": "toy", "steps": 300},
    "trainable": {"kind": "clt", "n_latents": 8, "cross_layer": True, "bias": False,
                  "activation": {"kind": "jumprelu", "bandwidth": 0.3, "initial_threshold": 0.03},
                  "normalise": {"kind": "unit_mean_sq", "batches": 1},
                  "aux": None, "tanh_scale": 4.0, "dead_tokens": 1600},
    "objective": {"terms": [{"count": "tanh_joined", "target": 1.0, "sense": "upper", "penalty": {"kind": "linear"},
                             "controller": {"kind": "fixed", "value": 0.01}}]},
    "optim": {"lr": 0.01, "betas": [0.9, 0.999], "eps": 1e-8, "schedule": "cosine", "warmup_steps": 10,
              "min_lr_factor": 0.1, "max_grad_norm": None, "train_contexts": 0},
    "log": {"every_steps": 10, "checkpoint_every_steps": None},
    "eval": None,
}


def toy_cfg(tmp_path, **run):
    d = json.loads(json.dumps(TOY))
    d["run"].update({"out_dir": str(tmp_path / "runs"), **run})
    return RunConfig.model_validate(d)


def test_a_toy_run_trains_on_all_sixteen_inputs_every_step_and_is_scored_by_the_toy_evaluation(tmp_path):
    cfg = toy_cfg(tmp_path)
    assert cfg.n_steps == 300
    final = execute(cfg)
    rows = [json.loads(line) for line in (tmp_path / "runs" / "unit-toy" / "metrics.jsonl").read_text().splitlines()]
    assert final["steps"] == 300 and final["tokens"] == 300 * 16
    assert rows[-1]["fvu"] < rows[0]["fvu"]                                    # it learns something
    assert {"l0_l0", "l0_l1", "tanh_joined/coef", "fvu_l1"} <= set(rows[-1])
    assert {"replacement_accuracy", "ablated_accuracy", "l0_per_layer", "layer1_faithful"} <= set(final["eval"])
    assert final["data"] == {"kind": "toy"} and final["activation_reader"] == "toy"


def test_a_toy_run_can_be_scored_again_from_its_checkpoint(tmp_path):
    final = execute(toy_cfg(tmp_path))
    again = evaluate_run(tmp_path / "runs" / "unit-toy")
    assert again["l0_per_layer"] == final["eval"]["l0_per_layer"]
    assert again["mse_per_layer"] == pytest.approx(final["eval"]["mse_per_layer"])


def test_toy_data_goes_with_the_toy_model_and_nothing_else(tmp_path):
    d = toy_cfg(tmp_path).to_dict()
    d["model"]["name"] = "gpt2"
    with pytest.raises(ValueError, match="toy"):
        RunConfig.model_validate(d)
    d = toy_cfg(tmp_path).to_dict()
    d["eval"] = {"split": "test", "contexts": 1, "batch_contexts": 1, "spliced_loss": False}
    with pytest.raises(ValueError, match="toy"):
        RunConfig.model_validate(d)
