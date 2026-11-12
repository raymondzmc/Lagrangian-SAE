"""The neuron mask through the shared loop: its evaluation, a trained run, an untrained baseline."""

import copy
import json

import pytest
import torch

from lsae.config import RunConfig
from lsae.data.tokens import save_token_file
from lsae.evaluation.mask import evaluate_mask
from lsae.run import evaluate_run, execute

from conftest import BASE_CONFIG
from helpers import tiny_model, tiny_tokens, unsettled
from test_mask import make, thresholds, tokens

PI = {"kind": "pi", "step_size": 0.5, "proportional_gain": 0.5, "initial": 0.0}


def mask_cfg(tmp_path, name="unit-mask", contexts=2024, train_contexts=1600, mask=None, terms=None) -> RunConfig:
    save_token_file(tmp_path / "tokens.npy", tiny_tokens(contexts), source={})
    d = copy.deepcopy(BASE_CONFIG)
    d["run"].update({"name": name, "arm": "M", "out_dir": str(tmp_path / "runs")})
    d["site"] = None
    d["data"].update({"token_file": str(tmp_path / "tokens.npy"), "train": [0, 2000], "val": [2000, 2008],
                      "test": [2008, 2024], "batch_contexts": 8})
    d["trainable"] = {"kind": "neuron_mask", "calibration_batches": 2,
                      "mask": mask or {"kind": "threshold", "bandwidth": 0.2, "initial_active": 16.0}}
    if terms is None:
        terms = [{"count": "active", "target": 8.0, "sense": "upper", "penalty": {"kind": "hinge", "rho": 0.0},
                  "controller": PI}]
    d["objective"] = {"terms": terms}
    d["optim"].update({"lr": 2e-2, "train_contexts": train_contexts, "warmup_steps": 10, "max_grad_norm": None})
    d["log"]["every_steps"] = 1
    d["eval"] = {"split": "test", "contexts": 16, "batch_contexts": 8, "spliced_loss": False}
    return RunConfig.model_validate(d)


# ------------------------------------------------------------------ evaluation


def test_a_mask_that_keeps_everything_scores_as_the_model_itself():
    model = unsettled(tiny_model())
    m = thresholds(model)
    with torch.no_grad():
        m.threshold.fill_(0.0)
    result = evaluate_mask(model, m, tiny_tokens(16, seed=5), batch_contexts=8, drop_first_position=True, device="cpu")
    assert result["tokens"] == 16 * 11
    assert result["kl"] == pytest.approx(0.0, abs=1e-6) and result["ce_delta"] == pytest.approx(0.0, abs=1e-6)
    assert result["top1_agreement"] == 1.0
    assert result["active"] == pytest.approx(64.0, rel=0.02) and len(result["active_per_layer"]) == 2
    assert result["active_frac"] == pytest.approx(result["active"] / 64)


def test_the_clean_loss_is_the_models_own_next_token_loss_on_the_scored_positions():
    model = unsettled(tiny_model())
    rows = tiny_tokens(16, seed=5)
    result = evaluate_mask(model, thresholds(model), rows, batch_contexts=8, drop_first_position=True, device="cpu")
    reference = model(torch.from_numpy(rows).long(), return_type="loss", loss_per_token=True)[:, 1:].mean()
    assert result["ce_clean"] == pytest.approx(reference.item(), rel=1e-5)
    assert result["kl"] > 0 and result["top1_agreement"] < 1.0   # (on a random model the loss itself can go either way)
    assert result["ce_delta"] == pytest.approx(result["ce_masked"] - result["ce_clean"])


def test_a_top_k_mask_reports_exactly_its_k_in_every_layer():
    model = unsettled(tiny_model())
    m = make(model, kind="topk_layer", k=[3, 5])
    m.prepare([tokens()])
    result = evaluate_mask(model, m, tiny_tokens(16, seed=5), batch_contexts=8, drop_first_position=True, device="cpu")
    assert result["active_per_layer"] == [3.0, 5.0] and result["active"] == 8.0


# ------------------------------------------------------------------ through the loop


def test_a_mask_run_brings_the_active_neurons_down_to_its_budget(tmp_path):
    cfg = mask_cfg(tmp_path)
    model = unsettled(tiny_model())
    final = execute(cfg, model=model)
    rows = [json.loads(line) for line in (tmp_path / "runs" / "unit-mask" / "metrics.jsonl").read_text().splitlines()]
    assert final["steps"] == len(rows) == 200
    assert rows[0]["active"] == pytest.approx(16.0, rel=0.15)                       # starts at its percentiles
    tail = sum(r["active"] for r in rows[-40:]) / 40
    assert tail == pytest.approx(8.0, rel=0.1)                                      # ends at its budget
    assert {"kl", "active/coef", "active_l0", "active_l1", "threshold_mean"} <= set(rows[-1])
    assert final["eval"]["active"] == pytest.approx(8.0, rel=0.25) and final["eval"]["kl"] > 0
    assert final["objective"]["active"]["target"] == 8.0
    assert all(p.grad is None for p in model.parameters())


def test_training_the_thresholds_beats_leaving_them_at_their_percentiles(tmp_path):
    """At the same number of active neurons, learned thresholds lose less than untrained ones."""
    model = unsettled(tiny_model())
    learned = execute(mask_cfg(tmp_path, name="learned"), model=model)["eval"]
    untrained = execute(mask_cfg(tmp_path, name="percentile", train_contexts=0, terms=[],
                                 mask={"kind": "threshold", "bandwidth": 0.2, "initial_active": learned["active"]}),
                        model=model)["eval"]
    assert untrained["active"] == pytest.approx(learned["active"], rel=0.15)
    assert learned["kl"] < untrained["kl"]


def test_an_untrained_baseline_is_a_run_of_zero_steps_that_is_still_evaluated(tmp_path):
    cfg = mask_cfg(tmp_path, name="unit-topk", train_contexts=0, terms=[], mask={"kind": "topk_layer", "k": [3, 5]})
    final = execute(cfg, model=unsettled(tiny_model()))
    assert final["steps"] == 0 and final["objective"] == {}
    assert final["eval"]["active_per_layer"] == [3.0, 5.0]
    assert (tmp_path / "runs" / "unit-topk" / "checkpoint.pt").exists()


def test_a_saved_mask_run_can_be_scored_again(tmp_path):
    cfg = mask_cfg(tmp_path, train_contexts=160)
    model = unsettled(tiny_model())
    final = execute(cfg, model=model)
    again = evaluate_run(tmp_path / "runs" / "unit-mask", model=model)
    assert again["kl"] == pytest.approx(final["eval"]["kl"], rel=1e-6)
    assert again["active_per_layer"] == final["eval"]["active_per_layer"]


def test_a_neuron_mask_config_has_no_site_and_a_dictionary_config_must_have_one(tmp_path):
    cfg = mask_cfg(tmp_path)
    assert cfg.site is None
    broken = cfg.to_dict()
    broken["site"] = {"input": "blocks.1.hook_resid_pre", "target": "blocks.1.hook_resid_pre"}
    with pytest.raises(ValueError, match="site"):
        RunConfig.model_validate(broken)
    dictionary = copy.deepcopy(BASE_CONFIG)
    dictionary["site"] = None
    with pytest.raises(ValueError, match="site"):
        RunConfig.model_validate(dictionary)


def test_a_mask_run_on_a_gated_model_records_that_it_went_through_the_models_own_hooks(tmp_path):
    from helpers import tiny_gated_model

    plain = execute(mask_cfg(tmp_path, name="plain", train_contexts=16), model=unsettled(tiny_model()))
    gated = execute(mask_cfg(tmp_path, name="gated", train_contexts=16), model=unsettled(tiny_gated_model()))
    assert plain["activation_reader"] == "fused" and gated["activation_reader"] == "hooks"
    assert gated["steps"] == 2 and gated["eval"]["kl"] > 0
