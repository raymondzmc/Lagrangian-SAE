"""T4's arms as configs: a cross-layer transcoder on GPT-2 small, four ways of setting its sparsity."""

import copy
import json
import math

import pytest

from lsae.config import RunConfig
from lsae.data.tokens import save_token_file
from lsae.experiments import t1, t4
from lsae.run import execute

from helpers import tiny_model, tiny_tokens, unsettled
from test_t1_configs import differing

ARMS = ("J-quad-x0.5", "J-quad-x1", "J-quad-x2", "J-dual", "PL-TopK", "CL-TopK")


def dual(k=10, seed=42, **extra):
    return t4.config("J-dual", k, seed, step_size=10.0, proportional_gain=100.0, **extra)


def test_the_transcoder_and_its_schedule_are_shared_by_every_arm():
    base = RunConfig.model_validate(t4.config("CL-TopK", 10, 42))
    assert base.trainable.kind == "clt" and base.trainable.n_latents == 4096 and base.trainable.cross_layer
    assert not base.trainable.bias and base.trainable.normalise.kind == "mean_norm_sqrt_d"
    assert base.data.token_sha256 == t1.TOKEN_SHA256 and base.site is None
    quarter = base.n_steps // 4
    assert base.trainable.activation.model_dump() == {"kind": "cross_layer_topk", "k": 120, "warmup_from": 1200,
                                                      "warmup_steps": quarter}
    for arm in ARMS:
        c = dual() if arm == "J-dual" else t4.config(arm, 10, 42)
        changed = differing(t4.config("CL-TopK", 10, 42), c)
        assert all(path.startswith(("run.", "trainable.activation", "trainable.aux", "objective.terms")) for path in changed), (arm, changed)


def test_the_jumprelu_baseline_is_the_published_one_with_the_quadratic_penalty_ramped_over_the_first_quarter():
    cfg = RunConfig.model_validate(t4.config("J-quad-x2", 10, 42))
    act = cfg.trainable.activation
    assert (act.kind, act.bandwidth) == ("jumprelu", 1.0) and act.initial_threshold == pytest.approx(math.exp(-3.5))
    assert cfg.trainable.aux.model_dump() == {"kind": "preact", "coefficient": 3e-6}
    (term,) = cfg.objective.terms
    assert (term.count, term.target, term.penalty.kind) == ("l0", 120.0, "quadratic_target")
    assert term.controller.model_dump() == {"kind": "ramp", "value": 10.0, "warmup_steps": cfg.n_steps // 4}
    assert RunConfig.model_validate(t4.config("J-quad-x1", 20, 0)).objective.terms[0].target == 240.0


def test_the_multiplier_arm_is_that_baseline_with_one_multiplier_on_the_total_in_place_of_the_penalty():
    quad, multiplier = t4.config("J-quad-x1", 10, 42), dual()
    assert differing(quad, multiplier) <= {"run.name", "run.arm", "objective.terms.0.penalty.kind", "objective.terms.0.penalty.rho",
                                           "objective.terms.0.controller.kind", "objective.terms.0.controller.value",
                                           "objective.terms.0.controller.warmup_steps", "objective.terms.0.controller.step_size",
                                           "objective.terms.0.controller.proportional_gain", "objective.terms.0.controller.initial",
                                           "objective.terms.0.target_warmup.start", "objective.terms.0.target_warmup.steps",
                                           "objective.terms.0.target_warmup.shape"}
    cfg = RunConfig.model_validate(multiplier)
    (term,) = cfg.objective.terms
    assert term.penalty.kind == "hinge" and term.controller.kind == "pi" and term.sense == "upper"
    # the budget starts where the transcoder starts, at half of its 12 x 4,096 latents, and falls by a constant factor per step
    assert term.target_warmup.model_dump() == {"start": 24576.0, "steps": cfg.n_steps // 4, "shape": "geometric"}
    with pytest.raises(ValueError, match="step"):
        t4.config("J-dual", 10, 42)


def test_the_top_k_arms_share_the_pooled_auxiliary_loss_and_differ_in_where_the_budget_is_spent():
    per_layer = RunConfig.model_validate(t4.config("PL-TopK", 20, 1))
    pooled = RunConfig.model_validate(t4.config("CL-TopK", 20, 1))
    assert per_layer.trainable.activation.kind == "layer_topk" and per_layer.trainable.activation.k == 20
    assert per_layer.trainable.activation.warmup_from == 200
    assert pooled.trainable.activation.k == 240
    assert per_layer.trainable.aux == pooled.trainable.aux
    assert pooled.trainable.aux.model_dump()["kind"] == "auxk" and pooled.trainable.aux.k == 240
    assert pooled.objective.terms == []


def test_static_configs_are_every_arm_that_needs_no_pilot():
    names = [c["run"]["name"] for c in t4.static_configs()]
    assert len(names) == len(set(names))
    assert "t4-J-quad-x0.5-k10-s42" in names and "t4-CL-TopK-k20-s1" in names and "t4-PL-TopK-k10-s42" in names
    assert not any("J-dual" in n for n in names)
    for c in t4.static_configs() + t4.pilot_configs():
        RunConfig.model_validate(c)


def test_the_multipliers_step_is_chosen_on_full_length_runs_of_one_cell_scored_on_the_validation_split():
    pilots = [RunConfig.model_validate(c) for c in t4.pilot_configs()]
    assert [p.run.name for p in pilots] == ["t4-J-dual-eta1-k10-s42", "t4-J-dual-eta10-k10-s42", "t4-J-dual-eta100-k10-s42"]
    final = RunConfig.model_validate(dual())
    for pilot in pilots:
        assert pilot.n_steps == final.n_steps == 25000 and pilot.eval.split == "val"
        assert differing(pilot.to_dict(), final.to_dict()) <= {
            "run.name", "run.arm", "eval.split", "objective.terms.0.controller.step_size",
            "objective.terms.0.controller.proportional_gain"}
        controller = pilot.objective.terms[0].controller
        assert controller.proportional_gain == 10 * controller.step_size


@pytest.mark.parametrize("arm", ARMS)
def test_every_arm_runs_through_the_loop_on_a_small_model(arm, tmp_path):
    c = dual() if arm == "J-dual" else t4.config(arm, 10, 42)
    c = json.loads(json.dumps(c))
    save_token_file(tmp_path / "tokens.npy", tiny_tokens(104), source={})
    c["run"].update({"out_dir": str(tmp_path / "runs"), "device": "cpu"})
    c["data"].update({"token_file": str(tmp_path / "tokens.npy"), "token_sha256": None, "train": [0, 80], "val": [80, 88], "test": [88, 104]})
    c["trainable"].update({"n_latents": 24, "dead_tokens": 100})
    c["trainable"]["normalise"]["batches"] = 2
    act = c["trainable"]["activation"]
    if act["kind"] != "jumprelu":                         # budgets sized for 2 layers of 24 latents
        act.update({"k": 2 if act["kind"] == "layer_topk" else 4, "warmup_from": 8 if act["kind"] == "cross_layer_topk" else 4, "warmup_steps": 5})
    if c["trainable"]["aux"]["kind"] == "auxk":
        c["trainable"]["aux"].update({"k": 4, "dead_tokens": 100})
    for term in c["objective"]["terms"]:
        term["target"] = 4.0
        if term["controller"]["kind"] == "ramp":
            term["controller"]["warmup_steps"] = 5
        if term.get("target_warmup"):
            term["target_warmup"].update({"start": 16.0, "steps": 5})
    c["optim"].update({"train_contexts": 80, "warmup_steps": 2})
    c["log"]["every_steps"] = 1
    c["eval"] = {"split": "test", "contexts": 16, "batch_contexts": 4, "spliced_loss": False}
    final = execute(RunConfig.model_validate(c), model=unsettled(tiny_model()))
    assert final["steps"] == 20 and math.isfinite(final["eval"]["fvu"]) and final["eval"]["l0"] > 0


# ------------------------------------------------------------------ choosing the multiplier's step


def pilot_run(root, eta, l0_tail, fvu, steps=25000):
    name = f"t4-J-dual-eta{eta:g}-k10-s42"
    (root / name).mkdir(parents=True)
    rows = [{"step": s, "l0": 5000.0} for s in range(0, steps // 2, 20)]
    rows += [{"step": steps // 2 + 20 * i, "l0": value} for i, value in enumerate(l0_tail)]
    (root / name / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (root / name / "final.json").write_text(json.dumps({"run": name, "steps": steps, "eval": {"fvu": fvu, "l0": l0_tail[-1]}}))


def test_no_step_is_chosen_until_every_candidate_has_finished(tmp_path):
    from lsae.experiments import t4_derive

    pilot_run(tmp_path, 1, [120.0] * 10, 0.30)
    pilot_run(tmp_path, 10, [120.0] * 10, 0.30)
    assert t4_derive.choose_step(tmp_path) == (None, [])
    assert t4_derive.dual_configs(tmp_path) == []


def test_the_step_chosen_holds_the_budget_without_oscillating_and_has_the_lowest_validation_error(tmp_path):
    from lsae.experiments import t4_derive

    pilot_run(tmp_path, 1, [150.0] * 10, 0.20)                      # the best error, but 25% over its budget
    pilot_run(tmp_path, 10, [119.0, 121.0] * 5, 0.31)               # on budget and steady
    pilot_run(tmp_path, 100, [100.0, 140.0] * 5, 0.30)              # on budget on average, swinging by a sixth
    chosen, notes = t4_derive.choose_step(tmp_path)
    assert chosen == {"step_size": 10.0, "proportional_gain": 100.0}
    assert "eta1: off by 25.0%" in notes[0] and "eta100: off by 0.0%, oscillation 16.7%" in notes[0]
    configs = t4_derive.dual_configs(tmp_path)
    assert [c["run"]["name"] for c in configs] == [f"t4-J-dual-k{k}-s{seed}" for k in (10, 20) for seed in (42, 0, 1)]
    for c in configs:
        controller = RunConfig.model_validate(c).objective.terms[0].controller
        assert (controller.step_size, controller.proportional_gain) == (10.0, 100.0)
        assert c["eval"]["split"] == "test"


def test_between_two_steady_candidates_the_lower_validation_error_wins(tmp_path):
    from lsae.experiments import t4_derive

    pilot_run(tmp_path, 1, [121.0] * 10, 0.33)
    pilot_run(tmp_path, 10, [119.0, 121.0] * 5, 0.31)
    pilot_run(tmp_path, 100, [120.0] * 10, 0.32)
    assert t4_derive.choose_step(tmp_path)[0]["step_size"] == 10.0


def test_when_no_candidate_holds_the_budget_nothing_is_chosen_and_the_note_says_so(tmp_path):
    from lsae.experiments import t4_derive

    for eta, level in ((1, 150.0), (10, 130.0), (100, 90.0)):
        pilot_run(tmp_path, eta, [level] * 10, 0.3)
    chosen, notes = t4_derive.choose_step(tmp_path)
    assert chosen is None and "no candidate" in notes[0] and "eta10: off by 8.3%" in notes[0]
    assert t4_derive.dual_configs(tmp_path) == []
