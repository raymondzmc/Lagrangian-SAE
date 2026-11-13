"""T1's arms as configs: each arm differs from arm A in what its row of the plan says, nothing else."""

import re

import pytest

from lsae.config import RunConfig
from lsae.experiments import t1

ALWAYS = {"run.name", "run.arm"}

# For every arm: the config subtrees allowed to differ from arm A at the same k and seed.
ALLOWED = {
    "A-rho0": {"objective.terms.0.penalty.rho"},
    "A-nocal": {"trainable.calibration"},
    "C-x0.5": {"trainable.activation.bandwidth", "trainable.recon", "objective.terms.0.penalty",
               "objective.terms.0.controller"},
    "C-x1": {"trainable.activation.bandwidth", "trainable.recon", "objective.terms.0.penalty",
             "objective.terms.0.controller"},
    "C-x2": {"trainable.activation.bandwidth", "trainable.recon", "objective.terms.0.penalty",
             "objective.terms.0.controller"},
    "C-nocal": {"trainable.activation.bandwidth", "trainable.recon", "objective.terms.0.penalty",
                "objective.terms.0.controller", "trainable.calibration"},
    "TopK": {"trainable.activation", "trainable.calibration", "objective.terms"},
    "BatchTopK": {"trainable.activation", "trainable.calibration", "objective.terms"},
    "tc-A": {"site", "trainable.pre_bias", "trainable.tied_init"},
}


def leaves(node, prefix=""):
    if isinstance(node, dict):
        out = {}
        for key, value in node.items():
            out.update(leaves(value, f"{prefix}.{key}" if prefix else str(key)))
        return out
    if isinstance(node, list):
        out = {prefix: len(node)} if not node else {}
        for index, value in enumerate(node):
            out.update(leaves(value, f"{prefix}.{index}"))
        return out
    return {prefix: node}


def differing(a: dict, b: dict) -> set[str]:
    la, lb = leaves(a), leaves(b)
    return {key for key in la.keys() | lb.keys() if la.get(key, "<absent>") != lb.get(key, "<absent>")}


def under(path: str, prefixes: set[str]) -> bool:
    return any(path == p or path.startswith(p + ".") for p in prefixes)


@pytest.mark.parametrize("arm", sorted(ALLOWED))
def test_an_arm_differs_from_arm_a_only_where_its_row_says(arm):
    base = t1.config("A", k=16, seed=42)
    other = t1.config(arm, k=16, seed=42)
    changed = differing(base, other) - ALWAYS
    stray = {path for path in changed if not under(path, ALLOWED[arm])}
    assert not stray, f"{arm} also changes {sorted(stray)}"
    untouched = {p for p in ALLOWED[arm] if not any(under(path, {p}) for path in changed)}
    assert not untouched, f"{arm} was expected to change {sorted(untouched)}"


def test_every_static_config_validates_and_is_named_after_its_arm_k_and_seed():
    configs = t1.static_configs()
    names = [c["run"]["name"] for c in configs]
    assert len(names) == len(set(names))
    for c in configs:
        cfg = RunConfig.model_validate(c)
        assert cfg.run.test == "t1"
    assert "t1-A-k16-s42" in names and "t1-tc-TopK-k64-s1" in names


def test_the_grid_has_the_runs_the_plan_lists():
    by_arm = {}
    for c in t1.static_configs():
        by_arm.setdefault(c["run"]["arm"], []).append(c)
    six = {"A", "A-rho0", "A-nocal", "C-x0.5", "C-x1", "C-x2", "C-nocal", "TopK", "BatchTopK",
           "tc-A", "tc-C-x1", "tc-TopK"}
    for arm in six:
        assert len(by_arm[arm]) == 6, arm  # two budgets, three seeds
    assert {arm for arm in by_arm if arm.startswith("E-pilot")} == {"E-pilot-kp1", "E-pilot-kp10", "E-pilot-kp100"}


def test_arm_a_carries_the_published_hyperparameters():
    cfg = RunConfig.model_validate(t1.config("A", k=16, seed=42))
    term = cfg.objective.terms[0]
    assert (term.target, term.sense, term.penalty.kind, term.penalty.rho) == (16.0, "upper", "hinge", 0.001)
    assert term.controller.model_dump() == {"kind": "dual_ascent", "step_size": 0.01, "cap": 5.0,
                                            "ema_momentum": 0.99, "initial": 0.0}
    assert cfg.trainable.activation.bandwidth == 0.01
    assert cfg.trainable.n_latents == 24576 and cfg.site.input == "blocks.8.hook_resid_pre"
    assert (cfg.optim.lr, cfg.optim.warmup_steps, cfg.optim.max_grad_norm) == (5e-4, 2500, 10.0)
    assert cfg.n_steps == 37500 and cfg.data.order_seed == 42


def test_arm_c_is_the_gemma_scope_2_recipe():
    cfg = RunConfig.model_validate(t1.config("C-x2", k=64, seed=0))
    term = cfg.objective.terms[0]
    assert term.penalty.kind == "quadratic_target" and term.target == 64.0
    assert term.controller.model_dump() == {"kind": "ramp", "value": 2.0, "warmup_steps": 25000}
    assert cfg.trainable.activation.bandwidth == 0.001 and cfg.trainable.activation.initial_threshold == 0.001
    assert cfg.trainable.recon.model_dump() == {"space": "normalised", "reduction": "sum", "scale": 1.0}


def test_the_uncapped_pilot_uses_the_relative_step_that_matches_the_paper_in_raw_units():
    cfg = RunConfig.model_validate(t1.config("E-pilot-kp10", k=64, seed=42))
    controller = cfg.objective.terms[0].controller
    assert controller.kind == "pi"
    assert controller.step_size == pytest.approx(0.01 * 64)
    assert controller.proportional_gain == pytest.approx(10 * 0.01 * 64)
    assert cfg.optim.train_contexts < 300000 and cfg.eval.split == "val"


def test_dependent_arms_take_their_coefficient_as_an_argument():
    b = RunConfig.model_validate(t1.config("B", k=16, seed=42, coefficient=0.73))
    assert b.objective.terms[0].controller.model_dump() == {"kind": "fixed", "value": 0.73}
    assert b.objective.terms[0].penalty.model_dump() == {"kind": "hinge", "rho": 0.0}
    d = RunConfig.model_validate(t1.config("D-mid", k=16, seed=42, coefficient=0.045))
    assert d.objective.terms[0].penalty.kind == "linear"
    with pytest.raises(ValueError, match="coefficient"):
        t1.config("B", k=16, seed=42)


def test_smoke_configs_cover_every_kind_of_arm_at_cpu_size():
    configs = t1.smoke_configs()
    arms = {c["run"]["arm"] for c in configs}
    assert {"A", "A-nocal", "B", "C-x1", "D-mid", "E", "TopK", "BatchTopK", "tc-A", "tc-TopK"} <= arms
    for c in configs:
        cfg = RunConfig.model_validate(c)
        assert cfg.run.device == "cpu" and cfg.n_steps <= 16


def test_timing_configs_are_t1_runs_cut_short_and_nothing_else():
    configs = {c["run"]["arm"]: c for c in t1.timing_configs()}
    # one per kind of training step: both activations with a penalty, both top-k variants, both sites
    assert set(configs) == {"A", "C-x1", "TopK", "BatchTopK", "tc-A", "tc-TopK"}
    for arm, c in configs.items():
        cfg = RunConfig.model_validate(c)
        assert (cfg.run.name, cfg.run.test, cfg.run.device) == (f"timing-{arm}", "timing", "cuda")
        # set-up and evaluation cost what they cost in the real run: only the length differs
        assert differing(t1.config(arm, k=16, seed=42), c) == {"run.name", "run.test", "optim.train_contexts"}, arm
        assert 300 <= cfg.n_steps <= 37500 // 10


def test_timing_runs_of_a_and_topk_go_past_the_point_where_latents_can_count_as_dead():
    for arm in ("A", "TopK"):
        cfg = RunConfig.model_validate(next(c for c in t1.timing_configs() if c["run"]["arm"] == arm))
        tokens = cfg.n_steps * cfg.data.batch_contexts * 1023
        assert tokens >= 2 * cfg.trainable.aux.dead_tokens, arm  # so the auxiliary loss's cost is in the timing


def test_every_t1_run_names_the_same_token_file_by_its_hash():
    assert re.fullmatch("[0-9a-f]{64}", t1.TOKEN_SHA256) and re.fullmatch("[0-9a-f]{64}", t1.SMOKE_TOKEN_SHA256)
    assert t1.TOKEN_SHA256 != t1.SMOKE_TOKEN_SHA256
    assert {c["data"]["token_sha256"] for c in t1.static_configs()} == {t1.TOKEN_SHA256}
    assert {c["data"]["token_sha256"] for c in t1.timing_configs()} == {t1.TOKEN_SHA256}
    assert {c["data"]["token_sha256"] for c in t1.smoke_configs()} == {t1.SMOKE_TOKEN_SHA256}


def test_the_batchtopk_timing_run_lasts_until_it_has_an_inference_threshold():
    cfg = RunConfig.model_validate(next(c for c in t1.timing_configs() if c["run"]["arm"] == "BatchTopK"))
    assert cfg.n_steps > cfg.trainable.activation.threshold_start_step  # or it could not be evaluated


def test_the_supplement_is_t1_with_the_decoder_bias_started_at_the_data_mean_and_nothing_else():
    configs = t1.supplement_configs()
    assert sorted(c["run"]["name"] for c in configs) == sorted(
        f"t1s-{arm}-k{k}-s42" for arm in ("A", "C-x1", "TopK", "BatchTopK") for k in (16, 64))
    for c in configs:
        cfg = RunConfig.model_validate(c)
        assert cfg.run.test == "t1s" and cfg.trainable.bias_init == "mean"
        original = t1.config(c["run"]["arm"], k=int(cfg.objective.terms[0].target) if cfg.objective.terms else cfg.trainable.activation.k, seed=42)
        assert differing(original, c) == {"run.name", "run.test", "trainable.bias_init"}
        assert RunConfig.model_validate(original).trainable.bias_init == "zeros"   # T1 itself is unchanged


def test_the_follow_up_to_arm_c_changes_its_bandwidth_its_warm_up_or_both_and_nothing_else():
    a, c = t1.config("A", 16, 42), t1.config("C-x1", 16, 42)
    a_bandwidth, c_bandwidth = a["trainable"]["activation"]["bandwidth"], c["trainable"]["activation"]["bandwidth"]
    controller = {"objective.terms.0.controller.kind", "objective.terms.0.controller.value",
                  "objective.terms.0.controller.warmup_steps"}
    names = {"run.name", "run.arm"}

    wide = t1.config("C-bwA", 16, 42)
    assert differing(c, wide) == names | {"trainable.activation.bandwidth"}
    assert wide["trainable"]["activation"]["bandwidth"] == a_bandwidth != c_bandwidth

    sudden = t1.config("C-nowarm", 16, 42)
    assert differing(c, sudden) <= names | controller and differing(c, sudden) > names
    assert sudden["objective"]["terms"][0]["controller"] == {"kind": "fixed", "value": 1.0}   # C's final coefficient from step 0
    assert sudden["trainable"]["activation"]["bandwidth"] == c_bandwidth

    both = t1.config("C-bwA-nowarm", 16, 42)                    # the run the plan names
    assert differing(c, both) <= names | controller | {"trainable.activation.bandwidth"}
    assert both["trainable"]["activation"]["bandwidth"] == a_bandwidth
    assert both["objective"]["terms"][0]["controller"] == {"kind": "fixed", "value": 1.0}


def test_the_follow_up_is_one_seed_of_each_variant_at_both_budgets():
    configs = t1.followup_configs()
    assert [c["run"]["name"] for c in configs] == [
        f"t1-{arm}-k{k}-s42" for arm in ("C-bwA-nowarm", "C-bwA", "C-nowarm") for k in (16, 64)]
    for c in configs:
        RunConfig.model_validate(c)


def test_arm_c_is_also_run_at_lower_coefficients_down_to_a_two_thousandth_on_one_seed():
    configs = t1.c_extension_configs()
    scales = ("0.25", "0.125", "0.0625", "0.03125", "0.0078125", "0.001953125", "0.00048828125")
    assert [c["run"]["name"] for c in configs] == [f"t1-C-x{scale}-k{k}-s42" for scale in scales for k in (16, 64)]
    base = t1.config("C-x1", 16, 42)
    for c in configs[::2]:
        assert differing(base, c) == {"run.name", "run.arm", "objective.terms.0.controller.value"}
    values = [c["objective"]["terms"][0]["controller"]["value"] for c in configs[::2]]
    assert values == [1 / 4, 1 / 8, 1 / 16, 1 / 32, 1 / 128, 1 / 512, 1 / 2048]
    for c in configs:
        RunConfig.model_validate(c)
