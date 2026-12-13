"""The plan of 25 Nov for Qwen3-0.6B and Qwen3-1.7B (plans/archive/2026-11-25-qwen3.md): settings, waves and rate rules."""
import pytest

from lsae.config import RunConfig
from lsae.experiments import neurons
from lsae.experiments import qwen3 as Q

S6, S17 = Q.SETTINGS


def test_the_two_models_and_their_budgets_are_the_plans():
    assert (S6.model, S6.n_layers, S6.n_neurons, S6.budgets) == ("Qwen/Qwen3-0.6B", 28, 3072, (868, 4312, 8596, 25816))
    assert (S17.model, S17.n_layers, S17.n_neurons, S17.budgets) == ("Qwen/Qwen3-1.7B", 28, 6144, (1708, 8596, 17192, 51604))
    for setting in Q.SETTINGS:
        total = setting.n_layers * setting.n_neurons
        assert [round(k / total, 2) for k in setting.budgets] == [0.01, 0.05, 0.10, 0.30] and all(k % 28 == 0 for k in setting.budgets)
        assert neurons.budgets(setting) == list(setting.budgets) and neurons.steps(setting) == 5000
    assert S6.token_file == S17.token_file == neurons.QWEN.token_file


def test_wave_1_is_seed_42_of_both_rates_of_the_mask_and_the_correction_and_top_k_on_three_seeds():
    configs = {c["run"]["name"]: c for c in Q.wave1_configs()}
    assert len(configs) == 2 * 4 * (2 + 2 + 3)
    for c in configs.values():
        RunConfig.model_validate(c)
    slow, fast = configs["nq17-M-dual-lr0.01-K8596-s42"], configs["nq17-M-dual-K8596-s42"]
    assert slow["optim"]["lr"] == 0.01 and fast["optim"]["lr"] == 0.1
    # Qwen3-1.7B: batches of 2 contexts, two a step (4 contexts a step, 5,000 steps), the same 128 calibration contexts
    assert slow["data"]["batch_contexts"] == 2 and slow["optim"]["accumulate"] == 2 and RunConfig.model_validate(slow).n_steps == 5000
    assert slow["optim"]["train_contexts"] == 20000 and slow["trainable"]["calibration_batches"] == 64
    assert all(c["data"]["batch_contexts"] == 2 and c["trainable"]["calibration_batches"] == 64 for n, c in configs.items() if n.startswith("nq17"))
    assert all(c["optim"].get("accumulate", 1) == (2 if c["optim"].get("train_contexts", 0) else 1) for n, c in configs.items() if n.startswith("nq17"))
    assert all(c["optim"].get("accumulate", 1) == 1 and c["data"]["batch_contexts"] == 8 for n, c in configs.items() if n.startswith("nq06"))
    assert configs["nq06-M-dual-K868-s42"]["data"]["batch_contexts"] == 8
    corr = configs["nq06-topk-uniform+rcorr-lr1e-05-K25816-s42"]
    assert corr["optim"]["lr"] == 1e-5 and corr["trainable"]["correction"] == "recon_skip" and corr["trainable"]["mask"]["k"] == [922] * 28
    assert {"nq06-topk-uniform-K868-s0", "nq06-topk-uniform-K868-s1", "nq06-topk-uniform-K868-s42"} <= set(configs)


def mask(test, k, rate, validation):
    arm = "M-dual" if rate == 0.1 else "M-dual-lr0.01"
    return {"run": f"{test}-{arm}-K{k}-s42", "validation_matched": {"kl": validation}, "eval_matched": {"kl": validation}}


def corrected(test, k, rate, validation, seed=42):
    return {"run": f"{test}-topk-uniform+rcorr-{neurons.rate_tag(rate)}-K{k}-s{seed}", "validation": [{"kl": validation}],
            "eval_matched": {"kl": validation}}


def test_the_masks_rate_is_the_one_seed_42_scores_lower_on_validation_at_k():
    assert Q.mask_rate([mask("nq06", 868, 0.1, 0.5)], S6, 868) is None
    assert Q.mask_rate([mask("nq06", 868, 0.1, 0.5), mask("nq06", 868, 0.01, 0.6)], S6, 868) == 0.1
    assert Q.mask_rate([mask("nq06", 868, 0.1, 0.5), mask("nq06", 868, 0.01, 0.4)], S6, 868) == 0.01


def test_the_corrections_rate_takes_one_further_decade_on_the_side_of_the_better_pilot():
    first = [corrected("nq06", 868, 1e-5, 0.30), corrected("nq06", 868, 1e-4, 0.20)]
    assert Q.corrected_next(first[:1], S6, 868) is None and Q.corrected_rate(first[:1], S6, 868) is None
    assert Q.corrected_next(first, S6, 868) == 1e-3 and Q.corrected_rate(first, S6, 868) is None
    assert [c["run"]["name"] for c in Q.wave1b_configs(first)] == ["nq06-topk-uniform+rcorr-lr0.001-K868-s42"]
    worse = first + [corrected("nq06", 868, 1e-3, 0.9)]
    assert Q.corrected_next(worse, S6, 868) is None and Q.corrected_rate(worse, S6, 868) == 1e-4 and Q.wave1b_configs(worse) == []
    better = first + [corrected("nq06", 868, 1e-3, 0.1)]
    assert Q.corrected_rate(better, S6, 868) == 1e-3                       # kept, and no second further decade
    low = [corrected("nq06", 868, 1e-5, 0.10), corrected("nq06", 868, 1e-4, 0.20)]
    assert Q.corrected_next(low, S6, 868) == 1e-6
    assert Q.corrected_rate(low + [corrected("nq06", 868, 1e-6, 0.15)], S6, 868) == 1e-5


def test_wave_2_trains_the_other_seeds_at_the_kept_rates_and_the_joint_arm_at_both():
    finals = [mask("nq06", 868, 0.1, 0.5), mask("nq06", 868, 0.01, 0.4),
              corrected("nq06", 868, 1e-5, 0.10), corrected("nq06", 868, 1e-4, 0.20), corrected("nq06", 868, 1e-6, 0.15)]
    configs = {c["run"]["name"]: c for c in Q.wave2_configs(finals)}
    assert set(configs) == {f"nq06-M-dual-lr0.01-K868-s{s}" for s in (0, 1)} | {f"nq06-topk-uniform+rcorr-lr1e-05-K868-s{s}" for s in (0, 1)} | {
        f"nq06-M-dual+rcorr-joint-K868-s{s}" for s in (42, 0, 1)}
    joint = configs["nq06-M-dual+rcorr-joint-K868-s0"]
    assert joint["optim"]["lr"] == 0.01 and joint["trainable"]["correction_lr"] == 1e-5 and joint["trainable"]["train"] == "both"
    RunConfig.model_validate(joint)
    assert len(Q.wave2_configs(finals, joint_seeds=(42,))) == 5
    assert Q.wave2_configs(finals[:2]) and all("M-dual-lr0.01" in c["run"]["name"] for c in Q.wave2_configs(finals[:2]))
    assert Q.arms(finals, S6, 868) == {"Top-k alone": "topk-uniform", "Top-k + trained correction": "topk-uniform+rcorr-lr1e-05",
                                       "Learned mask": "M-dual-lr0.01", "Learned mask + trained correction": "M-dual+rcorr-joint"}


def test_the_count_for_a_fixed_kl_is_interpolated_in_logs_and_never_extrapolated():
    points = [(1000.0, 2.0), (10000.0, 0.5), (100000.0, 0.125)]
    assert Q.count_for_kl(points, 1.0) == pytest.approx(10 ** 3.5)        # halfway in log KL between 2 and 0.5
    assert Q.count_for_kl(points, 0.5) == pytest.approx(10000.0)
    assert Q.count_for_kl(points, 0.25) == pytest.approx(10 ** 4.5)
    assert Q.count_for_kl(points, 3.0) == "under" and Q.count_for_kl(points, 0.1) == "over" and Q.count_for_kl([], 1.0) is None


def test_the_timing_runs_are_a_hundred_steps_of_each_trained_arm_on_both_models():
    configs = Q.timing_configs()
    assert len(configs) == 6 and all(RunConfig.model_validate(c).n_steps == 100 for c in configs)
    assert {c["run"]["test"] for c in configs} == {"nq06", "nq17"}
