"""T3 configs whose values come from finished runs: the pilot's settings, then what the learned mask implies."""

import json

import pytest

from lsae.config import RunConfig
from lsae.experiments import t3, t3_derive


def write_pilot(root, eta, lr, counts, kl):
    name = f"t3-M-pilot-eta{eta:g}-lr{lr:g}-K1848-s42"
    (root / name).mkdir(parents=True)
    (root / name / "metrics.jsonl").write_text("".join(json.dumps({"step": 20 * i, "active": c}) + "\n" for i, c in enumerate(counts)))
    (root / name / "final.json").write_text(json.dumps({"run": name, "arm": f"M-pilot-eta{eta:g}-lr{lr:g}", "eval": {"kl": kl, "active": counts[-1]}}))


def all_pilots(root, skip=()):
    quality = {(0.01, 0.003): ([2300] * 10, 0.84), (0.01, 0.03): ([1950] * 10, 0.50), (0.1, 0.003): ([1899] * 10, 1.07),
               (0.1, 0.03): ([1900, 1800, 1824, 1830, 1820, 1826, 1822, 1824, 1826, 1824], 0.496),
               (0.1, 0.1): ([1850] * 10, 0.60), (0.3, 0.1): ([1700, 2000] * 5, 0.45)}
    for (eta, lr), (counts, kl) in quality.items():
        if (eta, lr) not in skip:
            write_pilot(root, eta, lr, counts, kl)


def test_the_pilot_chosen_meets_the_budget_within_two_percent_and_has_the_lowest_divergence(tmp_path):
    all_pilots(tmp_path)
    chosen, notes = t3_derive.choose_pilot(tmp_path)
    assert chosen == {"step_size": 0.1, "proportional_gain": 1.0, "lr": 0.03}      # 0.496 beats 0.60; the 0.45 run oscillates
    assert any("eta0.1-lr0.03" in n for n in notes)


def test_no_choice_is_made_until_every_pilot_has_finished(tmp_path):
    all_pilots(tmp_path, skip={(0.3, 0.1)})
    assert t3_derive.choose_pilot(tmp_path) == (None, [])
    assert t3_derive.dual_configs(tmp_path) == []


def test_the_learned_mask_is_configured_from_the_chosen_pilot_for_every_budget_and_seed(tmp_path):
    all_pilots(tmp_path)
    configs = t3_derive.dual_configs(tmp_path)
    assert len(configs) == 9
    for c in configs:
        cfg = RunConfig.model_validate(c)
        assert cfg.optim.lr == 0.03 and cfg.objective.terms[0].controller.step_size == 0.1
        assert cfg.run.arm == "M-dual" and cfg.n_steps == 2500


def write_dual(root, budget, seed, coefficient, per_layer):
    name = f"t3-M-dual-K{budget}-s{seed}"
    (root / name).mkdir(parents=True)
    final = {"run": name, "arm": "M-dual", "objective": {"active": {"mean_last_10pct": coefficient, "final": coefficient}},
             "eval": {"active": sum(per_layer), "active_per_layer": per_layer, "kl": 0.5}}
    (root / name / "final.json").write_text(json.dumps(final))


def test_the_fixed_coefficient_is_what_the_multiplier_implies_per_active_neuron_and_twice_and_half(tmp_path):
    all_pilots(tmp_path)
    write_dual(tmp_path, 1848, 42, coefficient=3.0, per_layer=[150.0] * 11 + [190.4])
    configs, notes = t3_derive.from_dual(tmp_path)
    fixed = {c["run"]["arm"]: RunConfig.model_validate(c) for c in configs if c["run"]["arm"].startswith("M-fixed")}
    assert sorted(fixed) == ["M-fixed-x0.5", "M-fixed-x1", "M-fixed-x2"]
    assert fixed["M-fixed-x1"].objective.terms[0].controller.value == pytest.approx(3.0 / 1848)
    assert fixed["M-fixed-x2"].objective.terms[0].controller.value == pytest.approx(2 * 3.0 / 1848)
    assert fixed["M-fixed-x1"].optim.lr == 0.03 and fixed["M-fixed-x1"].run.seed == 42


def test_the_reallocated_top_k_takes_the_learned_masks_per_layer_average(tmp_path):
    all_pilots(tmp_path)
    write_dual(tmp_path, 1848, 0, coefficient=3.0, per_layer=[150.0] * 11 + [190.4])
    configs, _ = t3_derive.from_dual(tmp_path)
    (realloc,) = [RunConfig.model_validate(c) for c in configs if c["run"]["arm"] == "topk-realloc"]
    assert realloc.trainable.mask.k == [150] * 11 + [190] and realloc.run.seed == 0 and realloc.n_steps == 0


def test_the_uniform_baseline_is_added_at_the_learned_masks_sparsity_when_its_neighbours_do_not_bracket_it(tmp_path):
    all_pilots(tmp_path)
    write_dual(tmp_path, 1848, 1, coefficient=3.0, per_layer=[170.5] * 12)          # 2,046 active: above 1,848 + 6%
    configs, notes = t3_derive.from_dual(tmp_path)
    extra = [RunConfig.model_validate(c) for c in configs if c["run"]["arm"] == "topk-uniform"]
    assert [sum(c.trainable.mask.k) for c in extra] == [2052]                       # the next multiple of 12 above
    assert any("2046" in n and "bracket" in n for n in notes)


# ------------------------------------------------------------------ the second model


def test_the_second_models_configs_are_derived_from_its_own_runs(tmp_path):
    q = t3.QWEN
    budget = q.budgets[1]
    for eta, lr in t3.PILOTS:
        name = f"t3q-M-pilot-eta{eta:g}-lr{lr:g}-K{budget}-s42"
        (tmp_path / name).mkdir()
        level = budget if (eta, lr) == (0.1, 0.03) else budget * 1.5
        (tmp_path / name / "metrics.jsonl").write_text("".join(json.dumps({"active": level}) + "\n" for _ in range(10)))
        (tmp_path / name / "final.json").write_text(json.dumps({"eval": {"kl": 0.2}}))
    assert t3_derive.choose_pilot(tmp_path) == (None, [])                      # GPT-2's pilots are not there
    chosen, notes = t3_derive.choose_pilot(tmp_path, q)
    assert chosen == {"step_size": 0.1, "proportional_gain": 1.0, "lr": 0.03} and "eta0.1-lr0.03" in notes[0]
    duals = t3_derive.dual_configs(tmp_path, q)
    assert [c["run"]["name"] for c in duals][:2] == ["t3q-M-dual-K2328-s42", "t3q-M-dual-K2328-s0"] and len(duals) == 9
    assert RunConfig.model_validate(duals[0]).model.name == "Qwen/Qwen2.5-0.5B"

    name = "t3q-M-dual-K2328-s42"
    (tmp_path / name).mkdir()
    per_layer = [2328 / 24] * 24
    (tmp_path / name / "final.json").write_text(json.dumps({
        "objective": {"active": {"mean_last_10pct": 0.5}}, "eval": {"active": 2328.0, "active_per_layer": per_layer}}))
    configs, _ = t3_derive.from_dual(tmp_path, q)
    assert sorted(c["run"]["name"] for c in configs) == [
        "t3q-M-fixed-x0.5-K2328-s42", "t3q-M-fixed-x1-K2328-s42", "t3q-M-fixed-x2-K2328-s42", "t3q-topk-realloc-K2328-s42"]
    realloc = RunConfig.model_validate(next(c for c in configs if "realloc" in c["run"]["name"]))
    assert realloc.trainable.mask.k == [97] * 24
