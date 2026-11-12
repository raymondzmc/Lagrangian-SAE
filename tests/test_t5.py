"""T5's arms as configs, and how one run on the toy model is read."""

import json

import pytest

from lsae.config import RunConfig
from lsae.experiments import t5
from test_t1_configs import differing


def test_the_standard_transcoders_differ_only_in_whether_latents_write_across_layers():
    plt, clt = t5.config("plt", 0), t5.config("clt", 0)
    assert differing(plt, clt) == {"run.name", "run.arm", "trainable.cross_layer"}
    cfg = RunConfig.model_validate(clt)
    assert cfg.is_toy and cfg.trainable.n_latents == 32 and cfg.trainable.activation.kind == "jumprelu"
    (term,) = cfg.objective.terms
    assert (term.count, term.penalty.kind, term.controller.kind) == ("l0", "linear", "ramp")


def test_the_floor_arm_adds_one_multiplier_holding_second_layer_l0_up():
    clt = t5.config("clt", 3)
    floor = t5.config("clt-floor", 3, floors=[1.0, 0.25])
    assert differing(clt, floor) - {"run.name", "run.arm"} <= {p for p in differing(clt, floor) if p.startswith("objective.terms.1")}
    term = RunConfig.model_validate(floor).objective.terms[1]
    assert (term.count, term.target, term.sense, term.penalty.kind, term.controller.kind) == ("l0_l1", 0.25, "lower", "hinge", "pi")
    with pytest.raises(ValueError, match="floors"):
        t5.config("clt-floor", 3)


def test_the_budget_arm_has_no_penalty_only_a_total_budget_and_a_floor_per_layer():
    cfg = RunConfig.model_validate(t5.config("clt-budget-floors", 1, floors=[1.0, 0.25]))
    terms = {(t.count, t.sense): t.target for t in cfg.objective.terms}
    assert terms == {("l0", "upper"): 1.25, ("l0_l0", "lower"): 1.0, ("l0_l1", "lower"): 0.25}
    assert all(t.controller.kind == "pi" for t in cfg.objective.terms)


def test_the_posts_penalty_and_its_proposed_fix_differ_only_in_which_decoder_norm_they_weigh_by():
    joined, separate = t5.config("clt-tanh", 0), t5.config("clt-tanh-separate", 0)
    assert differing(joined, separate) == {"run.name", "run.arm", "objective.terms.0.count"}
    assert RunConfig.model_validate(separate).objective.terms[0].count == "tanh_separate"


def test_static_configs_are_ten_seeds_of_every_arm_that_needs_no_other_run():
    names = [c["run"]["name"] for c in t5.static_configs()]
    assert len(names) == len(set(names)) == 40
    assert "t5-plt-s0" in names and "t5-clt-tanh-separate-s9" in names


def write_plt(root, seed, l0):
    (root / f"t5-plt-s{seed}").mkdir(parents=True)
    (root / f"t5-plt-s{seed}" / "final.json").write_text(json.dumps({"run": f"t5-plt-s{seed}", "eval": {"l0_per_layer": l0}}))


def test_floors_are_the_per_layer_transcoders_median_l0_by_layer(tmp_path):
    """The median, so that the floors and their sum are counts a transcoder can have on sixteen inputs."""
    assert t5.derived_configs(tmp_path) == []                       # until every per-layer run has finished
    for seed in t5.SEEDS:
        write_plt(tmp_path, seed, [1.0, 0.25] if seed % 3 else [0.9375, 0.3125])
    configs = t5.derived_configs(tmp_path)
    assert len(configs) == 20
    floor = RunConfig.model_validate(next(c for c in configs if c["run"]["name"] == "t5-clt-floor-s4"))
    assert floor.objective.terms[1].target == 0.25
    budget = RunConfig.model_validate(next(c for c in configs if c["run"]["name"] == "t5-clt-budget-floors-s4"))
    assert [term.target for term in budget.objective.terms] == [1.25, 1.0, 0.25]


# ------------------------------------------------------------------ reading one run


def result(accuracy=1.0, ablated=0.75, l1=0.25, share=1.0, features=()):
    return {"replacement_accuracy": accuracy, "ablated_accuracy": ablated, "model_ablated_accuracy": 0.75,
            "ablation_matches_model": abs(ablated - 0.75) < 1e-9, "l0_per_layer": [1.0, l1],
            "layer1_share_of_output": share, "layer1_features": list(features)}


def feature(fires_on, matches_and=False, only_true=True):
    return {"index": 0, "fires_on": fires_on, "matches_and": matches_and, "fires_only_on_true_cases": only_true,
            "reads_intermediates": 0.9}


def test_a_run_is_read_as_one_of_five_kinds():
    assert t5.classify(result(features=[feature(4, matches_and=True)])) == "faithful, one AND latent"
    assert t5.classify(result(features=[feature(2), feature(2)])) == "faithful, AND split over several latents"
    assert t5.classify(result(ablated=1.0, l1=0.0, share=0.0)) == "shortcut"
    assert t5.classify(result(ablated=0.875, share=0.5, features=[feature(1), feature(1)])) == "partly shortcut"
    assert t5.classify(result(ablated=1.0, l1=1.0, share=0.0, features=[feature(16, only_true=False)])) == "shortcut with spurious second-layer latents"
    assert t5.classify(result(accuracy=0.875)) == "inaccurate"


def test_an_arm_is_summarised_by_how_many_of_its_seeds_fall_in_each_kind():
    def run(arm, seed, **kwargs):
        return {"run": f"t5-{arm}-s{seed}", "test": "t5", "arm": arm, "seed": seed, "objective": {}, "eval": result(**kwargs)}

    finals = [run("plt", 0, features=[feature(2), feature(2)]), run("plt", 1, features=[feature(4, matches_and=True)]),
              run("clt", 0, ablated=1.0, l1=0.0, share=0.0), run("clt", 1, ablated=0.875, l1=0.125, share=0.5, features=[feature(1)]),
              run("clt", 2, accuracy=0.9375)]
    rows = {row["arm"]: row for row in t5.summarise(finals)}
    assert list(rows) == ["plt", "clt"]                                   # in the order the arms are defined
    assert rows["plt"]["seeds"] == 2 and rows["plt"]["faithful"] == 2
    assert rows["clt"]["kinds"] == {"shortcut": 1, "partly shortcut": 1, "inaccurate": 1} and rows["clt"]["faithful"] == 0
    assert rows["clt"]["l0"] == pytest.approx([1.0, (0.0 + 0.125 + 0.25) / 3])
    assert rows["clt"]["ablated"] == pytest.approx((1.0 + 0.875 + 0.75) / 3)
    assert rows["clt"]["share"] == pytest.approx((0.0 + 0.5 + 1.0) / 3)
    assert rows["clt"]["floor_met"] == 1                                  # seeds whose second layer fires as often as the per-layer one's
