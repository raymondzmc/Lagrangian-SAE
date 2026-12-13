"""The reading rules of the five checks of 25 Nov (plans/archive/2026-11-25-before-b-and-c.md)."""
import pytest

from lsae.experiments import followup as F
from lsae.experiments import neurons


def final(arm, seed, kl, validation=None):
    return {"run": f"nq-{arm}-K{neurons.DRIFT_K}-s{seed}", "eval_matched": {"kl": kl, "active": float(neurons.DRIFT_K)},
            "validation": [{"kl": validation}] if validation is not None else []}


def pilots(scores):
    return [final(F._arm(rate), 42, kl, validation=kl) for rate, kl in scores.items()]


def test_item_1_trains_the_missing_pilot_then_the_other_seeds_at_the_chosen_rate():
    have = pilots({1e-5: 0.10, 1e-4: 0.19, 1e-3: 0.66})
    assert [c["run"]["name"] for c in F.item1_configs(have)] == ["nq-topk-uniform+rcorr-lr1e-06-K35016-s42"]
    assert F.item1_rate(have) is None
    have += pilots({1e-6: 0.30})
    assert F.item1_rate(have) == 1e-5
    seeds = F.item1_configs(have)
    assert [c["run"]["name"] for c in seeds] == [f"nq-topk-uniform+rcorr-lr1e-05-K35016-s{s}" for s in (0, 1)]
    assert all(c["optim"]["lr"] == 1e-5 and c["trainable"]["correction"] == "recon_skip" for c in seeds)


def test_item_1_pilots_one_more_decade_only_when_the_lowest_rate_of_the_grid_is_chosen():
    have = pilots({1e-6: 0.09, 1e-5: 0.10, 1e-4: 0.19, 1e-3: 0.66})
    assert [c["optim"]["lr"] for c in F.item1_configs(have)] == [1e-7] and F.item1_rate(have) is None
    have += pilots({1e-7: 0.2})
    assert F.item1_rate(have) == 1e-6 and [c["run"]["seed"] for c in F.item1_configs(have)] == [0, 1]


def test_item_1_reads_beats_either_way_or_neither():
    base = pilots({1e-6: 0.3, 1e-4: 0.19, 1e-3: 0.66})
    mask = [final(neurons.SLOW, s, 0.114) for s in (42, 0, 1)]

    def verdict(kls):
        seeds = [final(F._arm(1e-5), s, kl, validation=kl if s == 42 else None) for s, kl in zip((42, 0, 1), kls)]
        return F.item1_verdict(base + mask + seeds)["standing"]
    assert verdict([0.09, 0.09, 0.09]) == "the correction beats the mask"
    assert verdict([0.106, 0.106, 0.106]) == "neither"                      # lower in every seed, 7% on the mean
    assert verdict([0.09, 0.09, 0.115]) == "neither"                        # not lower in every seed
    assert verdict([0.14, 0.14, 0.14]) == "the mask beats the correction"
    assert F.item1_verdict(base + mask) is None


def test_the_role_rule_needs_the_margin_in_every_seed():
    assert F.role_verdict([0.30, 0.30, 0.30], [0.24, 0.23, 0.24]) == "the mask is the more faithful stand-in"
    assert F.role_verdict([0.30, 0.30, 0.30], [0.24, 0.26, 0.24]) == "neither"
    assert F.role_verdict([0.20, 0.20, 0.20], [0.26, 0.27, 0.26]) == "the correction is the more faithful stand-in"


def test_the_share_of_the_gain_a_variant_keeps():
    assert F.recovered({"kl_nothing": 2.0, "kl_trained": 1.0, "kl_scalar": 1.1}, "scalar") == pytest.approx(0.9)


def cell(test, arm, k, kls, seeds=(42, 0, 1)):
    return [{"run": f"{test}-{arm}-K{k}-s{s}", "eval_matched": {"kl": kl, "active": float(k)}} for s, kl in zip(seeds, kls)]


def scale_finals(gpt_scale, qwen_scale, gpt_joint, qwen_joint):
    return (cell("ngl", "topk-uniform+remix", 1848, [0.20] * 3) + cell("nq", "topk-uniform+remix", 5832, [0.50] * 3)
            + cell("ngl", "topk-uniform+scale", 1848, gpt_scale) + cell("nq", "topk-uniform+scale", 5832, qwen_scale)
            + cell("ngl", "M-dual+scale-joint", 1848, gpt_joint) + cell("nq", "M-dual+scale-joint", 5832, qwen_joint))


def test_step_2_trains_seed_42_first_and_the_other_seeds_only_when_top_k_is_within_30_percent_on_both_models():
    first = F.scale_configs(cell("ngl", "topk-uniform+remix", 1848, [0.20] * 3))
    assert sorted(c["run"]["name"] for c in first) == ["ngl-M-dual+scale-joint-K1848-s42", "ngl-topk-uniform+scale-K1848-s42",
                                                        "nq-M-dual+scale-joint-K5832-s42", "nq-topk-uniform+scale-K5832-s42"]
    by_name = {c["run"]["name"]: c for c in first}
    top, joint = by_name["nq-topk-uniform+scale-K5832-s42"], by_name["nq-M-dual+scale-joint-K5832-s42"]
    assert top["trainable"]["correction"] == "scale" and top["trainable"]["train"] == "correction" and top["optim"]["lr"] == 1e-4
    assert joint["trainable"]["correction"] == "scale" and joint["trainable"]["train"] == "both"
    assert joint["trainable"]["correction_lr"] == 1e-4 and joint["optim"]["lr"] == 0.1 and joint["objective"]["terms"][0]["target"] == 5832.0
    far = scale_finals([0.25], [0.70], [0.2], [0.5])           # Qwen: 0.70 is 40% above 0.50
    assert F.scale_more_seeds(far) is False and F.scale_configs(far) == []
    near = scale_finals([0.25], [0.64], [0.2], [0.5])
    assert F.scale_more_seeds(near) is True and len(F.scale_configs(near)) == 8
    assert {c["run"]["seed"] for c in F.scale_configs(near)} == {0, 1}


def test_step_2s_two_rules():
    assert F.scale_verdict(scale_finals([0.25], [0.64], [0.2], [0.5])) is None           # the other seeds are owed
    far = F.scale_verdict(scale_finals([0.25], [0.70], [0.2], [0.5]))
    assert far["preliminary"] and far["bias_and_rescale"] is False and far["mask_leads"] is True and far["seeds"] == [42]
    yes = F.scale_verdict(scale_finals([0.22] * 3, [0.57] * 3, [0.18] * 3, [0.48] * 3))
    assert yes["bias_and_rescale"] is True and yes["mask_leads"] is True and not yes["preliminary"]
    no = F.scale_verdict(scale_finals([0.22] * 3, [0.57, 0.57, 0.60], [0.18] * 3, [0.48, 0.48, 0.52]))
    assert no["bias_and_rescale"] is False and no["mask_leads"] is False      # one seed over 1.15; one seed over 0.85


def test_the_circuit_rule_withdraws_a_size_where_a_per_prompt_baseline_is_level_or_ahead():
    rows = [{"arm": arm, "share": share, "faithfulness": f} for share, values in
            ((0.02, (0.73, 0.40, 0.50)), (0.05, (0.91, 0.90, 0.50)), (0.10, (0.92, 0.50, 0.95)), (0.30, (0.95, 0.99, 0.99)))
            for arm, f in zip(("task-trained", "prompt-neurons", "prompt-pairs"), values)]
    v = F.circuit_verdict(rows)
    assert [v[s]["stands"] for s in F.SMALL_SHARES] == [True, False, False] and v[0.10]["best_baseline"] == 0.95


def test_the_noise_rule_asks_both_healthy_cells_to_be_outside_the_failing_range():
    def windows(reversal, net, half):
        return [{"median_reversal_rate": 0.5, "median_net_over_path": 0.0, "half_batch_sign_agreement": half}] + \
               [{"median_reversal_rate": reversal, "median_net_over_path": net}] * 3 + \
               [{"median_reversal_rate": reversal, "median_net_over_path": net, "half_batch_sign_agreement": half}]
    same = F.noise_verdict({"qwen 5%": windows(0.13, 0.2, 0.5), "gpt2 30%": windows(0.13, 0.2, 0.51)})
    assert same == {"reversal": False, "net_over_path": False, "half_batch": False}
    apart = F.noise_verdict({"qwen 5%": windows(0.05, 0.5, 0.6), "gpt2 30%": windows(0.08, 0.4, 0.7)})
    assert apart == {"reversal": True, "net_over_path": True, "half_batch": True}
    one = F.noise_verdict({"qwen 5%": windows(0.05, 0.5, 0.6), "gpt2 30%": windows(0.13, 0.2, 0.5)})
    assert one == {"reversal": False, "net_over_path": False, "half_batch": False}


def test_the_healthy_instrumented_runs_are_the_two_cells_at_rate_0_1_with_their_paths_kept():
    a, b = F.healthy_instrumented_configs()
    assert a["run"]["name"] == "nq-M-dual-inst-K5832-s42" and b["run"]["name"] == "ng-M-dual-inst-K11064-s42"
    assert all(c["trainable"]["instrument"] and c["optim"]["lr"] == 0.1 and len(c["log"]["snapshot_at"]) == 21 for c in (a, b))
