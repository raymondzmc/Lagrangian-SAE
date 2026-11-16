"""The plan of 2026-11-16: BatchTopK's auxiliary loss tuned, then the warm start against it."""

import pytest

from lsae.config import RunConfig
from lsae.experiments import dead, scale

from test_screen import differing

WARM = "warm-10+bw-0.03"


def by_name(configs):
    return {c["run"]["name"]: c for c in configs}


def test_the_pilots_are_batchtopk_on_seed_0_at_both_budgets_under_four_auxiliary_settings():
    pilots = by_name(dead.pilot_configs())
    assert len(pilots) == 8
    assert set(pilots) == {f"dl-BatchTopK+w{w}M+c{c}-k{k}-s0" for w in ("2", "0.5") for c in (32, 8) for k in (16, 256)}
    c = pilots["dl-BatchTopK+w0.5M+c8-k256-s0"]
    RunConfig.model_validate(c)
    assert differing(c, scale.config("BatchTopK", 256, 0)) == {"run.name", "run.arm", "run.test", "trainable.aux.dead_tokens",
                                                              "trainable.aux.coefficient"}
    assert c["trainable"]["aux"] == {"k": 512, "coefficient": 0.125, "dead_tokens": 500_000}
    assert c["run"]["arm"] == "BatchTopK+w0.5M+c8" and c["run"]["test"] == "dead"


def test_the_missing_third_seed_at_256_is_stage_4s_config_for_both_arms():
    third = by_name(dead.third_seed_configs())
    assert third == by_name([scale.config("BatchTopK", 256, 1), scale.config(WARM, 256, 1)])
    assert len(by_name(dead.first_wave_configs())) == 10


def read(k, window, coefficient, ev):
    return {"run": f"dl-BatchTopK+{dead.tag((window, coefficient))}-k{k}-s0", "k": k,
            "aux": {"dead_tokens": window, "coefficient": coefficient}, "val": {"explained_variance": ev}}


def all_reads(best16=(2_000_000, 1 / 8), best256=(500_000, 1 / 32)):
    return [read(k, w, c, 0.9 + (0.01 if (w, c) == best else 0.0)) for k, best in ((16, best16), (256, best256))
            for w in dead.WINDOWS for c in dead.COEFFICIENTS]


def test_the_tuned_setting_is_the_pilot_with_the_best_validation_score_at_each_budget():
    assert dead.chosen(all_reads()) == {16: (2_000_000, 1 / 8), 256: (500_000, 1 / 32)}


def test_no_setting_is_chosen_until_all_four_pilots_at_a_budget_have_been_read():
    with pytest.raises(ValueError, match="k = 256"):
        dead.chosen(all_reads()[:-1])


def test_the_comparison_runs_both_arms_under_the_tuned_setting_and_takes_batchtopks_seed_0_from_the_pilot():
    runs = by_name(dead.comparison_configs({16: (2_000_000, 1 / 8), 256: (500_000, 1 / 32)}))
    assert len(runs) == 4 + 6
    assert "dl-BatchTopK+w2M+c8-k16-s42" in runs and "dl-BatchTopK+w2M+c8-k16-s1" in runs and "dl-BatchTopK+w2M+c8-k16-s0" not in runs
    assert all(f"dl-{WARM}+w0.5M+c32-k256-s{seed}" in runs for seed in (42, 0, 1))
    ours = runs[f"dl-{WARM}+w0.5M+c32-k256-s0"]
    assert differing(ours, scale.config(WARM, 256, 0)) == {"run.name", "run.arm", "run.test", "trainable.aux.dead_tokens"}
    assert ours["trainable"]["aux"]["dead_tokens"] == 500_000
    for c in runs.values():
        RunConfig.model_validate(c)


# ------------------------------------------------------------------------------------------------ the rule


def final(arm, k, seed, ev, loss=0.02, dead_frac=0.02, prefix="dl"):
    scores = {"l0": float(k), "explained_variance": ev, "ce_delta": loss, "dead_frac": dead_frac}
    return {"run": f"{prefix}-{arm}-k{k}-s{seed}", "arm": arm, "seed": seed, "eval": scores, "eval_matched": scores}


TUNED = {16: (2_000_000, 1 / 8), 256: (500_000, 1 / 32)}


def finals(warm_tuned=0.953, batchtopk_tuned=0.952, batchtopk_dead=0.03, pilot_dead=0.03, warm_t1=0.953):
    out = []
    for seed in dead.SEEDS:
        out += [final("BatchTopK", 256, seed, 0.948, dead_frac=0.11, prefix="s4"),
                final(WARM, 256, seed, warm_t1, dead_frac=0.028, prefix="s4"),
                final("BatchTopK+w0.5M+c32", 256, seed, batchtopk_tuned, dead_frac=batchtopk_dead),
                final(f"{WARM}+w0.5M+c32", 256, seed, warm_tuned, dead_frac=0.02)]
    out += [final(f"BatchTopK+{dead.tag(s)}", 256, 0, 0.94, dead_frac=pilot_dead) for s in dead.GRID if s != TUNED[256]]
    return out


def test_each_arm_is_read_at_its_better_setting():
    cell = dead.read_budget(finals(warm_tuned=0.940), TUNED, 256)
    assert cell["best"] == {"BatchTopK": "BatchTopK+w0.5M+c32", WARM: WARM}
    assert cell["lead"]["d_ev"] == pytest.approx(0.001)
    assert cell["dead"] == {"BatchTopK": pytest.approx(0.03), WARM: pytest.approx(0.028)}


def test_a_baseline_with_as_many_live_latents_and_no_lead_past_a_margin_means_the_lead_was_an_untuned_baseline():
    assert dead.outcome(finals(), TUNED, mechanism=True) == "untuned baseline"


def test_a_lead_past_a_margin_in_every_seed_with_the_dead_rate_matched_is_the_thresholds_own_effect():
    assert dead.outcome(finals(warm_tuned=0.960), TUNED, mechanism=None) == "own reason"


def test_a_baseline_no_setting_revives_with_the_lead_and_the_mechanism_is_latents_kept_alive():
    stuck = finals(warm_tuned=0.960, batchtopk_dead=0.09, pilot_dead=0.08)
    assert dead.outcome(stuck, TUNED, mechanism=True) == "keeps latents alive"
    assert dead.outcome(stuck, TUNED, mechanism=False) == "unresolved"
    assert dead.outcome(stuck, TUNED, mechanism=None) == "unresolved"


def test_anything_else_is_unresolved():
    assert dead.outcome(finals(batchtopk_dead=0.09, pilot_dead=0.02), TUNED, mechanism=True) == "unresolved"   # no lead, dead rate apart
    assert dead.outcome(finals(warm_tuned=0.960, batchtopk_dead=0.09, pilot_dead=0.02), TUNED, mechanism=True) == "unresolved"  # a setting did halve it


def test_no_outcome_is_read_before_every_run_is_in():
    assert dead.outcome(finals()[:-4], TUNED, mechanism=True) is None
