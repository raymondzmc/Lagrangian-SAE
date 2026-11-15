"""Stage 3b of the plan of 2026-11-14: the four fine-tune arms, their pilots, and the rule they are read by."""

import pytest

from lsae.config import RunConfig
from lsae.experiments import controller, finetune

from test_screen import differing

RATES = {"K0": 5e-5, "KA": 5e-5, "KB": 1e-5, "KC": 2e-4}


def by_name(configs):
    return {c["run"]["name"]: c for c in configs}


def test_the_pilots_are_every_arm_at_three_rates_on_seed_0_at_k_64_scored_on_validation_rows():
    pilots = by_name(finetune.pilot_configs())
    assert len(pilots) == 4 * 3
    for arm in finetune.ARMS:
        for rate in (1e-5, 5e-5, 2e-4):
            c = pilots[f"ftp-{arm}-lr{rate:g}-k64-s0"]
            cfg = RunConfig.model_validate(c)
            assert cfg.optim.lr == rate and cfg.optim.schedule == "constant" and cfg.run.test == "finetune-pilot"
            assert cfg.eval.split == "val" and cfg.eval.matched.split == "val"


def test_the_final_runs_are_the_four_arms_at_both_budgets_on_three_seeds_at_the_piloted_rates():
    runs = by_name(finetune.configs(RATES))
    assert len(runs) == 4 * 2 * 3
    for name, c in runs.items():
        cfg = RunConfig.model_validate(c)
        assert cfg.optim.lr == RATES[cfg.run.arm] and cfg.eval.split == "test" and cfg.run.test == "finetune"
        assert name == f"ft-{cfg.run.arm}-k{cfg.trainable.activation.k}-s{cfg.run.seed}"


def test_every_arm_trains_on_the_same_fresh_rows_in_the_same_order_for_a_fifth_of_the_base_runs_tokens():
    runs = by_name(finetune.configs(RATES))
    for arm in finetune.ARMS:
        c = runs[f"ft-{arm}-k16-s1"]
        assert c["data"]["token_file"] == finetune.TOKEN_FILE and c["data"]["train"] == [302000, 361200]
        assert c["data"]["val"] == [296000, 298000] and c["data"]["test"] == [298000, 302000] and c["data"]["order_seed"] == 1
        assert c["optim"]["train_contexts"] == 59200 == round(0.2 * 296000) and c["data"]["batch_contexts"] == 32
        assert c["eval"]["matched"]["target_l0"] == 16.0


def test_the_batchtopk_arms_continue_the_base_run_and_differ_from_each_other_in_the_loss_alone():
    runs = by_name(finetune.configs(RATES))
    k0, ka = runs["ft-K0-k64-s42"], runs["ft-KA-k64-s42"]
    base = by_name(controller.reference_configs())["c2-BatchTopK-b32-k64-s42"]
    assert k0["run"]["init_from"] == ka["run"]["init_from"] == "starts/c2-BatchTopK-b32-k64-s42"
    assert differing(k0, ka) == {"run.name", "run.arm", "trainable.divergence"}
    assert "divergence" not in k0["trainable"] and ka["trainable"]["divergence"] == {"kind": "balanced_kl"}
    assert differing(k0, base) <= {"run.name", "run.arm", "run.test", "run.init_from", "data.token_file", "data.token_sha256", "data.train",
                                   "optim.lr", "optim.schedule", "optim.warmup_steps", "optim.train_contexts", "log.every_steps"}
    assert k0["trainable"]["activation"] == base["trainable"]["activation"]


def test_the_hybrid_arms_start_from_the_warm_start_run_and_differ_in_whether_the_offsets_are_free():
    runs = by_name(finetune.configs(RATES))
    kb, kc = runs["ft-KB-k16-s0"], runs["ft-KC-k16-s0"]
    assert kb["run"]["init_from"] == kc["run"]["init_from"] == "starts/c2-warm-10+bw-0.03-b32-k16-s0"
    assert differing(kb, kc) == {"run.name", "run.arm", "trainable.activation.free", "optim.lr"}
    assert kc["trainable"]["activation"] == {"kind": "hybrid", "k": 16, "bandwidth": 0.03, "initial_threshold": 0.001,
                                             "normalised": {"gain": controller.GAIN}, "free": True,
                                             "average_from_step": 9250 + 1850 - 92}
    assert kc["objective"]["terms"] == [] and kc["trainable"]["divergence"] == {"kind": "balanced_kl"}
    apart = {path for path in differing(kc, runs["ft-KA-k16-s0"]) if not path.startswith("trainable.activation.")}
    assert apart == {"run.name", "run.arm", "run.init_from", "optim.lr"}   # the gate and where it starts; nothing else


# ------------------------------------------------------------------------------------- reading


def final(arm, k, seed, loss, dense=0.01, test="finetune", name=None, lr=None):
    scored = {"explained_variance": 0.9, "ce_delta": loss, "l0": float(k), "dense_frac": dense, "dead_frac": 0.0, "kl": loss}
    run = name or f"ft-{arm}-k{k}-s{seed}"
    return {"run": run, "arm": arm, "seed": seed, "test": test, "eval": scored, "eval_matched": scored, "lr": lr}


def test_the_rate_of_each_arm_is_the_one_with_the_lowest_matched_loss_increase_in_its_pilots():
    pilots = [final(arm, 64, 0, loss, test="finetune-pilot", name=f"ftp-{arm}-lr{rate:g}-k64-s0")
              for arm, losses in {"K0": (0.3, 0.2, 0.25), "KA": (0.2, 0.15, 0.1), "KB": (0.1, 0.2, 0.3), "KC": (0.2, 0.1, 0.3)}.items()
              for rate, loss in zip((1e-5, 5e-5, 2e-4), losses)]
    assert finetune.chosen_rates(pilots) == {"K0": 5e-5, "KA": 2e-4, "KB": 1e-5, "KC": 5e-5}
    with pytest.raises(ValueError, match="KC"):
        finetune.chosen_rates([p for p in pilots if not p["run"].startswith("ftp-KC-lr5e-05")])


def finals(kc=0.08, ka=0.1, kb=0.1, k0=0.12, **one):
    out = []
    for k in (16, 64):
        for seed in (42, 0, 1):
            for arm, loss in (("K0", k0), ("KA", ka), ("KB", kb), ("KC", kc)):
                out.append(final(arm, k, seed, one.get(f"{arm}_k{k}_s{seed}", loss)))
    return out


def test_the_free_gate_passes_when_it_is_more_than_5_percent_under_both_controls_in_every_seed_at_both_budgets():
    verdict = finetune.rule(finals())
    assert verdict["passed"] is True and verdict["check"] == "KA beats K0 by more than the margin in every seed"
    assert verdict["cells"][(16, 42)] == {"vs_KA": pytest.approx(-0.2), "vs_KB": pytest.approx(-0.2), "ok": True}


def test_one_seed_inside_5_percent_of_either_control_fails_it():
    assert finetune.rule(finals(KC_k64_s0=0.096))["passed"] is False
    assert finetune.rule(finals(KB_k16_s1=0.084))["passed"] is False


def test_the_implementation_check_is_reported_when_the_divergence_does_not_help_batchtopk():
    verdict = finetune.rule(finals(KA_k16_s42=0.118))
    assert verdict["check"].startswith("FAILED: KA does not beat K0") and verdict["passed"] is None


def test_more_dense_latents_under_the_free_gate_than_under_batchtopk_calls_for_the_adapter_rerun():
    assert finetune.rule(finals())["dense"] == []
    runs = finals()
    next(f for f in runs if f["run"] == "ft-KC-k64-s1")["eval_matched"]["dense_frac"] = 0.02
    assert finetune.rule(runs)["dense"] == [(64, 1)]


def test_the_recorded_prediction_follows_the_price_ratio():
    assert finetune.predicted(2.5) == "fail" and finetune.predicted(12.0) == "pass" and finetune.predicted(5.0) == "no prediction"
