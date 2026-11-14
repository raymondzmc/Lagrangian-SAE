"""The small-scale screen's configs: every arm is A-nocal on the testbed with the one change its name says."""

import pytest

from lsae.config import RunConfig
from lsae.experiments import screen, t1


def differing(a, b, prefix=""):
    if isinstance(a, dict) and isinstance(b, dict):
        return {path for key in set(a) | set(b)
                for path in differing(a.get(key), b.get(key), f"{prefix}{key}.")}
    return set() if a == b else {prefix.rstrip(".")}


def changed(arm, k=16):
    paths = differing(screen.config("A-nocal", k, 42), screen.config(arm, k, 42))
    return {p for p in paths if p not in ("run.name", "run.arm")}


def test_every_config_validates_and_is_named_after_its_arm_k_and_seed():
    all_configs = screen.reference_configs() + screen.stage1_configs()
    assert len(all_configs) == 4 * 2 * 3 + len(screen.STAGE1_ARMS) * 2
    for c in all_configs:
        cfg = RunConfig.model_validate(c)
        assert cfg.run.name == f"sc-{cfg.run.arm}-k{int(c['objective']['terms'][0]['target']) if c['objective']['terms'] and c['objective']['terms'][0]['count'] == 'l0' else c['trainable']['activation']['k']}-s{cfg.run.seed}"
        assert cfg.n_steps == 5000 and cfg.run.test == "screen"


def test_the_shared_arms_are_t1s_arms_apart_from_the_testbed():
    """What differs from T1's config of the same arm is size, model and data, never the method."""
    testbed = {"run.name", "run.test", "run.device", "model.name", "site.input", "site.target", "data.token_file",
               "data.token_sha256", "data.train", "data.val", "data.test", "data.batch_contexts", "data.activation_cache",
               "trainable.recon.space", "trainable.recon.reduction", "trainable.recon.scale",
               "trainable.n_latents", "trainable.aux.k", "trainable.aux.dead_tokens", "optim.warmup_steps",
               "optim.train_contexts", "eval.contexts", "eval.batch_contexts"}
    for arm in screen.REFERENCE_ARMS:
        extra = {"trainable.activation.threshold_momentum", "trainable.activation.threshold_start_step"} if arm == "BatchTopK" else set()
        assert differing(t1.config(arm, 16, 42), screen.config(arm, 16, 42)) <= testbed | extra, arm


@pytest.mark.parametrize("arm, paths", [
    ("A", {"trainable.calibration"}),
    ("bw-0.03", {"trainable.activation.bandwidth"}),
    ("sched-30", {"objective.terms"}),
    ("pregrad", {"trainable.activation.pre_gradient"}),
    ("warm-30", {"trainable.activation.warm_start"}),
    ("auxdual", {"trainable.aux.coefficient", "objective.terms"}),
    ("hc-t0.03", {"trainable.activation.kind", "trainable.activation.bandwidth", "trainable.activation.temperature",
                  "trainable.activation.beta", "trainable.activation.stretch", "objective.terms"}),
    ("relu-tanh10", {"trainable.activation.kind", "trainable.activation.bandwidth", "trainable.activation.initial_threshold",
                     "trainable.activation.surrogate", "trainable.activation.tanh_scale", "objective.terms"}),
])
def test_an_arm_changes_only_what_its_name_says(arm, paths):
    assert changed(arm) == paths


def test_a_schedule_tightens_the_budget_geometrically_over_its_share_of_training():
    term = screen.config("sched-30", 64, 42)["objective"]["terms"][0]
    assert term["target_warmup"] == {"start": 1024.0, "steps": 1500, "shape": "geometric"}
    assert term["controller"]["kind"] == "dual_ascent"
    assert screen.config("sched-30-pi", 64, 42)["objective"]["terms"][0]["controller"]["kind"] == "pi"


def test_a_warm_start_lasts_its_share_of_training_at_the_arms_budget():
    warm = screen.config("warm-10", 64, 42)["trainable"]["activation"]["warm_start"]
    assert warm == {"k": 64, "steps": 500, "threshold_momentum": 0.99}


def test_the_dead_share_multiplier_replaces_the_fixed_auxiliary_coefficient():
    for arm in ("auxdual", "BatchTopK-auxdual"):
        c = screen.config(arm, 16, 42)
        assert c["trainable"]["aux"]["coefficient"] == 0.0
        dead = c["objective"]["terms"][-1]
        assert dead["count"] == "dead" and dead["target"] == 0.01 and dead["controller"]["initial"] == 1 / 32
    assert len(screen.config("BatchTopK-auxdual", 16, 42)["objective"]["terms"]) == 1


def test_parts_joined_by_a_plus_are_all_applied():
    assert changed("bw-0.03+pregrad") == changed("bw-0.03") | changed("pregrad")


def test_a_longer_run_scales_every_length_and_reads_the_cache_of_the_longer_split():
    base = screen.config("warm-30", 16, 42)
    long = screen.scaled(base, tokens=1.85)
    RunConfig.model_validate(long)
    assert long["run"]["name"] == "scL-warm-30-k16-s42"
    assert long["data"]["train"] == [0, 296000] and long["data"]["activation_cache"] == screen.LONG_CACHE != screen.CACHE
    assert long["optim"]["train_contexts"] == 9250 * 32 and long["optim"]["warmup_steps"] == 616
    assert long["trainable"]["activation"]["warm_start"]["steps"] == 2775
    assert long["trainable"]["aux"]["dead_tokens"] == 1_850_000
    assert long["run"]["test"] == "screen-long"   # read apart from the runs at the testbed's own size
    assert differing(base, long) == {"run.name", "run.test", "data.train", "data.activation_cache", "optim.train_contexts",
                                     "optim.warmup_steps", "trainable.aux.dead_tokens",
                                     "trainable.activation.warm_start.steps"}


def test_a_wider_run_changes_the_width_only():
    base = screen.config("BatchTopK", 16, 42)
    wide = screen.scaled(base, width=2.0)
    assert differing(base, wide) == {"run.name", "run.test", "trainable.n_latents"} and wide["trainable"]["n_latents"] == 8192
    assert wide["run"]["test"] == "screen-wide"
    assert wide["run"]["name"] == "scW-BatchTopK-k16-s42"


# ------------------------------------------------------------------ reading the screen's results


def final(arm, k, seed, ev, loss=None, l0=None, test="screen"):
    return {"run": f"sc-{arm}-k{k}-s{seed}", "test": test, "arm": arm, "seed": seed, "objective": {},
            "eval": {"l0": float(k if l0 is None else l0), "explained_variance": ev,
                     "ce_delta": 3 * (0.9 - ev) if loss is None else loss, "dead_frac": 0.0, "dense_frac": 0.0}}


def grid(arm, ev16, ev64, seeds=(42, 0, 1), **kwargs):
    return [final(arm, k, seed, ev + 0.0001 * i, **kwargs) for k, ev in ((16, ev16), (64, ev64)) for i, seed in enumerate(seeds)]


REFERENCE = grid("A", 0.70, 0.80) + grid("A-nocal", 0.72, 0.82) + grid("BatchTopK", 0.73, 0.83) + grid("TopK", 0.71, 0.82)


def test_the_testbed_passes_when_it_reproduces_t1s_reading_of_the_shared_arms():
    assert screen.gate(REFERENCE) == (True, ["k=16: A-nocal beats A; BatchTopK beats A", "k=64: A-nocal beats A; BatchTopK beats A"])
    flat = grid("A", 0.72, 0.80) + [f for f in REFERENCE if f["arm"] != "A"]
    passed, lines = screen.gate(flat)
    assert not passed and lines[0] == "k=16: A-nocal matches A; BatchTopK beats A"


def test_the_testbed_is_not_judged_before_the_shared_arms_have_three_seeds():
    passed, lines = screen.gate([f for f in REFERENCE if f["seed"] == 42])
    assert not passed and "three seeds" in lines[0]


def test_a_variant_is_set_against_a_reference_by_seed_and_the_loss_decides():
    finals = REFERENCE + grid("warm-30", 0.74, 0.83)
    row = screen.against(finals, "warm-30", "BatchTopK", 16)
    assert row["verdict"] == "beats BatchTopK" and row["seeds"] == 3
    assert row["d_ev"] == pytest.approx(0.01) and row["d_loss"] == pytest.approx(-0.03)
    assert screen.against(finals, "warm-30", "BatchTopK", 64)["verdict"] == "matches BatchTopK"
    # explained variance ahead, spliced loss behind: the loss decides, as in T1
    mixed = REFERENCE + grid("x", 0.74, 0.83, loss=0.60)
    assert screen.against(mixed, "x", "BatchTopK", 16)["verdict"] == "is beaten by BatchTopK"


def test_a_variant_run_on_one_seed_is_compared_on_that_seed():
    finals = REFERENCE + grid("bw-0.03", 0.74, 0.83, seeds=(42,))
    row = screen.against(finals, "bw-0.03", "A-nocal", 16)
    assert row["seeds"] == 1 and row["d_ev"] == pytest.approx(0.02)


def test_stage_one_sends_on_the_best_setting_of_each_family_that_is_on_target_and_above_a_nocal():
    finals = (REFERENCE + grid("bw-0.03", 0.725, 0.825, seeds=(42,)) + grid("bw-0.1", 0.735, 0.83, seeds=(42,))
              + grid("warm-30", 0.74, 0.815, seeds=(42,))            # below A-nocal at k=64
              + grid("pregrad", 0.75, 0.85, seeds=(42,), l0=20.0)    # off target at k=16 (and at k=64)
              + grid("hc-t0.03", 0.73, 0.825, seeds=(42,)))
    assert screen.advancing(finals) == ["bw-0.1", "hc-t0.03"]


def test_candidates_are_ranked_by_their_distance_from_batchtopk_and_must_beat_a_nocal_somewhere():
    finals = (REFERENCE + grid("warm-30", 0.74, 0.84) + grid("bw-0.1", 0.728, 0.829)
              + grid("sched-30", 0.721, 0.821)       # matches A-nocal at both budgets
              + grid("hc-t0.03", 0.727, 0.826, seeds=(42,)))   # one seed only: not ranked
    ranked = screen.ranking(finals)
    assert [r["arm"] for r in ranked] == ["warm-30", "bw-0.1", "sched-30"]
    assert ranked[0]["mean_d_ev"] == pytest.approx(0.01) and ranked[0]["candidate"] and ranked[1]["candidate"]
    assert not ranked[2]["candidate"]
    assert ranked[0]["standing"] == {16: "beats BatchTopK", 64: "beats BatchTopK"}
    assert ranked[1]["standing"] == {16: "matches BatchTopK", 64: "matches BatchTopK"}


def test_the_testbeds_loss_is_t1s_function_of_the_normalised_error():
    """T1: per-element squared error in the model's units, i.e. out_scale ** 2 / width times the normalised sum."""
    recon = screen.config("A", 16, 42)["trainable"]["recon"]
    assert recon == {"space": "normalised", "reduction": "sum", "scale": pytest.approx(102.65 ** 2 / 768, rel=1e-3)}


def test_the_longer_reference_runs_are_the_shared_arms_at_every_seed_and_budget():
    long = screen.long_reference_configs()
    assert len(long) == 24 and {c["run"]["name"] for c in long} >= {"scL-A-k16-s0", "scL-BatchTopK-k64-s42"}
    assert all(RunConfig.model_validate(c).n_steps == 9250 for c in long)


def test_stage_1b_widens_two_ranges_and_combines_settings_and_every_config_validates():
    made = screen.stage1b_configs()
    assert len(made) == 16 and all(RunConfig.model_validate(c) for c in made)
    assert screen.config("bw-1", 16, 42)["trainable"]["activation"]["bandwidth"] == 1.0
    assert screen.config("sched-70", 16, 42)["objective"]["terms"][0]["target_warmup"]["steps"] == 3500
    combined = screen.config("warm-10+bw-0.1", 64, 42)["trainable"]["activation"]
    assert combined["bandwidth"] == 0.1 and combined["warm_start"]["steps"] == 500
    assert screen.family("bw-1") == "bw" and screen.family("warm-10+bw-0.1") == "warm-10+bw-0.1"


def test_the_second_hard_concrete_family_keeps_the_count_from_the_encoder_and_changes_nothing_else():
    a, b = screen.config("hc-t0.01", 16, 42), screen.config("hcsg-t0.01", 16, 42)
    assert differing(a, b) == {"run.name", "run.arm", "trainable.activation.penalty_to_encoder"}
    assert b["trainable"]["activation"]["penalty_to_encoder"] is False and screen.family("hcsg-t0.003") == "hcsg"
    assert {c["run"]["arm"] for c in screen.stage1b_configs()} >= {"hcsg-t0.01", "hcsg-t0.003"}


def test_the_error_targeted_arm_puts_the_sparsity_coefficient_under_a_controller_that_follows_the_error():
    c = screen.config("fvu", 16, 42, fvu_target=0.19)
    assert RunConfig.model_validate(c).run.name == "sc-fvu-k16-s42"
    assert changed_from(c) == {"objective.terms"}
    (term,) = c["objective"]["terms"]
    assert term["count"] == "l0" and term["driven_by"] == "fvu" and term["target"] == 0.19 and term["sense"] == "lower"
    assert term["penalty"] == {"kind": "linear"} and term["controller"]["initial"] == 0.0
    with pytest.raises(ValueError, match="finished"):
        screen.config("fvu", 16, 42)


def changed_from(c):
    paths = differing(screen.config("A-nocal", 16, 42), c)
    return {p for p in paths if p not in ("run.name", "run.arm")}


def test_the_error_target_is_what_batchtopk_trains_to_in_its_last_tenth_averaged_over_seeds(tmp_path):
    import json

    for seed, level in ((42, 0.20), (0, 0.22)):
        run = tmp_path / f"sc-BatchTopK-k16-s{seed}"
        run.mkdir()
        rows = [{"step": 20 * i, "fvu": 1.0 if i < 90 else level} for i in range(100)]
        (run / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        (run / "final.json").write_text("{}")
    assert screen.fvu_target(tmp_path, 16) == pytest.approx(0.21)
    with pytest.raises(ValueError, match="k=64"):
        screen.fvu_target(tmp_path, 64)


def test_stage_two_runs_the_arms_sent_on_at_the_longer_length_on_three_seeds():
    made = screen.stage2_configs(["warm-10", "bw-0.1"])
    assert len(made) == 12 and {c["run"]["test"] for c in made} == {"screen-long"}
    assert {c["run"]["name"] for c in made} >= {"scL-warm-10-k16-s0", "scL-bw-0.1-k64-s1"}
    assert all(RunConfig.model_validate(c).n_steps == 9250 for c in made)


def test_stage_1c_varies_the_warm_start_with_a_wide_kernel_one_setting_at_a_time():
    made = {c["run"]["arm"]: c for c in screen.stage1c_configs() if c["run"]["name"].endswith("k16-s42")}
    base = screen.config("warm-10+bw-0.1", 16, 42)
    assert len(screen.stage1c_configs()) == 6 and all(RunConfig.model_validate(c) for c in screen.stage1c_configs())
    for arm, path in (("warm-10+bw-0.03", "trainable.activation.bandwidth"), ("warm-10+bw-0.3", "trainable.activation.bandwidth"),
                      ("warm-30+bw-0.1", "trainable.activation.warm_start.steps")):
        assert differing(base, made[arm]) == {"run.name", "run.arm", path}


# ------------------------------------------------------------------ the three-seed stage on a rented GPU


def test_the_gpu_stage_is_the_longer_runs_on_cuda_without_a_cache_under_their_own_names():
    made = {c["run"]["name"]: c for c in screen.gpu_configs({16: 0.17, 64: 0.11})}
    long = screen.scaled(screen.config("warm-10+bw-0.1", 16, 0), tokens=screen.LONG)
    on_gpu = made["scG-warm-10+bw-0.1-k16-s0"]
    assert differing(long, on_gpu) == {"run.name", "run.test", "run.device", "data.activation_cache"}
    assert on_gpu["run"]["device"] == "cuda" and on_gpu["data"]["activation_cache"] is None and on_gpu["run"]["test"] == "screen-gpu"
    assert all(RunConfig.model_validate(c) for c in made.values())
    three_seed = [a for a in screen.REFERENCE_ARMS + screen.GPU_ARMS + ("fvu",)]
    assert {n for n in made if n.startswith("scG-")} == {f"scG-{a}-k{k}-s{s}" for a in three_seed for k in (16, 64) for s in (42, 0, 1)}
    assert made["scG-fvu-k64-s1"]["objective"]["terms"][0]["target"] == 0.11


def test_the_gpu_stage_also_runs_the_leading_arms_at_twice_the_width_on_one_seed():
    made = {c["run"]["name"]: c for c in screen.gpu_configs({16: 0.17, 64: 0.11})}
    wide = {n: c for n, c in made.items() if n.startswith("scGW-")}
    assert set(wide) == {f"scGW-{a}-k{k}-s42" for a in screen.GPU_WIDE_ARMS for k in (16, 64)}
    base = made["scG-BatchTopK-k16-s42"]
    assert differing(base, wide["scGW-BatchTopK-k16-s42"]) == {"run.name", "run.test", "trainable.n_latents"}
    assert wide["scGW-BatchTopK-k16-s42"]["trainable"]["n_latents"] == 8192
    assert wide["scGW-BatchTopK-k16-s42"]["run"]["test"] == "screen-gpu-wide"


def test_the_error_target_can_be_read_from_the_longer_runs(tmp_path):
    import json

    run = tmp_path / "scL-BatchTopK-k16-s42"
    run.mkdir()
    (run / "metrics.jsonl").write_text("\n".join(json.dumps({"step": i, "fvu": 0.17}) for i in range(20)) + "\n")
    (run / "final.json").write_text("{}")
    assert screen.fvu_target(tmp_path, 16, prefix="scL") == pytest.approx(0.17)
    with pytest.raises(ValueError):
        screen.fvu_target(tmp_path, 16)


def test_the_batch_size_sweep_keeps_the_tokens_and_scales_what_is_stated_in_steps():
    made = {c["run"]["name"]: c for c in screen.batch_configs()}
    assert len(made) == 24 and all(RunConfig.model_validate(c) for c in made.values())
    base = {c["run"]["name"]: c for c in screen.gpu_configs({16: 0.1, 64: 0.1})}["scG-BatchTopK-k16-s0"]
    small, large = made["scG-BatchTopK-b8-k16-s0"], made["scG-BatchTopK-b128-k16-s0"]
    assert small["optim"]["train_contexts"] == base["optim"]["train_contexts"] == large["optim"]["train_contexts"]
    assert RunConfig.model_validate(small).n_steps == 37000 and RunConfig.model_validate(large).n_steps == 2312
    assert small["optim"]["warmup_steps"] == 4 * base["optim"]["warmup_steps"]
    assert small["trainable"]["activation"]["threshold_start_step"] == 4 * base["trainable"]["activation"]["threshold_start_step"]
    assert small["trainable"]["activation"]["threshold_momentum"] == pytest.approx(0.99 ** 0.25)
    assert small["trainable"]["aux"] == base["trainable"]["aux"] and small["eval"] == base["eval"]
    assert differing(base, small) == {"run.name", "run.arm", "data.batch_contexts", "optim.warmup_steps", "log.every_steps",
                                      "trainable.activation.threshold_start_step", "trainable.activation.threshold_momentum"}
    assert made["scG-gthr-0.03-b8-k64-s1"]["trainable"]["activation"]["step_size"] == pytest.approx(0.0075)
    assert made["scG-gthr-0.03-b128-k64-s1"]["trainable"]["activation"]["step_size"] == pytest.approx(0.12)
