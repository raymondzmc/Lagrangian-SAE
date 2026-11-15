"""End-to-end runs on a random two-layer transformer: what gets written and what it means."""

import copy
import json
import math

import pytest
import torch
import yaml

from lsae.config import RunConfig
from lsae.data.tokens import save_token_file
from lsae.run import evaluate_run, execute
from lsae.training.loop import lr_factor

from conftest import BASE_CONFIG
from helpers import tiny_model, tiny_tokens

TOPK = {"kind": "topk", "k": 4}


def make_cfg(tmp_path, contexts=88, name="unit-A", **edits) -> RunConfig:
    """Base config pointed at a fresh token file; ``edits`` are dotted paths, e.g. ``optim__lr``."""
    save_token_file(tmp_path / "tokens.npy", tiny_tokens(contexts), source={})
    d = copy.deepcopy(BASE_CONFIG)
    d["data"]["token_file"] = str(tmp_path / "tokens.npy")
    d["run"]["out_dir"] = str(tmp_path / "runs")
    d["run"]["name"] = name
    for path, value in edits.items():
        node = d
        *parents, leaf = path.split("__")
        for key in parents:
            node = node[key]
        node[leaf] = value
    return RunConfig.model_validate(d)


def long_run_edits():
    return {"data__train": [0, 2000], "data__val": [2000, 2008], "data__test": [2008, 2024],
            "optim__train_contexts": 2000, "optim__warmup_steps": 20, "log__every_steps": 1}


def rows(tmp_path, name):
    lines = (tmp_path / "runs" / name / "metrics.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines]


def test_lr_warms_up_linearly_then_follows_a_cosine_to_the_minimum_factor():
    assert lr_factor(0, n_steps=100, warmup_steps=10, min_factor=0.1) == pytest.approx(0.1)
    assert lr_factor(9, n_steps=100, warmup_steps=10, min_factor=0.1) == pytest.approx(1.0)
    assert lr_factor(10, n_steps=100, warmup_steps=10, min_factor=0.1) == pytest.approx(1.0)
    assert lr_factor(55, n_steps=100, warmup_steps=10, min_factor=0.1) == pytest.approx(0.55)
    assert lr_factor(100, n_steps=100, warmup_steps=10, min_factor=0.1) == pytest.approx(0.1)


def test_a_run_leaves_its_config_metrics_checkpoint_and_summary(tmp_path):
    cfg = make_cfg(tmp_path)
    final = execute(cfg, model=tiny_model())
    run_dir = tmp_path / "runs" / "unit-A"
    assert RunConfig.model_validate(yaml.safe_load((run_dir / "config.yaml").read_text())) == cfg
    assert (run_dir / "checkpoint.pt").exists()
    assert json.loads((run_dir / "final.json").read_text()) == final
    assert final["steps"] == 16 and final["tokens"] == 16 * 4 * 11
    assert {"explained_variance", "l0", "ce_delta", "frequency_histogram"} <= set(final["eval"])
    assert {"frac_at_zero", "frac_at_cap", "final", "mean_last_10pct", "target"} <= set(final["objective"]["l0"])
    assert "torch" in final["environment"]["versions"]


def test_metrics_rows_carry_what_a_constrained_run_is_read_by(tmp_path):
    execute(make_cfg(tmp_path), model=tiny_model())
    logged = rows(tmp_path, "unit-A")
    assert [r["step"] for r in logged] == [0, 2, 4, 6, 8, 10, 12, 14, 15]
    needed = {"step", "tokens", "loss", "task_loss", "penalty", "aux_loss", "lr", "grad_norm", "mse", "fvu",
              "l0", "l0/coef", "l0/ema", "l0/violation", "dead_frac", "dense_frac"}
    assert needed <= set(logged[0])


def test_thresholds_are_calibrated_on_the_first_training_batch(tmp_path):
    execute(make_cfg(tmp_path), model=tiny_model())
    # 44 tokens, 64 latents, target 4: each latent fires on round(4 * 44 / 64) = 3 tokens
    assert rows(tmp_path, "unit-A")[0]["l0"] == pytest.approx(64 * 3 / 44)


def test_the_same_config_gives_the_same_run(tmp_path):
    execute(make_cfg(tmp_path, name="first"), model=tiny_model())
    execute(make_cfg(tmp_path, name="second"), model=tiny_model())
    first, second = rows(tmp_path, "first"), rows(tmp_path, "second")
    assert [r["loss"] for r in first] == [r["loss"] for r in second]


def test_the_seed_changes_the_initialisation(tmp_path):
    execute(make_cfg(tmp_path, name="s0"), model=tiny_model())
    execute(make_cfg(tmp_path, name="s1", run__seed=1), model=tiny_model())
    assert rows(tmp_path, "s0")[0]["loss"] != rows(tmp_path, "s1")[0]["loss"]


def test_the_order_seed_changes_which_contexts_come_first(tmp_path):
    execute(make_cfg(tmp_path, name="file-order"), model=tiny_model())
    execute(make_cfg(tmp_path, name="shuffled", data__order_seed=1), model=tiny_model())
    assert rows(tmp_path, "file-order")[0]["fvu"] != rows(tmp_path, "shuffled")[0]["fvu"]


def test_a_finished_run_is_not_overwritten_unless_forced(tmp_path):
    cfg = make_cfg(tmp_path)
    execute(cfg, model=tiny_model())
    with pytest.raises(FileExistsError):
        execute(cfg, model=tiny_model())
    execute(cfg, model=tiny_model(), force=True)
    assert len(rows(tmp_path, "unit-A")) == 9  # rewritten, not appended


def budget_of_two():
    """The base term with its budget set to 2: below where this toy settles unaided (3 to 5)."""
    term = copy.deepcopy(BASE_CONFIG["objective"]["terms"][0])
    term["target"] = 2.0
    return [term]


def tail_l0(tmp_path):
    tail = rows(tmp_path, "unit-A")[-100:]
    return sum(r["l0"] for r in tail) / len(tail)


def test_the_multiplier_brings_l0_down_to_its_budget(tmp_path):
    cfg = make_cfg(tmp_path, contexts=2024, objective__terms=budget_of_two(), **long_run_edits())
    final = execute(cfg, model=tiny_model())
    assert 1.6 <= tail_l0(tmp_path) <= 2.2
    multiplier = final["objective"]["l0"]
    assert 0.0 < multiplier["final"] < 5.0   # settled inside its range, not at the cap
    assert multiplier["frac_at_cap"] == 0.0


def test_without_the_penalty_l0_stays_above_that_budget(tmp_path):
    execute(make_cfg(tmp_path, contexts=2024, objective__terms=[], **long_run_edits()), model=tiny_model())
    assert tail_l0(tmp_path) > 2.6


def test_the_mean_of_the_last_tenth_of_the_multiplier_is_recorded(tmp_path):
    cfg = make_cfg(tmp_path, contexts=2024, **long_run_edits())
    final = execute(cfg, model=tiny_model())
    coefs = [r["l0/coef"] for r in rows(tmp_path, "unit-A")]
    last = coefs[-50:]  # 500 steps, logged every step
    assert final["objective"]["l0"]["mean_last_10pct"] == pytest.approx(sum(last) / len(last))


def test_a_topk_run_needs_no_objective_and_hits_k_exactly(tmp_path):
    cfg = make_cfg(tmp_path, trainable__activation=TOPK, trainable__calibration=None, objective__terms=[])
    final = execute(cfg, model=tiny_model())
    assert final["objective"] == {}
    assert final["eval"]["l0"] == pytest.approx(4.0)
    assert "l0/coef" not in rows(tmp_path, "unit-A")[0]


def test_a_saved_run_can_be_evaluated_again_with_the_same_result(tmp_path):
    final = execute(make_cfg(tmp_path), model=tiny_model())
    again = evaluate_run(tmp_path / "runs" / "unit-A", model=tiny_model())
    assert again["explained_variance"] == pytest.approx(final["eval"]["explained_variance"], abs=1e-7)
    assert again["l0"] == pytest.approx(final["eval"]["l0"])


def test_the_saved_dictionary_respects_its_constraints(tmp_path):
    execute(make_cfg(tmp_path), model=tiny_model())
    state = torch.load(tmp_path / "runs" / "unit-A" / "checkpoint.pt", weights_only=True)["trainable"]
    assert torch.allclose(state["W_dec"].norm(dim=1), torch.ones(64), atol=1e-6)
    assert (state["threshold"] >= 0).all()
    assert int(state["steps"]) == 16


def test_a_transcoder_run_trains_and_is_scored_by_splicing_the_mlp_output(tmp_path):
    cfg = make_cfg(
        tmp_path,
        site__input="blocks.1.ln2.hook_normalized", site__target="blocks.1.hook_mlp_out",
        trainable__pre_bias=False, trainable__tied_init=False,
    )
    final = execute(cfg, model=tiny_model())
    assert final["eval"]["ce_zero"] != pytest.approx(final["eval"]["ce_clean"], abs=1e-4)
    assert final["eval"]["explained_variance"] < 1.0


def token_digest(tmp_path) -> str:
    save_token_file(tmp_path / "tokens.npy", tiny_tokens(88), source={})
    return json.loads((tmp_path / "tokens.json").read_text())["sha256"]


def test_a_run_records_the_hash_of_the_token_file_it_read(tmp_path):
    digest = token_digest(tmp_path)
    final = execute(make_cfg(tmp_path), model=tiny_model())
    assert final["data"] == {"token_file": str(tmp_path / "tokens.npy"), "token_sha256": digest}


def test_a_run_accepts_the_token_file_whose_hash_its_config_names(tmp_path):
    digest = token_digest(tmp_path)
    final = execute(make_cfg(tmp_path, data__token_sha256=digest), model=tiny_model())
    assert final["data"]["token_sha256"] == digest


def test_a_run_refuses_any_other_token_file_before_writing_anything(tmp_path):
    cfg = make_cfg(tmp_path, data__token_sha256="0" * 64)
    with pytest.raises(ValueError, match="sha256"):
        execute(cfg, model=tiny_model())
    assert not (tmp_path / "runs" / "unit-A").exists()


def test_scoring_a_run_again_checks_the_token_file_too(tmp_path):
    digest = token_digest(tmp_path)
    execute(make_cfg(tmp_path, data__token_sha256=digest), model=tiny_model())
    save_token_file(tmp_path / "tokens.npy", tiny_tokens(88, seed=1), source={})  # other tokens, same name
    with pytest.raises(ValueError, match="sha256"):
        evaluate_run(tmp_path / "runs" / "unit-A", model=tiny_model())


def test_the_run_record_names_the_installed_versions():
    from importlib.metadata import version

    from lsae.training.runlog import environment

    versions = environment("cpu")["versions"]
    assert versions["torch"] == torch.__version__
    assert versions["transformer_lens"] == version("transformer-lens")  # the package has no __version__


def test_the_run_record_says_how_activations_were_read(tmp_path):
    final = execute(make_cfg(tmp_path), model=tiny_model())
    assert final["activation_reader"] == "fused"


def test_a_run_can_read_its_training_activations_from_a_cache_and_says_so(tmp_path):
    from lsae.data.activations import write_activation_cache

    cfg = make_cfg(tmp_path)
    model = tiny_model()
    write_activation_cache(model, cfg.site.input, tiny_tokens(88)[:64], tmp_path / "cache.npy", batch_contexts=4, device="cpu")
    live = execute(cfg, model=model)
    stored = execute(make_cfg(tmp_path, name="unit-cached", data__activation_cache=str(tmp_path / "cache.npy")), model=model)
    assert stored["activation_reader"] == "cache"
    assert stored["eval"]["explained_variance"] == pytest.approx(live["eval"]["explained_variance"], abs=2e-3)


def test_a_batchtopk_run_logs_its_running_threshold(tmp_path):
    cfg = make_cfg(tmp_path, trainable__activation={"kind": "batchtopk", "k": 4, "threshold_momentum": 0.9,
                                                    "threshold_start_step": 0},
                   trainable__calibration=None, objective__terms=[])
    execute(cfg, model=tiny_model())
    logged = [row["inference_threshold"] for row in rows(tmp_path, "unit-A")]
    assert all(value > 0 for value in logged) and len(set(logged)) > 1


GTHR_V2 = {"kind": "global_threshold", "k": 4, "initial_threshold": 0.001,
           "normalised": {"gain": 0.2}, "hand_over": {"steps": 5}}


def test_logged_rows_carry_the_batchs_cut_the_gates_elasticity_and_the_hand_overs_drift(tmp_path):
    cfg = make_cfg(tmp_path, trainable__activation=GTHR_V2, trainable__calibration=None, objective__terms=[],
                   log__every_steps=1)
    execute(cfg, model=tiny_model())
    logged = rows(tmp_path, "unit-A")
    assert all(row["cut"] > 0 and row["elasticity"] > 0 and row["elasticity_mean"] > 0 for row in logged)
    assert all("cut_drift" in row for row in logged[:5]) and all("cut_drift" not in row for row in logged[5:])
    assert all("predicted_l0_error" in row for row in logged[1:5])
    assert logged[4]["global_threshold"] != logged[6]["global_threshold"]   # the dual step has taken over


def test_only_logged_steps_pay_for_the_cut(tmp_path, monkeypatch):
    from lsae.trainables import dictionary

    noted = []
    original = dictionary.Dictionary._note
    monkeypatch.setattr(dictionary.Dictionary, "_note",
                        lambda self, *args, **kwargs: (noted.append(self.diagnose), original(self, *args, **kwargs))[1])
    cfg = make_cfg(tmp_path, trainable__activation={**GTHR_V2, "hand_over": None}, trainable__calibration=None,
                   objective__terms=[], log__every_steps=4)
    final = execute(cfg, model=tiny_model())
    assert sum(noted) == len(rows(tmp_path, "unit-A")) < final["steps"]


def test_a_run_can_be_scored_a_second_time_with_its_count_matched_to_the_budget(tmp_path):
    edits = {"trainable__activation": {"kind": "batchtopk", "k": 4, "threshold_momentum": 0.9, "threshold_start_step": 0},
             "trainable__calibration": None, "objective__terms": [],
             "eval__matched": {"target_l0": 6.0, "split": "val", "contexts": 8, "tolerance": 0.02}}
    final = execute(make_cfg(tmp_path, **edits), model=tiny_model())
    matched = final["eval_matched"]
    assert abs(final["eval"]["l0"] - 6.0) > 0.5          # as trained, the budget was 4
    assert abs(matched["l0"] - 6.0) < abs(final["eval"]["l0"] - 6.0) / 2   # scale solved on other rows, scored on the test rows
    assert matched["gate_scale"] < 1 and matched["solved_on"] == {"split": "val", "contexts": 8, "l0": pytest.approx(6.0, rel=0.02)}
    assert {"explained_variance", "ce_delta", "kl"} <= set(matched)
    assert "eval_matched" not in execute(make_cfg(tmp_path, name="unit-B"), model=tiny_model())


def test_a_run_with_an_averaged_threshold_is_scored_as_shipped_and_reports_the_last_value_beside_it(tmp_path):
    activation = {**GTHR_V2, "average_from_step": 12}
    cfg = make_cfg(tmp_path, trainable__activation=activation, trainable__calibration=None, objective__terms=[], log__every_steps=1)
    final = execute(cfg, model=tiny_model())
    assert final["steps"] == 16 and set(final["eval_last_value"]) == {"l0", "explained_variance"}
    assert final["eval_last_value"]["l0"] != final["eval"]["l0"]
    logged = rows(tmp_path, "unit-A")
    mean = sum(math.log(row["global_threshold"]) for row in logged[12:]) / 4
    assert logged[-1]["shipped_threshold"] == pytest.approx(math.exp(mean), rel=1e-5) and "shipped_threshold" not in logged[11]
    assert "eval_last_value" not in execute(make_cfg(tmp_path, name="unit-B", trainable__activation=GTHR_V2, trainable__calibration=None,
                                                     objective__terms=[]), model=tiny_model())


def test_the_tanh_penalty_recipe_trains_through_the_loop_under_a_coefficient_that_ramps_up(tmp_path):
    from lsae.experiments import scale

    recipe = scale.tanh_config(0.25, 0)
    edits = {"trainable__activation": recipe["trainable"]["activation"], "trainable__normalise": {"kind": "mean_norm_sqrt_d", "batches": 2},
             "trainable__recon": recipe["trainable"]["recon"], "trainable__aux": None, "trainable__calibration": None,
             "objective__terms": [{**recipe["objective"]["terms"][0], "controller": {"kind": "ramp", "value": 0.25, "warmup_steps": 16}}],
             "log__every_steps": 1}
    final = execute(make_cfg(tmp_path, **edits), model=tiny_model())
    logged = rows(tmp_path, "unit-A")
    assert logged[0]["l0/coef"] < logged[8]["l0/coef"] < logged[-1]["l0/coef"] <= 0.25
    assert all(row["penalty"] >= 0 and math.isfinite(row["loss"]) for row in logged) and logged[-1]["penalty"] > 0
    assert final["eval"]["l0"] > 0 and "eval_matched" not in final
