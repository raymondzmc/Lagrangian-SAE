"""The neuron mask through the shared loop: its evaluation, a trained run, an untrained baseline."""

import copy
import json

import pytest
import torch

from lsae.config import NeuronMaskSection, RunConfig
from lsae.data.tokens import save_token_file
from lsae.evaluation.mask import evaluate_mask
from lsae.run import evaluate_run, execute
from lsae.trainables.mask import NeuronMask

from conftest import BASE_CONFIG
from helpers import tiny_model, tiny_tokens, unsettled
from test_mask import make, thresholds, tokens

PI = {"kind": "pi", "step_size": 0.5, "proportional_gain": 0.5, "initial": 0.0}


def mask_cfg(tmp_path, name="unit-mask", contexts=2024, train_contexts=1600, mask=None, terms=None) -> RunConfig:
    save_token_file(tmp_path / "tokens.npy", tiny_tokens(contexts), source={})
    d = copy.deepcopy(BASE_CONFIG)
    d["run"].update({"name": name, "arm": "M", "out_dir": str(tmp_path / "runs")})
    d["site"] = None
    d["data"].update({"token_file": str(tmp_path / "tokens.npy"), "train": [0, 2000], "val": [2000, 2008],
                      "test": [2008, 2024], "batch_contexts": 8})
    d["trainable"] = {"kind": "neuron_mask", "calibration_batches": 2,
                      "mask": mask or {"kind": "threshold", "bandwidth": 0.2, "initial_active": 16.0}}
    if terms is None:
        terms = [{"count": "active", "target": 8.0, "sense": "upper", "penalty": {"kind": "hinge", "rho": 0.0},
                  "controller": PI}]
    d["objective"] = {"terms": terms}
    d["optim"].update({"lr": 2e-2, "train_contexts": train_contexts, "warmup_steps": 10, "max_grad_norm": None})
    d["log"]["every_steps"] = 1
    d["eval"] = {"split": "test", "contexts": 16, "batch_contexts": 8, "spliced_loss": False}
    return RunConfig.model_validate(d)


# ------------------------------------------------------------------ evaluation


def test_a_mask_that_keeps_everything_scores_as_the_model_itself():
    model = unsettled(tiny_model())
    m = thresholds(model)
    with torch.no_grad():
        m.threshold.fill_(0.0)
    result = evaluate_mask(model, m, tiny_tokens(16, seed=5), batch_contexts=8, drop_first_position=True, device="cpu")
    assert result["tokens"] == 16 * 11
    assert result["kl"] == pytest.approx(0.0, abs=1e-6) and result["ce_delta"] == pytest.approx(0.0, abs=1e-6)
    assert result["top1_agreement"] == 1.0
    assert result["active"] == pytest.approx(64.0, rel=0.02) and len(result["active_per_layer"]) == 2
    assert result["active_frac"] == pytest.approx(result["active"] / 64)


def test_the_clean_loss_is_the_models_own_next_token_loss_on_the_scored_positions():
    model = unsettled(tiny_model())
    rows = tiny_tokens(16, seed=5)
    result = evaluate_mask(model, thresholds(model), rows, batch_contexts=8, drop_first_position=True, device="cpu")
    reference = model(torch.from_numpy(rows).long(), return_type="loss", loss_per_token=True)[:, 1:].mean()
    assert result["ce_clean"] == pytest.approx(reference.item(), rel=1e-5)
    assert result["kl"] > 0 and result["top1_agreement"] < 1.0   # (on a random model the loss itself can go either way)
    assert result["ce_delta"] == pytest.approx(result["ce_masked"] - result["ce_clean"])


def test_a_top_k_mask_reports_exactly_its_k_in_every_layer():
    model = unsettled(tiny_model())
    m = make(model, kind="topk_layer", k=[3, 5])
    m.prepare([tokens()])
    result = evaluate_mask(model, m, tiny_tokens(16, seed=5), batch_contexts=8, drop_first_position=True, device="cpu")
    assert result["active_per_layer"] == [3.0, 5.0] and result["active"] == 8.0


# ------------------------------------------------------------------ through the loop


def test_a_mask_run_brings_the_active_neurons_down_to_its_budget(tmp_path):
    cfg = mask_cfg(tmp_path)
    model = unsettled(tiny_model())
    final = execute(cfg, model=model)
    rows = [json.loads(line) for line in (tmp_path / "runs" / "unit-mask" / "metrics.jsonl").read_text().splitlines()]
    assert final["steps"] == len(rows) == 200
    assert rows[0]["active"] == pytest.approx(16.0, rel=0.15)                       # starts at its percentiles
    tail = sum(r["active"] for r in rows[-40:]) / 40
    assert tail == pytest.approx(8.0, rel=0.1)                                      # ends at its budget
    assert {"kl", "active/coef", "active_l0", "active_l1", "threshold_mean"} <= set(rows[-1])
    assert final["eval"]["active"] == pytest.approx(8.0, rel=0.25) and final["eval"]["kl"] > 0
    assert final["objective"]["active"]["target"] == 8.0
    assert all(p.grad is None for p in model.parameters())


def test_training_the_thresholds_beats_leaving_them_at_their_percentiles(tmp_path):
    """At the same number of active neurons, learned thresholds lose less than untrained ones."""
    model = unsettled(tiny_model())
    learned = execute(mask_cfg(tmp_path, name="learned"), model=model)["eval"]
    untrained = execute(mask_cfg(tmp_path, name="percentile", train_contexts=0, terms=[],
                                 mask={"kind": "threshold", "bandwidth": 0.2, "initial_active": learned["active"]}),
                        model=model)["eval"]
    assert untrained["active"] == pytest.approx(learned["active"], rel=0.15)
    assert learned["kl"] < untrained["kl"]


def test_an_untrained_baseline_is_a_run_of_zero_steps_that_is_still_evaluated(tmp_path):
    cfg = mask_cfg(tmp_path, name="unit-topk", train_contexts=0, terms=[], mask={"kind": "topk_layer", "k": [3, 5]})
    final = execute(cfg, model=unsettled(tiny_model()))
    assert final["steps"] == 0 and final["objective"] == {}
    assert final["eval"]["active_per_layer"] == [3.0, 5.0]
    assert (tmp_path / "runs" / "unit-topk" / "checkpoint.pt").exists()


def test_a_saved_mask_run_can_be_scored_again(tmp_path):
    cfg = mask_cfg(tmp_path, train_contexts=160)
    model = unsettled(tiny_model())
    final = execute(cfg, model=model)
    again = evaluate_run(tmp_path / "runs" / "unit-mask", model=model)
    assert again["kl"] == pytest.approx(final["eval"]["kl"], rel=1e-6)
    assert again["active_per_layer"] == final["eval"]["active_per_layer"]


def test_a_neuron_mask_config_has_no_site_and_a_dictionary_config_must_have_one(tmp_path):
    cfg = mask_cfg(tmp_path)
    assert cfg.site is None
    broken = cfg.to_dict()
    broken["site"] = {"input": "blocks.1.hook_resid_pre", "target": "blocks.1.hook_resid_pre"}
    with pytest.raises(ValueError, match="site"):
        RunConfig.model_validate(broken)
    dictionary = copy.deepcopy(BASE_CONFIG)
    dictionary["site"] = None
    with pytest.raises(ValueError, match="site"):
        RunConfig.model_validate(dictionary)


def test_a_mask_run_on_a_gated_model_records_that_it_went_through_the_models_own_hooks(tmp_path):
    from helpers import tiny_gated_model

    plain = execute(mask_cfg(tmp_path, name="plain", train_contexts=16), model=unsettled(tiny_model()))
    gated = execute(mask_cfg(tmp_path, name="gated", train_contexts=16), model=unsettled(tiny_gated_model()))
    assert plain["activation_reader"] == "fused" and gated["activation_reader"] == "hooks"
    assert gated["steps"] == 2 and gated["eval"]["kl"] > 0


# ------------------------------------------------------------------ matched scoring (plan of 2026-11-17, task 1)


def test_a_common_scale_on_the_thresholds_brings_the_count_to_a_target_above_or_below_the_trained_one():
    from lsae.evaluation.mask import solve_mask_scale

    model = unsettled(tiny_model())
    m = thresholds(model, active=16.0)
    rows = tiny_tokens(16, seed=5)
    trained = evaluate_mask(model, m, rows, 8, True, "cpu")["active"]
    for target in (1.1 * trained, 0.9 * trained):
        solved = solve_mask_scale(model, m, rows, batch_contexts=8, first=1, target=target)
        assert solved["active"] == pytest.approx(target, rel=2e-3)
        assert m.gate_scale == 1.0                                          # put back after solving
        m.gate_scale = solved["gate_scale"]
        assert evaluate_mask(model, m, rows, 8, True, "cpu")["active"] == pytest.approx(solved["active"], rel=1e-9)
        m.gate_scale = 1.0
    assert "gate_scale" not in m.state_dict()


def test_a_top_k_mask_has_no_scale_to_solve():
    from lsae.evaluation.mask import solve_mask_scale

    model = unsettled(tiny_model())
    m = make(model, kind="topk_layer", k=[3, 5])
    m.prepare([tokens()])
    solved = solve_mask_scale(model, m, tiny_tokens(16, seed=5), batch_contexts=8, first=1, target=10.0)
    assert solved == {"gate_scale": 1.0, "active": 8.0}


def test_the_evaluation_reports_how_the_count_varies_over_tokens_and_which_neurons_never_fire():
    model = unsettled(tiny_model())
    m = make(model, kind="topk_layer", k=[3, 5])
    m.prepare([tokens()])
    result = evaluate_mask(model, m, tiny_tokens(16, seed=5), 8, True, "cpu")
    assert result["active_sd_over_tokens"] == 0.0                         # top-k keeps the same number everywhere
    kept = torch.cat([m.kept(torch.from_numpy(tiny_tokens(16, seed=5)[i:i + 8]).long())[:, 1:] for i in (0, 8)])
    assert result["never_active_frac"] == pytest.approx(float((~kept.flatten(0, 1).any(0)).float().mean()))
    thresholded = evaluate_mask(model, thresholds(model), tiny_tokens(16, seed=5), 8, True, "cpu")
    assert thresholded["active_sd_over_tokens"] > 0


def test_a_mask_run_asked_for_a_matched_score_solves_its_scale_on_validation_rows_and_scores_the_test_rows(tmp_path):
    d = mask_cfg(tmp_path, train_contexts=160).to_dict()
    d["eval"]["matched"] = {"target_l0": 10.0, "split": "val", "contexts": 8, "tolerance": 0.001}
    final = execute(RunConfig.model_validate(d), model=unsettled(tiny_model()))
    matched = final["eval_matched"]
    assert matched["solved_on"]["split"] == "val" and matched["solved_on"]["contexts"] == 8
    assert matched["solved_on"]["active"] == pytest.approx(10.0, rel=2e-3)
    assert matched["tokens"] == final["eval"]["tokens"] and matched["gate_scale"] != 1.0


def test_a_finished_mask_run_is_scored_again_at_its_budget_on_more_rows_and_keeps_what_it_had(tmp_path):
    from lsae.evaluation.mask import mask_budget, score_matched

    cfg = mask_cfg(tmp_path, train_contexts=160)
    model = unsettled(tiny_model())
    first = execute(cfg, model=model)
    assert mask_budget(cfg) == 8.0                                           # the objective's target
    topk = mask_cfg(tmp_path, name="k", train_contexts=0, terms=[], mask={"kind": "topk_layer", "k": [3, 5]})
    assert mask_budget(topk) == 8.0
    pooled = mask_cfg(tmp_path, name="p", train_contexts=0, terms=[], mask={"kind": "topk_pooled", "k": 7})
    assert mask_budget(pooled) == 7.0
    untrained = mask_cfg(tmp_path, name="u", train_contexts=0, terms=[], mask={"kind": "threshold", "bandwidth": 0.2, "initial_active": 12.0})
    assert mask_budget(untrained) == 12.0
    run_dir = tmp_path / "runs" / "unit-mask"
    out = score_matched(run_dir, model, solve_contexts=8, contexts=16)
    final = json.loads((run_dir / "final.json").read_text())
    assert final["eval"] == first["eval"] and final["eval_matched"] == out
    assert out["solved_on"] == {"split": "val", "contexts": 8, "active": pytest.approx(8.0, rel=2e-3), "target": 8.0}
    assert out["tokens"] == 16 * 11


def test_a_mask_run_that_kept_an_average_is_also_scored_with_it_at_the_matched_count(tmp_path):
    d = mask_cfg(tmp_path, train_contexts=160).to_dict()
    d["trainable"]["mask"]["average_from_step"] = 15
    d["eval"]["matched"] = {"target_l0": 10.0, "split": "val", "contexts": 8, "tolerance": 0.001}
    final = execute(RunConfig.model_validate(d), model=unsettled(tiny_model()))
    averaged = final["eval_averaged"]
    assert averaged["steps_averaged"] == 5 and averaged["solved_on"]["active"] == pytest.approx(10.0, rel=2e-3)
    assert averaged["kl"] != final["eval_matched"]["kl"]
    plain = execute(mask_cfg(tmp_path, name="plain", train_contexts=160), model=unsettled(tiny_model()))
    assert "eval_averaged" not in plain


def test_a_mask_run_can_start_from_another_runs_mask_and_train_only_a_correction(tmp_path, monkeypatch):
    from lsae.trainables.mask import NeuronMask

    model = unsettled(tiny_model())
    execute(mask_cfg(tmp_path, name="base", train_contexts=160), model=model)
    base = torch.load(tmp_path / "runs" / "base" / "checkpoint.pt", weights_only=True)["trainable"]
    d = mask_cfg(tmp_path, name="corrected", train_contexts=80, terms=[]).to_dict()
    d["run"]["init_from"] = str(tmp_path / "runs" / "base")
    d["trainable"].update({"correction": "linear", "train": "correction"})
    monkeypatch.setattr(NeuronMask, "prepare", lambda self, batches: (_ for _ in ()).throw(AssertionError("prepared again")))
    final = execute(RunConfig.model_validate(d), model=model)
    after = torch.load(tmp_path / "runs" / "corrected" / "checkpoint.pt", weights_only=True)["trainable"]
    for key in ("threshold", "scale", "baseline"):
        assert torch.equal(after[key], base[key])
    assert bool((after["correction_weight"] != 0).any())
    assert final["eval"]["kl"] < json.loads((tmp_path / "runs" / "base" / "final.json").read_text())["eval"]["kl"]


def test_a_mask_run_scores_its_validation_rows_at_the_fractions_of_training_asked_for(tmp_path):
    d = mask_cfg(tmp_path, train_contexts=160).to_dict()            # 20 steps
    d["log"]["validate_at"] = [0.9, 1.0]
    final = execute(RunConfig.model_validate(d), model=unsettled(tiny_model()))
    assert [v["step"] for v in final["validation"]] == [18, 20]
    assert all(v["kl"] > 0 and v["active"] > 0 and v["contexts"] == 8 for v in final["validation"])
    plain = execute(mask_cfg(tmp_path, name="plain", train_contexts=160), model=unsettled(tiny_model()))
    assert "validation" not in plain
    again = json.loads((tmp_path / "runs" / "unit-mask" / "metrics.jsonl").read_text().splitlines()[-1])
    last = json.loads((tmp_path / "runs" / "plain" / "metrics.jsonl").read_text().splitlines()[-1])
    assert again["kl"] == last["kl"] and again["active"] == last["active"]   # scoring does not change the training


def test_a_run_allowed_to_repeat_reads_its_split_again_in_a_fresh_order_once_it_is_used_up(tmp_path):
    from lsae.data.tokens import context_order, training_order

    order = training_order(10, 25, seed=3)
    assert len(order) == 25 and sorted(order[:10]) == list(range(10)) and sorted(order[10:20]) == list(range(10))
    assert list(order[:10]) == list(context_order(10, 3)) and list(order[10:20]) != list(order[:10])
    assert list(training_order(10, 7, seed=3)) == list(context_order(10, 3)[:7])
    d = mask_cfg(tmp_path, train_contexts=160).to_dict()
    d["data"]["train"] = [0, 80]
    with pytest.raises(ValueError, match="exceeds"):
        RunConfig.model_validate(d)
    d["optim"]["repeat"] = True
    final = execute(RunConfig.model_validate(d), model=unsettled(tiny_model()))
    assert final["steps"] == 20


def test_a_joint_run_trains_thresholds_and_correction_and_never_goes_over_its_budget(tmp_path):
    # On this toy model the correction brings the KL so low that the bound is slack (the multiplier ends at zero and
    # the count under 8); an upper bound allows that. On the real models the count is at K (plan addendum of 19 Nov).
    d = mask_cfg(tmp_path).to_dict()
    d["trainable"].update({"correction": "recon_skip", "train": "both", "correction_lr": 1e-3})
    final = execute(RunConfig.model_validate(d), model=unsettled(tiny_model()))
    state = torch.load(tmp_path / "runs" / "unit-mask" / "checkpoint.pt", weights_only=True)["trainable"]
    assert not torch.equal(state["correction_recon"][0], torch.eye(state["correction_recon"].shape[-1]))
    rows = [json.loads(line) for line in (tmp_path / "runs" / "unit-mask" / "metrics.jsonl").read_text().splitlines()]
    assert abs(rows[-1]["threshold_mean"] - rows[0]["threshold_mean"]) > 0.1      # the thresholds were trained too
    assert sum(r["active"] for r in rows[-40:]) / 40 <= 8.0 * 1.1                  # not over the budget
    assert final["eval"]["kl"] > 0


# ------------------------------------------------------------------ the drift diagnosis (plan of 2026-11-20)


def test_snapshots_keep_the_mask_before_training_and_at_each_fraction(tmp_path):
    d = mask_cfg(tmp_path).to_dict()
    d["log"]["snapshot_at"] = [0.0, 0.5, 1.0]
    execute(RunConfig.model_validate(d), model=unsettled(tiny_model()))
    snaps = sorted((tmp_path / "runs" / "unit-mask" / "snapshots").glob("step-*.pt"))
    assert [p.name for p in snaps] == ["step-000000.pt", "step-000100.pt", "step-000200.pt"]
    first, last = (torch.load(p, weights_only=True) for p in (snaps[0], snaps[-1]))
    assert first["step"] == 0 and last["step"] == 200
    assert not torch.equal(first["trainable"]["threshold"], last["trainable"]["threshold"])   # training moved them
    final = torch.load(tmp_path / "runs" / "unit-mask" / "checkpoint.pt", weights_only=True)["trainable"]
    assert torch.equal(last["trainable"]["threshold"], final["threshold"])
    assert {"config", "trainable", "objective", "step"} <= set(first)


def test_accumulating_two_half_batches_is_one_full_batch(tmp_path):
    def run(name, batch, accumulate, calibration):
        d = mask_cfg(tmp_path / name, name=name, train_contexts=24).to_dict()
        d["data"]["batch_contexts"] = batch
        d["trainable"]["calibration_batches"] = calibration
        d["optim"]["accumulate"] = accumulate
        cfg = RunConfig.model_validate(d)
        assert cfg.n_steps == 3
        final = execute(cfg, model=unsettled(tiny_model()))
        state = torch.load(tmp_path / name / "runs" / name / "checkpoint.pt", weights_only=True)["trainable"]
        rows = [json.loads(line) for line in (tmp_path / name / "runs" / name / "metrics.jsonl").read_text().splitlines()]
        return state, rows, final
    whole, rows_whole, _ = run("whole", 8, 1, 2)
    halves, rows_halves, _ = run("halves", 4, 2, 4)          # the same 16 calibration contexts, the same 8 a step
    assert torch.equal(whole["baseline"], halves["baseline"]) or torch.allclose(whole["baseline"], halves["baseline"], atol=1e-6)
    assert torch.allclose(whole["threshold"], halves["threshold"], atol=1e-5)
    assert [r["kl"] for r in rows_halves] == pytest.approx([r["kl"] for r in rows_whole], rel=1e-4)
    assert [r["active/coef"] for r in rows_halves] == pytest.approx([r["active/coef"] for r in rows_whole], rel=1e-4, abs=1e-7)


def test_a_two_phase_rate_holds_the_first_rate_for_a_third_of_the_run_and_the_second_after(tmp_path):
    d = mask_cfg(tmp_path, name="two", train_contexts=240).to_dict()       # 30 steps, 10 of them warm-up
    d["optim"].update({"schedule": "two_phase", "lr": 0.1, "lr_after": 0.01})
    cfg = RunConfig.model_validate(d)
    execute(cfg, model=unsettled(tiny_model()))
    rows = [json.loads(line) for line in (tmp_path / "runs" / "two" / "metrics.jsonl").read_text().splitlines()]
    assert rows[0]["lr"] == pytest.approx(0.01) and rows[9]["lr"] == pytest.approx(0.1)      # warm-up to the first rate
    assert all(r["lr"] == pytest.approx(0.1) for r in rows[9:10])
    assert all(r["lr"] == pytest.approx(0.01) for r in rows[10:])                            # from a third of the run on
    with pytest.raises(ValueError):
        RunConfig.model_validate({**d, "optim": {**d["optim"], "lr_after": None}})


# ------------------------------------------------------------------ candidate fixes (plan of 23 Nov, step 3)


def test_clipping_the_per_token_kl_lowers_the_loss_by_what_the_worst_tokens_carried():
    model = unsettled(tiny_model())
    def loss(quantile):
        section = NeuronMaskSection.model_validate({"kind": "neuron_mask", "calibration_batches": 2, "kl_clip_quantile": quantile,
                                                    "mask": {"kind": "threshold", "bandwidth": 0.2, "initial_active": 8.0}})
        m = NeuronMask(section, model, first_position=1)
        m.prepare([tokens(seed=0), tokens(seed=1)])
        out = m.training_step(tokens(seed=2))
        return float(out.task_loss), out.metrics["kl"]
    plain, plain_metric = loss(None)
    clipped, clipped_metric = loss(0.5)
    assert clipped < plain and clipped_metric == pytest.approx(plain_metric)     # the log still shows the true KL
    assert loss(1.0)[0] == pytest.approx(plain)


def test_a_consistency_scaled_step_is_never_larger_than_adams_and_is_smaller_where_the_signal_flips(tmp_path):
    def run(name, scaled):
        d = mask_cfg(tmp_path / name, name=name, train_contexts=80).to_dict()
        d["optim"]["consistency_scaled"] = scaled
        d["trainable"]["instrument"] = True
        d["log"]["snapshot_at"] = [0.0, 1.0]
        execute(RunConfig.model_validate(d), model=unsettled(tiny_model()))
        return torch.load(tmp_path / name / "runs" / name / "snapshots" / "step-000010.pt", weights_only=True)["trainable"]["path_length"]
    adam, scaled = run("adam", False), run("scaled", True)
    assert float(scaled.sum()) < float(adam.sum()) and float(scaled.sum()) > 0


def test_a_second_span_of_training_rows_is_read_with_the_first_and_may_not_touch_the_held_out_rows(tmp_path):
    from lsae.data.tokens import TokenStore

    cfg = mask_cfg(tmp_path, contexts=2100)
    d = cfg.to_dict()
    d["data"]["train_more"] = [2024, 2100]
    more = RunConfig.model_validate(d)
    store = TokenStore(tmp_path / "tokens.npy")
    rows = store.train_rows(more.data)
    assert rows.shape[0] == 2076 and (rows[:2000] == store.rows((0, 2000))).all() and (rows[2000:] == store.rows((2024, 2100))).all()
    assert store.train_rows(cfg.data).shape[0] == 2000
    d["data"]["train_more"] = [2016, 2100]                       # into the test rows
    with pytest.raises(ValueError, match="overlap"):
        RunConfig.model_validate(d)
    d["data"]["train_more"] = [2024, 2100]
    d["optim"]["train_contexts"] = 2072                          # more than the first span holds: the pool is both spans
    final = execute(RunConfig.model_validate(d), model=unsettled(tiny_model()))
    assert final["steps"] == 259 and final["tokens"] == 259 * 8 * 11
