"""The improvement loop's configs (plans/archive/2026-11-27-improvement-loop.md)."""

import json

import pytest

from lsae.config import RunConfig
from lsae.experiments import improve, neurons
from lsae.run import execute

from helpers import tiny_model, unsettled
from test_probe import probed, table, value


def finals(tmp_path):
    for name, counts in (("nq06-M-dual-K4312-s42", [100.0] * 14 + [208.0] * 14), ("nq06-M-dual+rcorr-joint-K4312-s42", [154.0] * 28)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "final.json").write_text(json.dumps({"eval_matched": {"active_per_layer": counts}}))
    return tmp_path


def test_an_allocation_is_whole_numbers_that_sum_to_k_in_the_runs_proportions():
    assert improve.allocation({"eval_matched": {"active_per_layer": [1.0, 2.0, 1.0]}}, 8) == [2, 4, 2]
    out = improve.allocation({"eval_matched": {"active_per_layer": [1.0, 1.0, 1.0]}}, 8)
    assert sum(out) == 8 and sorted(out) == [2, 3, 3]
    assert improve.allocation({"eval_matched": {"active_per_layer": [99.6, 100.4]}}, 200) == [100, 100]


def test_round_1_is_sixteen_valid_runs_named_apart_from_every_earlier_run_with_the_probe_on_held_out_rows(tmp_path):
    configs = improve.round1_configs(finals(tmp_path))
    names = [c["run"]["name"] for c in configs]
    assert len(names) == len(set(names)) == 16 and all(n.startswith("il06-") and n.endswith("-s42") for n in names)
    for c in configs:
        cfg = RunConfig.model_validate(c)
        assert cfg.n_steps == 5000 and c["data"]["val"] == [40000, 41000] and c["data"]["test"] == [41000, 43000]
        probe = c["log"]["probe"]
        assert probe["rows"] == [40992, 41000] and probe["final_rows"] == [40400, 40992]       # not test, not the rows the scale is solved on
        assert c["eval"]["matched"]["contexts"] == 400 and c["eval"]["split"] == "test"
        assert c["log"]["snapshot_at"] == [0.01, 0.031623, 0.1, 0.316228, 1.0]
    by = {c["run"]["name"]: c for c in configs}
    old = {k: neurons.config(arm, neurons.QWEN3_06, 4312, 42, lr=1e-4) for k, arm in (("b", "topk-uniform+rcorr-lr0.0001"), ("j", neurons.JOINT))}
    old["j"]["optim"]["lr"] = 0.1
    for new, key in (("il06-topk-rcorr-K4312-s42", "b"), ("il06-joint-K4312-s42", "j")):    # the arms of 26 Nov, unchanged
        for section in ("trainable", "objective", "optim", "data"):
            assert by[new][section] == old[key][section], (new, section)
    assert by["il06-topk-rcorr-K25816-s42"]["optim"]["lr"] == 1e-5 and by["il06-mask-K25816-s42"]["optim"]["lr"] == 0.01
    assert by["il06-joint-K25816-s42"]["trainable"]["correction_lr"] == 1e-5
    frozen = by["il06-maskfrozen-rcorr-K4312-s42"]
    assert frozen["run"]["init_from"] == "starts/nq06-M-dual-K4312-s42" and frozen["trainable"]["train"] == "correction"
    assert by["il06-none-rcorr-K0-s42"]["trainable"]["mask"]["k"] == [0] * 28
    assert by["il06-random-rcorr-K4312-s42"]["trainable"]["mask"]["score"] == "random"
    assert by["il06-topk-remix-K4312-s42"]["trainable"]["correction"] == "recon"
    assert by["il06-joint-remix-K4312-s42"]["trainable"]["correction"] == "recon"
    alloc = by["il06-topk-maskalloc-rcorr-K4312-s42"]["trainable"]["mask"]["k"]
    assert sum(alloc) == 4312 and alloc[0] == 100 and alloc[-1] == 208
    assert by["il06-topk-jointalloc-rcorr-K4312-s42"]["trainable"]["mask"]["k"] == [154] * 28
    assert by["il06-joint-K4312-s42"]["log"]["probe"]["reference"] == "starts/nq06-M-dual-K4312-s42"


def test_the_check_runs_are_100_steps_scored_on_validation_rows():
    for c in improve.timing_configs():
        assert RunConfig.model_validate(c).n_steps == 100 and c["eval"]["split"] == "val" and "check" in c["run"]["name"]


def test_a_correction_with_no_neuron_kept_trains_and_reports_a_count_of_zero(tmp_path):
    model = unsettled(tiny_model())
    cfg = probed(tmp_path, "none", mask={"kind": "topk_layer", "k": [0, 0]}, terms=[], correction="recon_skip", train="correction")
    d = cfg.to_dict()
    d["eval"]["matched"]["target_l0"] = 0.0
    final = execute(RunConfig.model_validate(d), model=model)
    t = table(tmp_path, "none")
    assert value(t, "active_count", 200) == 0.0 and value(t, "output_share_from_kept_neurons", 200) == 0.0
    assert value(t, "validation_kl", 200) < value(t, "validation_kl", 0) and final["validation_at_k"]["active"] == 0.0


def round2(tmp_path):
    root = finals(tmp_path)
    for name, counts in (("il06-joint-K4312-s42", [100.0] * 14 + [208.0] * 14), ("il06-joint-K25816-s42", [500.0] * 14 + [1344.0] * 14)):
        (root / name).mkdir()
        (root / name / "final.json").write_text(json.dumps({"eval_matched": {"active_per_layer": counts}}))
    return {c["run"]["name"]: c for c in improve.round2_configs(root)}, root


def test_round_2_changes_one_thing_in_each_run_and_keeps_the_scoring(tmp_path):
    by, root = round2(tmp_path)
    assert len(by) == 14
    base = improve.baseline("il06", 4312, 42, 1e-4)
    old_joint = improve.joint("il06", 4312, 42, 0.1, 1e-4)
    for name, c in by.items():
        cfg = RunConfig.model_validate(c)
        assert cfg.n_steps == (10000 if "-10k-" in name else 5000), name
        assert c["eval"] == base["eval"] or "K25816" in name
        assert c["log"]["probe"]["rows"] == [40992, 41000] and c["log"]["probe"]["final_rows"] == [40400, 40992]
    scaled = by["il06-scaled-lr0.01-K4312-s42"]
    assert scaled["trainable"]["mask"] == {"kind": "topk_scaled", "k": [154] * 28} and scaled["objective"]["terms"] == []
    assert scaled["trainable"]["correction_lr"] == 1e-4 and scaled["optim"]["lr"] == 0.01 and scaled["trainable"]["train"] == "both"
    for section in ("data", "eval"):
        assert scaled[section] == base[section]
    assert sum(by["il06-scaled-jointalloc-lr0.01-K4312-s42"]["trainable"]["mask"]["k"]) == 4312
    cut = by["il06-joint-cut-lr0.02-K4312-s42"]
    assert cut["trainable"]["mask"]["units"] == "layer_cut" and cut["optim"]["lr"] == 0.02
    assert {k: v for k, v in cut["trainable"]["mask"].items() if k != "units"} == old_joint["trainable"]["mask"]
    assert cut["objective"] == old_joint["objective"]
    assert by["il06-joint-layerthr-K4312-s42"]["trainable"]["mask"]["per"] == "layer"
    slow = by["il06-joint-thr0.01-K4312-s42"]
    assert slow["optim"]["lr"] == 0.01 and slow["trainable"] == old_joint["trainable"]
    long = by["il06-joint-10k-K4312-s42"]
    assert long["optim"]["train_contexts"] == 80000 and long["optim"]["repeat"] and long["trainable"]["mask"]["average_from_step"] == 9500
    assert by["il06-topk-rcorr-10k-K4312-s42"]["trainable"] == base["trainable"]
    for name in ("il06-topk-rcorr-warm-K4312-s42", "il06-scaled-warm-lr0.01-K4312-s42"):   # the same warm start for both
        assert by[name]["run"]["init_from"] == "starts/il06-topk-rcorr-K4312-s42" and by[name]["trainable"]["init_correction"]
    split = by["il06-topk-jointalloc-rcorr-K25816-s42"]["trainable"]["mask"]["k"]
    assert sum(split) == 25816 and split[0] < 922 < split[-1]
    checks = improve.check2_configs(root)
    assert len(checks) == 4 and all(RunConfig.model_validate(c).n_steps == 100 and c["eval"]["split"] == "val" for c in checks)


def test_part_b_first_wave_changes_only_what_each_run_names():
    by = {c["run"]["name"]: c for c in improve.setup_wave1()}
    assert len(by) == 16 and all(RunConfig.model_validate(c) for c in by.values())
    assert improve.k_for("il06", 64) == 1792 and improve.share_of_layer("il06", 64) == pytest.approx(0.0208, abs=1e-4)
    ref = by["il06-topk-rcorr-lr0.0001-K1792-s42"]
    assert ref["trainable"]["mask"]["k"] == [64] * 28 and ref["optim"]["train_contexts"] == 40000
    big = by["il06-topk-rcorr-acc4-lr0.0001-K1792-s42"]
    assert big["optim"]["accumulate"] == 4 and RunConfig.model_validate(big).n_steps == 1250 and big["optim"]["warmup_steps"] == 25
    assert big["optim"]["train_contexts"] == ref["optim"]["train_contexts"]                  # the same contexts read
    assert {k: v for k, v in big["optim"].items() if k not in ("accumulate", "warmup_steps")} == {k: v for k, v in ref["optim"].items() if k not in ("accumulate", "warmup_steps")}
    seed, order = by["il06-topk-rcorr-lr0.0001-seedonly-K1792-s0"], by["il06-topk-rcorr-lr0.0001-order0-K1792-s42"]
    assert (seed["run"]["seed"], seed["data"]["order_seed"]) == (0, 42) and (order["run"]["seed"], order["data"]["order_seed"]) == (42, 0)
    for other in (seed, order):                                                                 # nothing else differs
        for section in ("trainable", "objective", "optim", "eval", "log"):
            assert other[section] == ref[section]
        assert {k: v for k, v in other["data"].items() if k != "order_seed"} == {k: v for k, v in ref["data"].items() if k != "order_seed"}
    joint = by["il06-joint-lr0.0001-K1792-s42"]
    assert joint["trainable"]["correction_lr"] == 1e-4 and joint["optim"]["lr"] == 0.1 and joint["log"]["probe"]["reference"] is None
    assert joint["objective"]["terms"][0]["target"] == 1792.0
    assert by["il06-mask-thr0.01-K1792-s42"]["optim"]["lr"] == 0.01 and by["il06-mask-thr0.1-K1792-s42"]["trainable"].get("correction") is None
    assert [by[f"il06-topk-rcorr-lr0.0001-K{k}-s42"]["trainable"]["mask"]["k"][0] for k in (896, 3584, 7168)] == [32, 128, 256]


def test_a_run_on_the_fresh_text_keeps_its_held_out_rows_and_reads_each_training_context_once():
    from lsae.ops import fleet

    base = improve.at_level(improve.baseline("il06", 1792, 42, 1e-4), 1)
    for budget, steps in ((1, 5000), (2, 10000), (4, 20000)):
        c = improve.fresh(base, budget)
        cfg = RunConfig.model_validate(c)
        assert cfg.n_steps == steps and c["optim"]["repeat"] is False        # 160,000 of 297,000 contexts: one pass
        assert c["data"]["val"] == base["data"]["val"] and c["data"]["test"] == base["data"]["test"]
        assert c["data"]["train"] == [0, 40000] and c["data"]["train_more"] == [43000, 300000]
        assert c["log"]["probe"] == base["log"]["probe"] and c["eval"] == base["eval"]
    assert improve.fresh(base, 8)["optim"]["repeat"] is True                 # 320,000 is more than the pool holds
    assert fleet.pinned_token_files()["openwebtext-qwen2.5-c256-s42-300k.npy"] == improve.FRESH_SHA256
    joint = improve.fresh(improve.at_level(improve.joint("il06", 1792, 42, 0.1, 1e-4), 1), 4)
    assert joint["trainable"]["mask"]["average_from_step"] == 19000


def test_round_3_runs_each_candidate_on_part_bs_set_up_and_gives_the_baseline_the_same_continuation():
    by = {c["run"]["name"]: c for c in improve.round3_configs()}
    assert len(by) == 9 and all(RunConfig.model_validate(c).n_steps == 5000 for c in by.values())
    ref = improve.named(improve.fresh(improve.at_level(improve.baseline("il06", 1792, 42, 1e-4), 1)), "x")
    for c in by.values():
        assert c["data"]["token_file"] == improve.FRESH_FILE and c["data"]["train_more"] == [43000, 300000]
        assert c["eval"] == ref["eval"] and c["log"]["probe"]["rows"] == [40992, 41000] and c["optim"]["accumulate"] == 1
        assert c["trainable"]["correction"] == "recon_skip"
    cut = by["il06-joint-cut-thr0.005-fresh-b1-K1792-s42"]
    assert cut["trainable"]["mask"]["units"] == "layer_cut" and cut["optim"]["lr"] == 0.005 and cut["objective"]["terms"][0]["target"] == 1792.0
    split = by["il06-split-lr0.01-fresh-b1-K1792-s42"]
    assert split["trainable"]["mask"] == {"kind": "topk_scaled", "k": [64] * 28, "learn_split": True, "learn_scale": False}
    assert split["objective"] == cut["objective"] and split["optim"]["schedule"] == "cosine"     # the joint arm's multiplier
    start = "starts/il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s42"
    for name in ("il06-topk-rcorr-cont-K1792-s42", "il06-split-cont-lr0.01-K1792-s42", "il06-scaled-split-cont-lr0.001-K1792-s42"):
        c = by[name]                                                                             # the same start, schedule and text
        assert c["run"]["init_from"] == start and c["trainable"]["init_correction"] and c["optim"]["schedule"] == "constant"
        assert c["data"]["order_seed"] == 43 and c["optim"]["train_contexts"] == 40000
        assert (c["trainable"].get("correction_lr") or c["optim"]["lr"]) == pytest.approx(1e-5)
    assert by["il06-scaled-split-cont-lr0.003-K1792-s42"]["trainable"]["mask"]["learn_scale"] is True
    assert by["il06-topk-rcorr-cont-K1792-s42"]["trainable"]["mask"] == ref["trainable"]["mask"]


def test_the_tracked_form_is_the_method_with_only_its_cut_off_following_the_batch():
    """Repair of 7 Dec: one change from the kept form, on each model at the kept form's own settings; on Qwen3-8B the
    cluster runs' settings, so that it is read against their three arms."""
    for test, rate in (("il06", 1e-4), ("il17", improve.FROZEN_RATE17)):
        kept = improve.kept_form(test, improve.MAIN, improve.SEED, rate, bandwidth=0.5)
        tracked = improve.tracked_form(test, improve.MAIN, improve.SEED, rate)
        RunConfig.model_validate(tracked)
        assert tracked["trainable"]["mask"]["track_cut"] == improve.TRACK and kept["trainable"]["mask"].get("track_cut") is None
        assert tracked["run"]["name"] == kept["run"]["name"].replace("joint-cut-bw0.5", "joint-cut-track-bw0.5")
        a, b = json.loads(json.dumps(kept)), json.loads(json.dumps(tracked))
        for c in (a, b):
            c["run"].pop("name"); c["run"].pop("arm"); c["trainable"]["mask"].pop("track_cut", None)
        assert a == b
    assert [c["run"]["name"] for c in improve.repair_small()] == ["il06-joint-cut-track-bw0.5-thr0.005-fresh-b1-K1792-s42",
                                                                  "il17-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr3e-05-K1792-s42"]
    cluster = {c["run"]["name"]: c for c in improve.cluster_configs("il8", 20000)}
    for c in improve.repair_cluster():
        RunConfig.model_validate(c)
        twin = json.loads(json.dumps(cluster[c["run"]["name"].replace("joint-cut-track-bw0.5", "joint-cut-bw0.5")]))
        mine = json.loads(json.dumps(c))
        for d in (twin, mine):
            d["run"].pop("name"); d["run"].pop("arm"); d["trainable"]["mask"].pop("track_cut", None)
        assert twin == mine and c["trainable"]["mask"]["track_cut"] == improve.TRACK


def test_a_checkpoint_scored_afterwards_gives_the_numbers_the_run_itself_would_have_written(tmp_path):
    """scripts/score_checkpoint.py (8 Dec): a run whose machine ended between training and scoring is scored from
    its checkpoint by the same functions; on a run that did finish, the two agree."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from score_checkpoint import score

    model = unsettled(tiny_model())
    cfg = probed(tmp_path, "tracked", mask={"kind": "threshold", "bandwidth": 0.5, "initial_active": 8.0, "units": "layer_cut", "track_cut": 0.05},
                 correction="recon_skip", train="both")
    final = execute(cfg, model=model)
    again = score(tmp_path / "runs" / "tracked", model=model)
    for key in ("kl", "active", "gate_scale"):
        assert again["eval_matched"][key] == pytest.approx(final["eval_matched"][key], rel=1e-6)
    assert again["validation_at_k"]["kl"] == pytest.approx(final["validation_at_k"]["kl"], rel=1e-6)
    assert again["validation"][0]["gate_scale"] == 1.0 and again["validation"][0]["active"] > 0


def test_the_large_models_take_the_tracked_form_and_the_stable_recipe_adds_the_clip_and_what_fits_an_80_gb_card():
    """8 and 9 Dec. First recipe on Qwen3-8B: the cluster's configs with the method's cut-off tracked (so the two runs
    of the repair are these). Stable recipe (the only one for Qwen3-14B; also there for Qwen3-8B): every arm also
    takes the clip, the frozen model in half precision, the fused step, the lean probe and the sliced gradients, and
    nothing else differs."""
    repair = {c["run"]["name"]: c for c in improve.repair_cluster()}
    large8 = improve.large_configs("il8", 20000)
    assert [c["run"]["arm"] for c in large8[:3]] == ["joint-cut-track-bw0.5-thr0.005-fresh-b1-corr3e-05", "topk-rcorr-fresh-b1-lr3e-05",
                                                     "cutoff-track-rcorr-fresh-b1-lr3e-05"]
    cluster8 = {c["run"]["name"]: c for c in improve.cluster_configs("il8", 20000)}
    for c in large8:
        RunConfig.model_validate(c)
        assert c == repair.get(c["run"]["name"], cluster8.get(c["run"]["name"]))
        assert c["optim"]["max_grad_norm"] is None and "dtype" not in c["model"]
    assert improve.LARGE_RATE == {"il8": 3e-5, "il14": 2e-5} and improve.LARGE_CLIP == 10.0
    with pytest.raises(ValueError):
        improve.large_configs("il14", 20000, recipe="first")
    for test, rate, batch, accumulate, layers in (("il14", 2e-5, 1, 4, 40), ("il8", 3e-5, 2, 2, 36)):
        stable = improve.large_configs(test, 20000, recipe="stable")
        assert len(stable) == 6 and all(f"{rate:g}".replace("e-0", "e-0") in c["run"]["name"] and "-clip10-K" in c["run"]["name"] for c in stable)
        for c, twin in zip(stable, improve.cluster_configs(test, 20000, rate=rate)):
            cfg = RunConfig.model_validate(c)
            assert cfg.n_steps == 5000 and c["data"]["batch_contexts"] == batch and c["optim"]["accumulate"] == accumulate
            assert c["optim"]["fused"] is True and c["log"]["probe"]["lean"] is True and c["trainable"]["slice_gradients"] is True
            assert c["optim"]["max_grad_norm"] == 10.0 and c["model"]["dtype"] == "bfloat16"
            assert round(c["eval"]["matched"]["target_l0"]) in (64 * layers, 128 * layers)
            a, b = json.loads(json.dumps(c)), json.loads(json.dumps(twin))
            for d in (a, b):
                d["run"].pop("name"); d["run"].pop("arm"); d["optim"].pop("fused", None); d["log"]["probe"].pop("lean", None)
                d["trainable"].pop("slice_gradients", None); d["optim"].pop("max_grad_norm", None); d["model"].pop("dtype", None)
                d["trainable"]["mask"].pop("track_cut", None); d["trainable"]["mask"].pop("average_from_step", None)
            assert a == b
        assert [c["trainable"]["mask"].get("track_cut") for c in stable[:3]] == [improve.TRACK, None, improve.TRACK]
    assert improve.large_configs("il14", 20000) == improve.large_configs("il14", 20000, recipe="stable")


def test_the_lean_probe_reads_what_the_full_probe_reads_except_what_needs_a_copy_of_the_correction(tmp_path):
    """8 Dec, for Qwen3-14B on an 80 GB card: the lean probe keeps no copy of the correction. The run it watches is
    the same run, and every number it writes is the full probe's number. (Checked with a fixed cut-off: the full
    probe's half-batch gradient passes are training-mode passes, so with a tracked cut-off they also move the
    cut-off a little at each deep point, which the lean probe, having no such passes, does not.)"""
    runs = {}
    for name, lean in (("full", False), ("lean", True)):
        model = unsettled(tiny_model())
        d = probed(tmp_path, name, mask={"kind": "threshold", "bandwidth": 0.5, "initial_active": 8.0, "units": "layer_cut"},
                   correction="recon_skip", train="both").to_dict()
        d["log"]["probe"]["lean"] = lean
        final = execute(RunConfig.model_validate(d), model=model)
        runs[name] = (final, table(tmp_path, name))
    assert runs["lean"][0]["eval_matched"]["kl"] == runs["full"][0]["eval_matched"]["kl"]
    full, lean = (runs[n][1][runs[n][1].metric != "probe_seconds"] for n in ("full", "lean"))
    assert set(full.metric) - set(lean.metric) == {"correction_update_to_weight_ratio", "selection_gradient_half_batch_sign_agreement",
                                                   "correction_gradient_half_batch_cosine"}
    both = full.merge(lean, on=["step", "metric", "layer"], suffixes=("_full", "_lean"))
    assert len(both) == len(lean) > 500
    assert both.value_full.values == pytest.approx(both.value_lean.values, rel=1e-5, abs=1e-7)


def test_the_fused_step_trains_the_same_run_up_to_rounding(tmp_path):
    finals = {}
    for name, fused in (("default", False), ("fused", True)):
        model = unsettled(tiny_model())
        d = probed(tmp_path, name, mask={"kind": "threshold", "bandwidth": 0.5, "initial_active": 8.0, "units": "layer_cut", "track_cut": 0.05},
                   correction="recon_skip", train="both").to_dict()
        d["optim"]["fused"] = fused
        finals[name] = execute(RunConfig.model_validate(d), model=model)
    assert finals["fused"]["eval_matched"]["kl"] == pytest.approx(finals["default"]["eval_matched"]["kl"], rel=1e-3)
    assert finals["fused"]["eval_matched"]["active"] == pytest.approx(finals["default"]["eval_matched"]["active"], rel=1e-3)


def test_the_clusters_plan_lists_every_large_model_run_once_in_priority_order_and_leaves_out_what_is_done(tmp_path, monkeypatch):
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("cluster_plan", Path(__file__).resolve().parents[1] / "scripts" / "cluster" / "plan.py")
    plan = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plan)

    runs = plan.ordered(20000)
    names = [c["run"]["name"] for c in runs]
    assert len(names) == len(set(names))
    assert all(RunConfig.model_validate(c).n_steps == 5000 for c in runs)
    fourteen, eight = [n for n in names if n.startswith("il14-")], [n for n in names if n.startswith("il8-")]
    assert len(fourteen) == len(eight) == 3 * 4 * 3                  # three arms, four counts, three seeds
    assert all("-clip10-K" in n for n in names) and all("2e-05" in n for n in fourteen) and all("3e-05" in n for n in eight)
    assert all(c["model"]["dtype"] == "bfloat16" and c["optim"]["max_grad_norm"] == 10.0 for c in runs)
    assert all(n.startswith("il14-") and n.endswith(("K5120-s42", "K2560-s42")) for n in names[:6])     # first: what is missing of seed 42 on Qwen3-14B
    assert all(n.startswith("il14-") and n.endswith(("K5120-s0", "K5120-s1")) for n in names[6:12])     # then Qwen3-14B at 128 a layer, the new seeds
    assert all(n.startswith("il8-") and "-K4608-s" in n for n in names[12:21])                            # then Qwen3-8B at 128 a layer, three seeds
    assert all(n.endswith(("K1152-s42", "K9216-s42", "K1280-s42", "K10240-s42")) for n in names[-36:-24])      # 32 and 256 on seed 42 ...
    assert all(n.split("-K")[1].split("-")[0] in ("1152", "9216", "1280", "10240") and n.endswith(("-s0", "-s1")) for n in names[-24:])   # ... then on the other two
    first = [c["run"]["name"] for c in plan.ordered(20000, first8=True)]
    assert sum(n.startswith("il8-") for n in first) == 2 * 3 + 2 and all("joint-cut-track" in n and "clip" not in n for n in first if n.startswith("il8-"))
    monkeypatch.setattr(plan, "DONE", tmp_path / "done.txt")
    (tmp_path / "done.txt").write_text("# a comment\n" + names[0] + "   # finished elsewhere\n")
    assert plan.done() == {names[0]}
    two = plan.check()
    assert [c["model"]["name"] for c in two] == ["Qwen/Qwen3-8B", "Qwen/Qwen3-14B"] and all(RunConfig.model_validate(c).n_steps == 30 for c in two)
    assert all(c["model"]["dtype"] == "bfloat16" for c in two)


def test_the_reports_marked_blocks_are_regenerated_in_place_and_nothing_else_is_touched():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("refresh_report", Path(__file__).resolve().parents[1] / "scripts" / "refresh_report.py")
    refresh_report = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(refresh_report)

    def marked(name: str, body: str) -> str:
        return f"<!-- generated by scripts/improve_tables.py {name}: start -->\n{body}<!-- generated by scripts/improve_tables.py {name}: end -->"

    text = "# Report\n\nprose\n\n" + marked("repair", "\nold\n\n") + "\n\nmore prose\n\n" + marked("stable14", "\nold too\n\n") + "\n\nthe end\n"
    outputs = {"repair": "### Its own heading\n\nnew | table\n\n### A second heading\n", "stable14": "### Kept heading\n\nrows\n"}
    new, done = refresh_report.refresh(text, run=outputs.__getitem__)
    assert done == ["repair", "stable14"]
    assert new == ("# Report\n\nprose\n\n" + marked("repair", "\nnew | table\n\n### A second heading\n\n") + "\n\nmore prose\n\n"
                   + marked("stable14", "\n### Kept heading\n\nrows\n\n") + "\n\nthe end\n")
    one, done = refresh_report.refresh(text, only={"stable14"}, run=outputs.__getitem__)
    assert done == ["stable14"] and marked("repair", "\nold\n\n") in one and "old too" not in one
    assert refresh_report.fit("## First\n\n### Second\n\nrow\n", True, 1) == "#### Second\n\nrow"      # the cluster's block: its heading dropped, the rest a level down
