"""The improvement loop's configs (plans/2026-11-27-improvement-loop.md)."""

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
