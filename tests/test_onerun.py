"""The one-run plan of 24 Nov (plans/2026-11-24-one-run.md): wave 1's configs."""
import pytest
import torch

from lsae.config import NeuronMaskSection, RunConfig
from lsae.experiments import neurons, onerun
from lsae.trainables.mask import NeuronMask

from helpers import tiny_model, unsettled
from test_mask import tokens
from test_screen import differing

K = 35016


def test_a_re_mixing_only_correction_starts_as_the_model_and_has_no_bypass():
    model = unsettled(tiny_model())
    def mask(correction):
        section = NeuronMaskSection.model_validate({"kind": "neuron_mask", "calibration_batches": 2, "correction": correction,
                                                    "train": "correction" if correction else "mask",
                                                    "mask": {"kind": "topk_layer", "k": [8, 8]}})
        m = NeuronMask(section, model, first_position=1)
        m.prepare([tokens(seed=0), tokens(seed=1)])
        return m
    plain, remix = mask(None), mask("recon")
    assert not hasattr(remix, "correction_weight") and torch.equal(remix.correction_recon[0], torch.eye(remix.correction_recon.shape[-1]))
    assert torch.allclose(plain.masked_logits(tokens(seed=2))[0], remix.masked_logits(tokens(seed=2))[0], atol=1e-5)
    out = remix.training_step(tokens(seed=2))
    out.task_loss.backward()
    assert remix.correction_recon.grad.abs().sum() > 0 and remix.correction_bias.grad is not None
    with torch.no_grad():
        remix.correction_recon.mul_(0.5)
    assert not torch.allclose(plain.masked_logits(tokens(seed=2))[0], remix.masked_logits(tokens(seed=2))[0], atol=1e-5)


def test_step_2s_runs_change_only_what_each_test_names():
    runs = {c["run"]["name"]: c for c in onerun.step2_configs(good_multiplier=0.25, worst_multiplier=0.33)}
    base = neurons.config("M-dual", neurons.QWEN, K, 42)
    half = runs["nq-M-dual-lr0.05-K35016-s42"]
    assert differing(half, base) == {"run.name", "run.arm", "optim.lr", "log.snapshot_at"} and half["optim"]["lr"] == 0.05
    assert half["data"]["batch_contexts"] == 8 and RunConfig.model_validate(half).n_steps == 5000      # the normal batch
    for rate in (0.01, 0.03, 0.1):
        c = RunConfig.model_validate(runs[f"nq-M-dual-c200-lr{rate:g}-K35016-s42"])
        assert (c.n_steps, c.optim.schedule, c.optim.lr, c.run.init_from) == (200, "constant", rate, "starts/nq-M-dual-lr0.01-K35016-s42")
        assert c.log.snapshot_at == [0.0, 0.25, 0.5, 1.0] and c.objective.terms[0].controller.initial == 0.25
        assert c.trainable.mask.average_from_step is None
    stay = RunConfig.model_validate(runs["nq-M-dual-stay-K35016-s42"])
    assert (stay.n_steps, stay.optim.schedule, stay.optim.lr, stay.run.init_from) == (1000, "constant", 0.1, "starts/nq-M-dual-lr0.01-K35016-s42")
    leave = RunConfig.model_validate(runs["nq-M-dual-leave-K35016-s42"])
    assert (leave.n_steps, leave.optim.lr, leave.run.init_from) == (1000, 0.01, "starts/nq-M-dual-snap-K35016-s42-step1500")
    assert leave.objective.terms[0].controller.initial == 0.33 and len(leave.log.snapshot_at) == 11
    assert len(runs) == 6


def test_stage_as_pilots_give_four_arms_the_same_grid_at_five_percent_on_two_models_less_those_that_exist():
    have = {f"{t}-topk-uniform+{a}-lr{r:g}-K{k}-s42" for t, k in (("ng", 1848), ("nq", 5832)) for a in ("rcorr", "corr") for r in (1e-4, 1e-3)}
    runs = {c["run"]["name"]: c for c in onerun.correction_pilot_configs(have)}
    assert len(runs) == 24 and not set(runs) & have
    for test, k, setting in (("ng", 1848, neurons.GPT2), ("nq", 5832, neurons.QWEN)):
        for rate in onerun.GRID:
            tag = f"lr{rate:g}"
            assert RunConfig.model_validate(runs[f"{test}-topk-uniform+remix-{tag}-K{k}-s42"]).trainable.correction == "recon"
            joint = RunConfig.model_validate(runs[f"{test}-M-dual+rcorr-joint-{tag}-K{k}-s42"])
            assert (joint.trainable.train, joint.trainable.correction_lr, joint.optim.lr) == ("both", rate, 0.1)
            assert joint.n_steps == neurons.steps(setting)
        for arm in ("rcorr", "corr"):
            for rate in (1e-6, 1e-5):
                c = runs[f"{test}-topk-uniform+{arm}-lr{rate:g}-K{k}-s42"]
                old = neurons.config(f"topk-uniform+{arm}-lr0.0001", setting, k, 42, lr=1e-4)
                assert differing(c, old) == {"run.name", "run.arm", "optim.lr"} and c["optim"]["lr"] == rate
    assert onerun.GRID == (1e-6, 1e-5, 1e-4, 1e-3)
