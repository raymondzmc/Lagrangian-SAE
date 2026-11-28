"""Gradient agreement (Amendment 1, B2): the cosine between group means, and the read on a finished run."""

import json

import pytest
import torch

from lsae.experiments import agreement as A
from lsae.run import execute, load_run

from helpers import tiny_model, unsettled
from test_probe import probed


def test_identical_gradients_agree_fully_and_opposite_ones_not_at_all():
    a = A.Agreement((1, 2))
    v = torch.tensor([1.0, 0.0, 2.0])
    for side, sign in (("A", 1), ("B", 1), ("A", 1), ("B", -1)):
        a.add(side, sign * v)
    out = a.summary()
    assert out["1"]["pairs"] == 2 and out["1"]["cosine_mean"] == pytest.approx(0.0) and out["1"]["zero_share"] == pytest.approx(1 / 3)
    assert out["2"]["pairs"] == 1 and out["2"]["cosine_mean"] == 0.0      # B's two cancel: a zero vector has no direction
    assert out["2"]["zero_share"] == pytest.approx((1 / 3 + 1.0) / 2)


def test_a_signal_under_noise_shows_as_a_cosine_that_grows_with_the_group():
    torch.manual_seed(0)
    signal = torch.randn(2000)
    a = A.Agreement()
    for index in range(64):
        a.add("AB"[index % 2], signal + 4 * torch.randn(2000))
    out = a.summary()
    means = [out[str(g)]["cosine_mean"] for g in A.SIZES]
    assert [out[str(g)]["pairs"] for g in A.SIZES] == [32, 16, 8, 4, 2, 1]
    assert means == sorted(means) and means[0] < 0.12 and means[-1] > 0.6
    # the expected cosine of two group means: g s^2 / (g s^2 + n^2), s the signal's and n the noise's size per entry
    assert means[3] == pytest.approx(8 / (8 + 16), abs=0.08)
    noise = A.Agreement()
    for index in range(64):
        noise.add("AB"[index % 2], torch.randn(2000))
    assert abs(noise.summary()["32"]["cosine_mean"]) < 0.1


def test_the_read_on_a_joint_run_reports_both_groups_and_leaves_the_checkpoint_as_it_was(tmp_path):
    model = unsettled(tiny_model())
    execute(probed(tmp_path, "joint", probe=False, correction="recon_skip", train="both", correction_lr=1e-3), model=model)
    run = tmp_path / "runs" / "joint"
    cfg, store, _, mask = load_run(run, model)
    before = {k: v.clone() for k, v in mask.state_dict().items()}
    result = A.measure(cfg, store, mask, n_batches=8, sizes=(1, 2, 4))
    assert set(result["groups"]) == {"selection", "correction"} and result["entries"] == {"selection": 64, "correction": 2 * (2 * 16 * 16) + 2 * 16}
    assert result["groups"]["selection"]["1"]["pairs"] == 4 and result["groups"]["correction"]["4"]["pairs"] == 1
    assert all(-1 <= g[s]["cosine_mean"] <= 1 for g in result["groups"].values() for s in g)
    assert 0 <= result["groups"]["selection"]["1"]["zero_share"] <= 1
    assert all(torch.equal(v, mask.state_dict()[k]) for k, v in before.items())
    assert all(p.grad is None for p in mask.parameters())
    path = A.write(run, result)
    assert json.loads(path.read_text())["run"] == "joint" and path.name == "gradient_agreement.json"
    cfg2, store2, _, topk = load_run(run, model)
    assert A.measure(cfg2, store2, topk, n_batches=8, sizes=(1,))["order_seed"] == (cfg.data.order_seed or 0) + 1000
