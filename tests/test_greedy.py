"""Greedy allocation of a per-layer top-k budget (TEAL style; plan of 2026-11-17, task 7)."""

import pytest
import torch

from lsae.experiments.greedy import greedy_allocation

from helpers import tiny_model, unsettled
from test_mask import make, tokens


def weighted(weights):
    return lambda k: sum(w / x for w, x in zip(weights, k))


def test_greedy_moves_reach_the_optimum_of_a_convex_cost_under_the_same_total():
    cost = weighted([1, 4, 9, 16])                    # optimum: k proportional to sqrt(w), here 40, 80, 120, 160
    allocation, history = greedy_allocation(cost, [100] * 4, move=5, n_max=1000, max_iterations=100)
    assert sum(allocation) == 400
    assert cost(allocation) <= 1.01 * cost([40, 80, 120, 160])
    assert all(r["cost_after"] < r["cost_before"] for r in history if r["accepted"])
    assert not history[-1]["accepted"]


def test_an_allocation_already_at_the_optimum_is_returned_unchanged_after_one_rejected_move():
    allocation, history = greedy_allocation(weighted([1, 4, 9, 16]), [40, 80, 120, 160], move=5, n_max=1000, max_iterations=10)
    assert allocation == [40, 80, 120, 160] and len(history) == 1 and not history[0]["accepted"]


def test_no_layer_leaves_its_bounds_and_the_total_never_changes():
    allocation, _ = greedy_allocation(weighted([1, 1000]), [6, 6], move=5, n_max=11, max_iterations=50)
    assert allocation == [1, 11]                       # the one move inside the bounds, then none
    stuck, history = greedy_allocation(weighted([1, 1000]), [6, 6], move=5, n_max=10, max_iterations=50)
    assert stuck == [6, 6] and len(history) == 1 and not history[0]["accepted"]


def test_iterations_are_capped():
    _, history = greedy_allocation(weighted([1, 4, 9, 16]), [100] * 4, move=1, n_max=1000, max_iterations=3)
    assert len(history) == 3


def test_a_greedy_mask_calibrates_its_allocation_and_keeps_exactly_its_budget():
    model = unsettled(tiny_model())
    m = make(model, kind="topk_greedy", k=16, move_share=0.25, greedy_batches=2)
    m.prepare([tokens(seed=0), tokens(seed=1)])
    kept = m.kept(tokens(seed=4))
    assert (kept.sum((-1, -2)) == 16).all()
    assert int(m.greedy_k.sum()) == 16 and m.greedy_history
    per_layer = kept.sum(-1)[0, 0].tolist()
    assert per_layer == m.greedy_k.tolist()
    assert "greedy_k" in m.state_dict()


def test_the_greedy_calibration_holds_the_unmodified_models_output_for_one_batch_at_a_time(monkeypatch):
    import lsae.trainables.mask as mask_module

    model = unsettled(tiny_model())
    m = make(model, kind="topk_greedy", k=16, move_share=0.25, greedy_batches=4, max_iterations=4)
    clean_passes = []
    real = mask_module.forward

    def counting(model_, tokens_, **kwargs):
        if not kwargs:
            clean_passes.append(id(tokens_))
        return real(model_, tokens_, **kwargs)

    monkeypatch.setattr(mask_module, "forward", counting)
    m.prepare([tokens(seed=s) for s in range(4)])
    assert len(clean_passes) <= len(m.greedy_history)          # one clean pass per iteration, none cached across them
    assert m._greedy_clean is None                                # nothing kept once the calibration is done
