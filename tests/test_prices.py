"""The price read on neurons (plan of 2026-11-17, task 10): the marginal KL a neuron saves at its gate."""

import math

import pytest
import torch

from lsae.data.fused import forward
from lsae.evaluation.prices import band, exact_toggle, neuron_prices, price_terms, spread

from helpers import tiny_model, unsettled
from test_mask import make, thresholds, tokens


def kl_sum(model, mask, batch, first, override=None):
    """The summed KL of the masked model from the clean one, with ``override(layer, value)`` applied to the masked
    neuron values (the value the output projection reads)."""
    clean = forward(model, batch).logits.log_softmax(-1)

    def fn(layer, acts):
        out = mask._mask_layer(layer, acts, None, training=False)[0]
        return override(layer, out, acts) if override else out

    masked = forward(model, batch, mlp_post=fn).logits.log_softmax(-1)
    return (clean.exp() * (clean - masked)).sum(-1)[:, first:].sum()


def test_the_kl_gradient_on_a_neurons_value_matches_a_finite_difference():
    model = unsettled(tiny_model()).double()
    m = thresholds(model).double()
    batch = tokens(n=2, seed=3)
    terms = price_terms(model, m, batch, first=1)
    layer, c, p, j = 0, 1, 5, 7
    eps = 1e-5

    def bump(sign):
        def override(l, out, acts):
            if l == layer:
                out = out.clone()
                out[c, p, j] += sign * eps
            return out
        return override

    slope = (kl_sum(model, m, batch, 1, bump(1)) - kl_sum(model, m, batch, 1, bump(-1))) / (2 * eps)
    assert terms[layer]["g_kl"][c, p, j].item() == pytest.approx(slope.item(), rel=1e-4, abs=1e-9)


def test_band_tokens_are_those_within_the_band_of_the_gate_for_thresholds_and_for_top_k():
    model = unsettled(tiny_model())
    m = thresholds(model)
    terms = price_terms(model, m, tokens(n=2, seed=3), first=1)
    t = terms[0]
    magnitude = t["deviation"].abs() / m.scale[0]
    expected = (magnitude - m.threshold[0]).abs() <= 0.1 * m.threshold[0]
    assert torch.equal(band(m, 0, t["deviation"], 0.1), expected)
    k = make(model, kind="topk_layer", k=[3, 5])
    k.prepare([tokens(seed=0), tokens(seed=1)])
    dev = price_terms(model, k, tokens(n=2, seed=3), first=1)[1]["deviation"]
    kth = dev.abs().topk(5, dim=-1).values[..., -1:]
    assert torch.equal(band(k, 1, dev, 0.1), (dev.abs() - kth).abs() <= 0.1 * kth)


def test_the_exact_toggle_is_the_kl_change_of_flipping_a_neurons_decision_on_its_band_tokens():
    model = unsettled(tiny_model())
    m = thresholds(model)
    batch = tokens(n=2, seed=3)
    terms = price_terms(model, m, batch, first=1)
    layer, j = 1, 4
    in_band = band(m, layer, terms[layer]["deviation"], 0.5)
    in_band[:, :1] = False
    keep = terms[layer]["keep"]
    base = kl_sum(model, m, batch, 1)

    def flip(which):
        def override(l, out, acts):
            if l != layer:
                return out
            out = out.clone()
            sel = in_band[..., j] & which[..., j]
            off = m.baseline[layer][j]
            out[..., j] = torch.where(sel, off if which is keep else acts[..., j], out[..., j])
            return out
        return override

    dropped = ~keep
    saved = (kl_sum(model, m, batch, 1, flip(keep)) - base) - (kl_sum(model, m, batch, 1, flip(dropped)) - base)
    n = int(in_band[..., j].sum())
    out = exact_toggle(model, m, batch.numpy(), [(layer, j)], band_width=0.5, batch_contexts=2, first=1)
    assert out[0]["band_tokens"] == n and out[0]["saved_per_token"] == pytest.approx((saved / n).item(), rel=1e-4)


def test_a_neuron_is_read_only_with_enough_band_tokens_and_the_spread_is_unbounded_when_the_low_end_is_not_positive():
    model = unsettled(tiny_model())
    m = thresholds(model)
    rows = torch.cat([tokens(seed=s) for s in range(2)]).numpy()
    loose = neuron_prices(model, m, rows, batch_contexts=8, first=1, band_width=0.5, min_band_tokens=1, min_tokens=1)
    strict = neuron_prices(model, m, rows, batch_contexts=8, first=1, band_width=0.5, min_band_tokens=10**6, min_tokens=1)
    assert loose["read"] > strict["read"] == 0
    assert set(loose) >= {"marginal", "h", "band_tokens", "p10", "p50", "p90", "ratio", "share_not_positive"}
    assert spread([1.0, 2.0, 3.0] * 10)["ratio"] == pytest.approx(
        spread([1.0, 2.0, 3.0] * 10)["p90"] / spread([1.0, 2.0, 3.0] * 10)["p10"])
    assert math.isinf(spread([-1.0, 0.5, 2.0] * 10)["ratio"])


def test_a_finished_mask_run_is_read_for_its_prices_and_checked_by_toggling_neurons_from_each_fifth(tmp_path):
    import json

    from lsae.evaluation.prices import read_prices
    from lsae.run import execute
    from test_mask_run import mask_cfg

    model = unsettled(tiny_model())
    execute(mask_cfg(tmp_path, train_contexts=80), model=model)
    run_dir = tmp_path / "runs" / "unit-mask"
    rows = torch.cat([tokens(seed=s) for s in range(2)]).numpy()
    out = read_prices(run_dir, model, rows, rows[:8], n_toggle=10, band_width=0.5, min_band_tokens=1, min_tokens=1)
    assert json.loads((run_dir / "read-prices.json").read_text()) == out
    assert out["toggled"] == min(10, out["read"]) and len(out["exact"]) == out["toggled"]
    assert -1 <= out["rank_correlation_marginal_exact"] <= 1
    assert {"p10", "p90", "ratio", "h_spread"} <= set(out)


def test_the_prediction_needs_the_spread_in_every_seed():
    from lsae.evaluation.prices import prediction

    good = {"topk": [12.0, 15.0, 11.0], "learned": [2.0, 2.5, 2.9], "correlation": [0.8, 0.9, 0.75]}
    assert prediction(**good) == "holds"
    assert prediction(**{**good, "topk": [2.0, 2.5, 2.9]}) == "cut"
    assert prediction(**{**good, "learned": [2.0, 3.5, 2.9]}) == "mixed"
    assert prediction(**{**good, "correlation": [0.8, 0.6, 0.9]}).startswith("read on the exact figures")
