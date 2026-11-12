"""The fused forward pass against TransformerLens: logits, captured activations, replaced neuron activations."""

import pytest
import torch

from lsae.data.fused import HOOKS, fused_forward

from helpers import tiny_model, tiny_tokens, unsettled


def tokens():
    return torch.from_numpy(tiny_tokens()[:4]).long()


def close(a, b):
    return torch.allclose(a, b, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("normalization", ["LN", "LNPre"])
@pytest.mark.parametrize("act_fn", ["gelu", "gelu_new"])
def test_logits_give_the_next_token_distribution_transformer_lens_gives(normalization, act_fn):
    model = unsettled(tiny_model(normalization=normalization, act_fn=act_fn))
    out = fused_forward(model, tokens())
    assert close(out.logits.log_softmax(-1), model(tokens()).log_softmax(-1))


def test_captured_activations_are_the_ones_in_the_cache():
    model = unsettled(tiny_model())
    wanted = {(0, "mlp_post"), (0, "mlp_out"), (1, "resid_pre"), (1, "ln2_normalized"), (1, "mlp_post"), (1, "mlp_out")}
    out = fused_forward(model, tokens(), capture=wanted)
    _, cache = model.run_with_cache(tokens())
    assert set(out.captured) == wanted
    for (layer, point), value in out.captured.items():
        assert close(value, cache[f"blocks.{layer}.{HOOKS[point]}"]), (layer, point)


def test_without_logits_the_pass_stops_once_everything_asked_for_is_captured():
    model = unsettled(tiny_model())
    out = fused_forward(model, tokens(), capture={(0, "mlp_out")}, logits=False)
    assert out.logits is None and set(out.captured) == {(0, "mlp_out")}
    assert out.blocks_run == 1


def test_replacing_neuron_activations_acts_like_a_hook_on_the_mlp():
    model = unsettled(tiny_model())

    def halve_first(layer, acts):
        return acts * 0.5 if layer == 0 else acts

    out = fused_forward(model, tokens(), mlp_post=halve_first, capture={(1, "mlp_post")})
    reference, cache = model.run_with_cache(tokens())  # unmodified, for contrast
    hooked = model.run_with_hooks(tokens(), fwd_hooks=[("blocks.0.mlp.hook_post", lambda value, hook: value * 0.5)])
    assert close(out.logits.log_softmax(-1), hooked.log_softmax(-1))
    assert not close(out.logits.log_softmax(-1), reference.log_softmax(-1))
    assert not close(out.captured[1, "mlp_post"], cache["blocks.1.mlp.hook_post"])   # later layers see the change


def test_gradients_reach_whatever_the_replacement_depends_on():
    model = tiny_model()
    gain = torch.ones(model.cfg.n_layers, requires_grad=True)
    out = fused_forward(model, tokens(), mlp_post=lambda layer, acts: acts * gain[layer])
    out.logits.logsumexp(-1).sum().backward()
    assert gain.grad is not None and (gain.grad.abs() > 0).all()


def test_a_model_the_fused_pass_does_not_cover_is_refused():
    model = tiny_model()
    model.cfg.attn_only = True
    with pytest.raises(ValueError, match="does not cover"):
        fused_forward(model, tokens())
