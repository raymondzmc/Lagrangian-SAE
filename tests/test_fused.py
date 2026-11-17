"""The fused forward pass against TransformerLens: logits, captured activations, replaced neuron activations."""

import pytest
import torch

from lsae.data.fused import HOOKS, covers, forward, fused_forward, hooked_forward

from helpers import tiny_gated_model, tiny_model, tiny_tokens, unsettled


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


# ------------------------------------------------------------------ models the fused pass does not cover


def halve_first(layer, acts):
    return acts * 0.5 if layer == 0 else acts


def test_the_pass_through_the_models_own_hooks_gives_what_the_fused_pass_gives():
    model = unsettled(tiny_model())
    fused = fused_forward(model, tokens(), mlp_post=halve_first, capture={(0, "mlp_post"), (1, "mlp_post")})
    hooked = hooked_forward(model, tokens(), mlp_post=halve_first, capture={(0, "mlp_post"), (1, "mlp_post")})
    assert close(fused.logits.log_softmax(-1), hooked.logits.log_softmax(-1))
    for point in fused.captured:
        assert close(fused.captured[point], hooked.captured[point])        # after the replacement, in both
    early = hooked_forward(model, tokens(), capture={(0, "mlp_post")}, logits=False)
    assert early.logits is None and set(early.captured) == {(0, "mlp_post")} and early.blocks_run == 1
    with pytest.raises(ValueError, match="capture"):
        hooked_forward(model, tokens(), capture={(0, "resid_pre")})


def test_a_gated_model_goes_through_its_own_hooks_and_a_plain_one_through_the_fused_pass(monkeypatch):
    gated = unsettled(tiny_gated_model())
    assert not covers(gated) and covers(tiny_model())
    out = forward(gated, tokens(), mlp_post=halve_first, capture={(1, "mlp_post")})
    by_hand = gated.run_with_hooks(tokens(), fwd_hooks=[("blocks.0.mlp.hook_post", lambda value, hook: value * 0.5)])
    assert close(out.logits.log_softmax(-1), by_hand.log_softmax(-1))
    assert not close(out.logits.log_softmax(-1), gated(tokens()).log_softmax(-1))
    assert out.captured[1, "mlp_post"].shape == (4, 12, 32)

    called = []
    monkeypatch.setattr("lsae.data.fused.hooked_forward", lambda *a, **k: called.append("hooked"))
    forward(tiny_model(), tokens())
    assert called == []                                                      # the plain model never takes the slow path


def test_gradients_reach_a_replacement_in_a_gated_model():
    model = tiny_gated_model()
    gain = torch.ones(model.cfg.n_layers, requires_grad=True)
    out = forward(model, tokens(), mlp_post=lambda layer, acts: acts * gain[layer])
    out.logits.logsumexp(-1).sum().backward()
    assert gain.grad is not None and (gain.grad.abs() > 0).all()


# ------------------------------------------------------------------ a change to the MLP's output (plan of 2026-11-17, task 5)


def test_an_mlp_out_function_that_returns_its_argument_changes_nothing_in_either_pass():
    for model, passes in ((unsettled(tiny_model()), (fused_forward, hooked_forward)), (unsettled(tiny_gated_model()), (hooked_forward,))):
        for run in passes:
            plain = run(model, tokens()).logits
            same = run(model, tokens(), mlp_out=lambda layer, mlp_in, out: out).logits
            assert torch.equal(plain, same)


def test_both_passes_give_the_mlp_out_function_the_same_input_and_output_and_use_what_it_returns():
    model = unsettled(tiny_model())
    seen = {}

    def record(name):
        def fn(layer, mlp_in, out):
            seen[name, layer] = (mlp_in.detach().clone(), out.detach().clone())
            return out + torch.linspace(0, 1, out.shape[-1]) if layer == 0 else out   # not a constant: a norm would remove it
        return fn

    fused = fused_forward(model, tokens(), mlp_out=record("fused")).logits
    hooked = hooked_forward(model, tokens(), mlp_out=record("hooked")).logits
    for layer in (0, 1):
        assert close(seen["fused", layer][0], seen["hooked", layer][0]) and close(seen["fused", layer][1], seen["hooked", layer][1])
    assert close(fused.log_softmax(-1), hooked.log_softmax(-1))
    assert not close(fused, fused_forward(model, tokens()).logits)
    # the input is what the MLP reads: the second norm's output
    mid = model.run_with_cache(tokens())[1]["blocks.0.ln2.hook_normalized"]
    assert close(seen["fused", 0][0], mid)
