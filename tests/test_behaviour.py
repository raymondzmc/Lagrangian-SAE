"""Behaviour measures of the fixed-KL task (``lsae.experiments.behaviour``)."""

import json

import numpy as np
import pytest
import torch

from lsae.data.fused import forward
from lsae.experiments import behaviour as B

from helpers import tiny_gated_model, tiny_tokens, unsettled


def test_the_unmodified_model_against_itself_has_no_divergence_and_full_agreement():
    model = unsettled(tiny_gated_model())
    t = B.per_token(model, B.Unmodified(model), tiny_tokens(8), 4, 1, "cpu")
    s = B.summarise(t)
    assert s["kl"] == pytest.approx(0.0, abs=1e-6) and s["top1_agreement"] == 1.0 and s["ce_delta"] == pytest.approx(0.0, abs=1e-6)
    assert s["tokens"] == 8 * 11 and "deciles" not in s


def test_deciles_split_tokens_by_count_into_ten_equal_groups_and_a_fixed_count_has_none():
    n = 1000
    count = torch.arange(n, dtype=torch.float64) % 50
    kl = count / 100
    t = {"kl": kl, "agree": count < 25, "count": count, "ce_clean": torch.zeros(n, dtype=torch.float64), "ce_arm": kl}
    s = B.summarise(t)
    assert len(s["deciles"]) == 10
    assert [d["count_mean"] for d in s["deciles"]] == sorted(d["count_mean"] for d in s["deciles"])
    assert s["deciles"][0]["top1_agreement"] == 1.0 and s["deciles"][-1]["top1_agreement"] == 0.0
    assert s["kl_p50"] == pytest.approx(float(torch.quantile(kl.float(), 0.5)))
    t["count"] = torch.full((n,), 7.0, dtype=torch.float64)
    assert B.summarise(t)["deciles"] is None


def test_continuation_scores_do_not_depend_on_what_else_is_in_the_batch():
    model = unsettled(tiny_gated_model())
    arm = B.Unmodified(model)
    items = [([1, 2, 3], [4, 5]), ([7], [8, 9, 10, 11]), ([3, 3, 3, 3, 3], [2])]
    together = B.continuation_logprobs(arm, items, "cpu")
    for item, value in zip(items, together):
        alone = B.continuation_logprobs(arm, [item], "cpu")[0]
        c, x = item
        logp = forward(model, torch.tensor([c + x])).logits.log_softmax(-1)[0]
        direct = sum(float(logp[len(c) - 1 + i, tok]) for i, tok in enumerate(x))
        assert value == pytest.approx(alone, abs=1e-4) and value == pytest.approx(direct, abs=1e-4)


def transcoder_weights(model, features=24, seed=0, dead=False):
    g = torch.Generator().manual_seed(seed)
    d = model.cfg.d_model
    out = []
    for _ in range(model.cfg.n_layers):
        w = {"W_enc": torch.randn(features, d, generator=g), "W_dec": 0.1 * torch.randn(features, d, generator=g),
             "b_enc": torch.randn(features, generator=g), "b_dec": torch.randn(d, generator=g)}
        if dead:
            w["W_enc"].zero_()
            w["b_enc"].fill_(-1.0)
        out.append(w)
    return out


def test_the_transcoders_read_the_mlps_own_input_and_replace_its_output():
    model = unsettled(tiny_gated_model())
    tc = B.Transcoders(model, transcoder_weights(model))
    tokens = torch.from_numpy(tiny_tokens(4).astype("int64"))
    seen = {}
    model.run_with_hooks(tokens, fwd_hooks=[("blocks.0.ln2.hook_normalized", lambda v, hook: seen.setdefault("n", v)),
                                            ("blocks.0.mlp.hook_pre", lambda v, hook: seen.setdefault("pre", v))])
    assert torch.allclose(tc.mlp_input(0, seen["n"]) @ model.blocks[0].mlp.W_gate, seen["pre"], atol=1e-5)
    dead = B.Transcoders(model, transcoder_weights(model, dead=True))
    logits, count = dead.run(tokens)
    assert float(count.abs().sum()) == 0.0
    b = [w["b_dec"] for w in transcoder_weights(model, dead=True)]
    expected = model.run_with_hooks(tokens, fwd_hooks=[(f"blocks.{layer}.hook_mlp_out", (lambda layer: lambda v, hook: b[layer].expand_as(v))(layer))
                                                       for layer in range(2)])
    assert torch.allclose(logits, expected, atol=1e-5)
    live_logits, live_count = tc.run(tokens)
    assert 0 < float(live_count.mean()) < 2 * 24
    assert tc.layer_tokens == 4 * 11 and tc.layer_sum.shape == (2,)
    fvu = tc.single_layer_fvu(tokens, 1)
    assert len(fvu) == 2 and all(e > 0 and v > 0 for e, v in fvu)


def test_every_measure_runs_end_to_end_on_tiny_data(tmp_path):
    rng = np.random.default_rng(0)
    data = tmp_path
    np.save(data / "wikitext103-test-c256.npy", tiny_tokens(8, seed=3))
    rows = [{"context": rng.integers(0, 50, 5).tolist(), "choices": [rng.integers(0, 50, 2).tolist() for _ in range(4)],
             "chars": [3, 4, 5, 6], "label": 1} for _ in range(6)]
    (data / "arc_easy.json").write_text(json.dumps(rows))
    (data / "hellaswag.json").write_text(json.dumps(rows))
    (data / "mmlu.json").write_text(json.dumps({"letters": [1, 2, 3, 4], "rows": [{"context": r["context"], "label": 0} for r in rows]}))
    model = unsettled(tiny_gated_model())
    reference = B.answers(B.Unmodified(model), data, "cpu", quick=False)
    scores = B.benchmark_scores(reference, reference)
    assert all(v["agreement_with_unmodified"] == 1.0 and v["rows"] == 6 for v in scores.values())


def test_a_leading_token_scores_the_same_original_tokens():
    model = unsettled(tiny_gated_model())
    rows = tiny_tokens(8)[:, :11]
    plain = B.per_token(model, B.Unmodified(model), rows, 4, 1, "cpu")
    lead = B.per_token(model, B.Unmodified(model), B.with_bos(rows, 3), 4, 2, "cpu")
    assert plain["kl"].numel() == lead["kl"].numel() == 8 * 10
    assert B.with_bos(rows, 3)[:, 0].tolist() == [3] * 8 and B.with_bos(rows, None) is rows
