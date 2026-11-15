"""Token files with fixed splits, and activations read from a model at a site."""

import json

import numpy as np
import pytest
import torch

from lsae.config import SiteSection
from lsae.data import activations
from lsae.data.activations import ActivationSource, read_site, read_site_fused, site_widths
from lsae.data.tokens import TokenStore, context_order, save_token_file

from helpers import D_MODEL, N_CTX, tiny_model, tiny_tokens, unsettled

SAE_SITE = SiteSection(input="blocks.1.hook_resid_pre", target="blocks.1.hook_resid_pre")
TRANSCODER_SITE = SiteSection(input="blocks.1.ln2.hook_normalized", target="blocks.1.hook_mlp_out")


def test_token_file_round_trips_with_a_checksum_manifest(tmp_path):
    tokens = tiny_tokens()
    path = tmp_path / "toy.npy"
    manifest = save_token_file(path, tokens, source={"dataset": "toy", "seed": 0})
    store = TokenStore(path)
    assert np.array_equal(store.rows((0, 88)), tokens)
    assert json.loads((tmp_path / "toy.json").read_text())["sha256"] == manifest["sha256"] == store.sha256()
    assert manifest["contexts"] == 88 and manifest["context_length"] == N_CTX


def test_rows_outside_the_file_are_refused(tmp_path):
    path = tmp_path / "toy.npy"
    save_token_file(path, tiny_tokens(), source={})
    with pytest.raises(IndexError):
        TokenStore(path).rows((80, 100))


def test_a_batch_holds_every_position_of_its_contexts_in_order():
    model, tokens = tiny_model(), tiny_tokens()
    source = ActivationSource(model, SAE_SITE, tokens[:8], batch_contexts=4,
                              drop_first_position=False, device="cpu")
    batches = list(source)
    assert len(source) == len(batches) == 2
    assert batches[0].x_in.shape == (4 * N_CTX, D_MODEL)
    _, cache = model.run_with_cache(torch.from_numpy(tokens[:4]).long(), names_filter=SAE_SITE.input)
    assert torch.allclose(batches[0].x_in, cache[SAE_SITE.input].reshape(-1, D_MODEL), atol=1e-6)
    assert batches[0].x_tgt is batches[0].x_in or torch.equal(batches[0].x_tgt, batches[0].x_in)


def test_dropping_the_first_position_removes_one_token_per_context():
    model, tokens = tiny_model(), tiny_tokens()
    source = ActivationSource(model, SAE_SITE, tokens[:4], batch_contexts=4,
                              drop_first_position=True, device="cpu")
    (batch,) = list(source)
    _, cache = model.run_with_cache(torch.from_numpy(tokens[:4]).long(), names_filter=SAE_SITE.input)
    assert torch.allclose(batch.x_in, cache[SAE_SITE.input][:, 1:].reshape(-1, D_MODEL), atol=1e-6)


def test_a_transcoder_site_pairs_the_mlp_input_with_its_output():
    model, tokens = tiny_model(), tiny_tokens()
    source = ActivationSource(model, TRANSCODER_SITE, tokens[:4], batch_contexts=4,
                              drop_first_position=True, device="cpu")
    (batch,) = list(source)
    _, cache = model.run_with_cache(torch.from_numpy(tokens[:4]).long())
    assert torch.allclose(batch.x_in, cache[TRANSCODER_SITE.input][:, 1:].reshape(-1, D_MODEL), atol=1e-6)
    assert torch.allclose(batch.x_tgt, cache[TRANSCODER_SITE.target][:, 1:].reshape(-1, D_MODEL), atol=1e-6)
    assert not torch.allclose(batch.x_in, batch.x_tgt)


def test_a_trailing_partial_batch_is_dropped():
    model, tokens = tiny_model(), tiny_tokens()
    source = ActivationSource(model, SAE_SITE, tokens[:10], batch_contexts=4,
                              drop_first_position=True, device="cpu")
    assert len(source) == 2 and len(list(source)) == 2


def test_iterating_twice_gives_the_same_stream():
    model, tokens = tiny_model(), tiny_tokens()
    source = ActivationSource(model, SAE_SITE, tokens[:8], batch_contexts=4,
                              drop_first_position=True, device="cpu")
    first = [b.x_in.clone() for b in source]
    second = [b.x_in for b in source]
    assert all(torch.equal(a, b) for a, b in zip(first, second))


def test_site_widths_are_read_from_the_model():
    assert site_widths(tiny_model(), TRANSCODER_SITE) == (D_MODEL, D_MODEL)


def test_an_unknown_hook_is_an_error():
    with pytest.raises(KeyError, match="blocks.9"):
        site_widths(tiny_model(), SiteSection(input="blocks.9.hook_resid_pre", target="blocks.9.hook_resid_pre"))


def test_an_order_seed_permutes_the_contexts_reproducibly():
    order = context_order(10, seed=3)
    assert sorted(order.tolist()) == list(range(10))
    assert np.array_equal(context_order(10, seed=3), order)
    assert not np.array_equal(context_order(10, seed=4), order)
    assert context_order(10, seed=None).tolist() == list(range(10))


def test_the_source_reads_contexts_in_the_given_order():
    model, tokens = tiny_model(), tiny_tokens()
    order = np.array([5, 2, 7, 0])
    source = ActivationSource(model, SAE_SITE, tokens, batch_contexts=4, drop_first_position=False,
                              device="cpu", order=order)
    assert len(source) == 1
    assert source.token_batch(0).tolist() == tokens[order].tolist()


# ------------------------------------------------- the fused reader against TransformerLens


@pytest.mark.parametrize("site", [SAE_SITE, TRANSCODER_SITE], ids=["sae", "transcoder"])
@pytest.mark.parametrize("normalization", ["LN", "LNPre"])
@pytest.mark.parametrize("act_fn", ["gelu", "gelu_new"])
def test_the_fused_reader_gives_the_activations_transformer_lens_gives(site, normalization, act_fn):
    model = unsettled(tiny_model(normalization=normalization, act_fn=act_fn))
    tokens = torch.from_numpy(tiny_tokens()[:4]).long()
    fused, reference = read_site_fused(model, site, tokens), read_site(model, site, tokens)
    for fast, slow in zip(fused, reference):
        assert fast.shape == slow.shape
        assert torch.allclose(fast, slow, rtol=1e-4, atol=1e-5)


def test_the_source_uses_the_fused_reader_and_says_so():
    model, tokens = unsettled(tiny_model()), tiny_tokens()
    source = ActivationSource(model, TRANSCODER_SITE, tokens[:4], batch_contexts=4,
                              drop_first_position=False, device="cpu")
    assert source.reader == "fused"
    (batch,) = list(source)
    _, cache = model.run_with_cache(torch.from_numpy(tokens[:4]).long())
    assert torch.allclose(batch.x_in, cache[TRANSCODER_SITE.input].reshape(-1, D_MODEL), rtol=1e-4, atol=1e-5)
    assert torch.allclose(batch.x_tgt, cache[TRANSCODER_SITE.target].reshape(-1, D_MODEL), rtol=1e-4, atol=1e-5)


def test_a_site_the_fused_reader_does_not_know_is_read_with_transformer_lens():
    model, tokens = tiny_model(), tiny_tokens()
    site = SiteSection(input="blocks.1.hook_resid_mid", target="blocks.1.hook_resid_mid")
    source = ActivationSource(model, site, tokens[:4], batch_contexts=4, drop_first_position=False, device="cpu")
    assert source.reader == "transformer_lens"
    (batch,) = list(source)
    _, cache = model.run_with_cache(torch.from_numpy(tokens[:4]).long(), names_filter=site.input)
    assert torch.allclose(batch.x_in, cache[site.input].reshape(-1, D_MODEL), atol=1e-6)


def test_a_fused_reader_that_disagrees_with_transformer_lens_is_not_used(monkeypatch):
    def wrong(model, site, tokens):
        x_in, x_tgt = read_site(model, site, tokens)
        return x_in * 1.01, x_tgt

    monkeypatch.setattr(activations, "read_site_fused", wrong)
    model, tokens = tiny_model(), tiny_tokens()
    source = ActivationSource(model, SAE_SITE, tokens[:4], batch_contexts=4, drop_first_position=False, device="cpu")
    assert source.reader == "transformer_lens"
    (batch,) = list(source)
    _, cache = model.run_with_cache(torch.from_numpy(tokens[:4]).long(), names_filter=SAE_SITE.input)
    assert torch.allclose(batch.x_in, cache[SAE_SITE.input].reshape(-1, D_MODEL), atol=1e-6)


# ------------------------------------------------------------------ the same text in another tokenizer


def test_contexts_are_retokenised_from_their_text_and_cut_to_the_first_tokens():
    from lsae.data.tokens import retokenize

    def decode(ids):                       # a stand-in "old" tokenizer: one letter per id
        return "".join(chr(ord("a") + i) for i in ids)

    def encode(text):                      # and a "new" one: pairs of letters
        return [ord(text[i]) * 100 + ord(text[i + 1]) for i in range(0, len(text) - 1, 2)]

    rows = np.array([[0, 1, 2, 3, 4, 5], [5, 4, 3, 2, 1, 0]], dtype=np.int32)
    out, skipped = retokenize(rows, decode, encode, length=2)
    assert out.dtype == np.int32 and out.tolist() == [[9798, 10000], [10301, 10099]] and skipped == 0   # 'ab', 'cd' and 'fe', 'dc'


def test_a_row_too_short_in_the_new_tokenizer_is_left_out_and_counted():
    from lsae.data.tokens import retokenize

    rows = np.array([[1, 2, 3, 4], [9, 9, 9, 9], [5, 6, 7, 8]], dtype=np.int32)
    encode = lambda text: [] if text == "9 9 9 9" else [int(t) for t in text.split()]
    out, skipped = retokenize(rows, lambda ids: " ".join(map(str, ids)), encode, length=3)
    assert out.tolist() == [[1, 2, 3], [5, 6, 7]] and skipped == 1


# ------------------------------------------------------------------ activations kept on disk


def cached(tmp_path, model, tokens, name="cache.npy"):
    from lsae.data.activations import write_activation_cache

    path = tmp_path / name
    write_activation_cache(model, SAE_SITE.input, tokens, path, batch_contexts=4, device="cpu")
    return path


def test_a_source_reading_a_cache_gives_the_batches_the_model_gives(tmp_path):
    model, tokens = unsettled(tiny_model()), tiny_tokens()[:12]
    order = np.array([5, 2, 7, 0, 11, 3, 1, 9])
    kwargs = dict(batch_contexts=4, drop_first_position=True, device="cpu", order=order)
    live = ActivationSource(model, SAE_SITE, tokens, **kwargs)
    stored = ActivationSource(model, SAE_SITE, tokens, cache=cached(tmp_path, model, tokens), **kwargs)
    assert stored.reader == "cache" and len(stored) == len(live) == 2
    for from_cache, from_model in zip(stored, live):
        assert from_cache.x_in.dtype == torch.float32 and from_cache.x_in.shape == from_model.x_in.shape
        assert torch.allclose(from_cache.x_in, from_model.x_in, rtol=2e-3, atol=1e-4)  # half precision on disk
        assert from_cache.x_tgt is from_cache.x_in


def test_a_cache_reader_does_not_run_the_model_after_its_first_check(tmp_path, monkeypatch):
    model, tokens = tiny_model(), tiny_tokens()[:8]
    source = ActivationSource(model, SAE_SITE, tokens, batch_contexts=4, drop_first_position=False, device="cpu",
                              cache=cached(tmp_path, model, tokens))

    def refuse(*args, **kwargs):
        raise AssertionError("the model was run")

    monkeypatch.setattr(activations, "read_site", refuse)
    monkeypatch.setattr(activations, "read_site_fused", refuse)
    assert len(list(source)) == 2


def test_a_cache_that_disagrees_with_the_model_is_refused(tmp_path):
    tokens = tiny_tokens()[:8]
    path = cached(tmp_path, tiny_model(seed=1), tokens)
    with pytest.raises(ValueError, match="does not hold"):
        ActivationSource(tiny_model(seed=0), SAE_SITE, tokens, batch_contexts=4, drop_first_position=False,
                         device="cpu", cache=path)


def test_a_cache_of_other_rows_is_refused(tmp_path):
    model, tokens = tiny_model(), tiny_tokens()
    path = cached(tmp_path, model, tokens[:8])
    with pytest.raises(ValueError, match="contexts"):
        ActivationSource(model, SAE_SITE, tokens[:12], batch_contexts=4, drop_first_position=False, device="cpu", cache=path)
    shifted = cached(tmp_path, model, tokens[4:12], name="shifted.npy")
    with pytest.raises(ValueError, match="does not hold"):
        ActivationSource(model, SAE_SITE, tokens[:8], batch_contexts=4, drop_first_position=False, device="cpu", cache=shifted)


def test_a_cache_holds_one_site_so_a_transcoder_cannot_read_it(tmp_path):
    model, tokens = tiny_model(), tiny_tokens()[:8]
    with pytest.raises(ValueError, match="one site"):
        ActivationSource(model, TRANSCODER_SITE, tokens, batch_contexts=4, drop_first_position=False, device="cpu",
                         cache=cached(tmp_path, model, tokens))


def test_rows_past_those_another_file_holds_are_kept_only_if_the_rows_before_them_are_that_file(tmp_path):
    from lsae.data.tokens import rows_after, save_token_file

    stream = np.arange(40, dtype=np.int32).reshape(10, 4)
    held = save_token_file(tmp_path / "held.npy", stream[:6], source={})["sha256"]
    assert np.array_equal(rows_after(stream, 6, held, tmp_path / "scratch.npy"), stream[6:])
    assert not (tmp_path / "scratch.npy").exists() and not (tmp_path / "scratch.json").exists()
    other = stream.copy()
    other[2, 1] += 1
    with pytest.raises(ValueError, match="are not the file"):
        rows_after(other, 6, held, tmp_path / "scratch.npy")
