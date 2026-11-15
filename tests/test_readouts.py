"""Stage 3a's extra readouts: the two decoder scores of arXiv 2508.16560 and sparse probing."""

import math

import pytest
import torch

from lsae.evaluation.readouts import (decoder_pairwise_cosine, decoder_projection_score, probe_accuracy, sparse_probe)

from test_dictionary import BATCHTOPK, batch, make


def test_pairwise_cosine_is_the_mean_absolute_cosine_over_distinct_pairs_of_decoder_rows():
    rows = torch.tensor([[1.0, 0.0], [0.0, 2.0], [-3.0, -3.0]])
    expected = (0.0 + math.sqrt(0.5) + math.sqrt(0.5)) / 3
    assert decoder_pairwise_cosine(rows) == pytest.approx(expected, rel=1e-6)
    assert decoder_pairwise_cosine(rows, chunk=2) == pytest.approx(expected, rel=1e-6)   # computed in pieces, the same


def test_the_projection_score_is_the_value_at_n_times_the_batch_among_all_projections_sorted_down():
    m = make(activation=BATCHTOPK, calibration=None)
    batches = [batch(n_tokens=50, seed=s) for s in (1, 2)]
    m.fit_scales(batches[:1])
    with torch.no_grad():
        m.b_dec.add_(0.3)
    expected = []
    for b in batches:
        projections = (b.x_in / m.in_scale - m.b_dec) @ m._rows().T        # Z = (x - b_dec) W_dec^T, in the dictionary's units
        expected.append(projections.flatten().sort(descending=True).values[7 * 50].item())
    assert decoder_projection_score(m, [b.x_in for b in batches], n=7) == pytest.approx(sum(expected) / 2, rel=1e-5)


def separable(n=400, seed=0):
    g = torch.Generator().manual_seed(seed)
    y = (torch.arange(n) % 2).float()
    x = torch.rand(n, 6, generator=g)
    x[:, 3] += 2.0 * y                     # latent 3 tells the classes apart on its own
    x[:, 5] += 0.3 * y                     # latent 5 helps a little
    return x, y


def test_a_logistic_probe_separates_what_is_separable_and_is_at_chance_on_noise():
    x, y = separable()
    assert probe_accuracy(x[:300], y[:300], x[300:], y[300:]) > 0.95
    noise = torch.rand(400, 6, generator=torch.Generator().manual_seed(1))
    assert abs(probe_accuracy(noise[:300], y[:300], noise[300:], y[300:]) - 0.5) < 0.15


def test_a_sparse_probe_picks_the_latents_whose_class_means_differ_most_and_probes_on_them_alone():
    x, y = separable()
    out = sparse_probe(x[:300], y[:300], x[300:], y[300:], ks=(1, 2))
    assert out[1]["latents"] == [3] and out[2]["latents"] == [3, 5]
    assert out[1]["accuracy"] > 0.95 and out[2]["accuracy"] >= out[1]["accuracy"] - 0.02


def test_a_text_is_the_mean_of_its_positions_whatever_it_is_padded_to_in_its_batch():
    import numpy as np

    from lsae.config import SiteSection
    from lsae.data.activations import read_site
    from lsae.evaluation.readouts import pooled_features
    from helpers import D_MODEL, tiny_model, tiny_tokens

    site = SiteSection(input="blocks.1.hook_resid_pre", target="blocks.1.hook_resid_pre")
    model = tiny_model()
    m = make(activation={"kind": "topk", "k": 4}, calibration=None, d_in=D_MODEL, d_out=D_MODEL)
    texts = [tiny_tokens(1, seed=s)[0][:length].astype(np.int64).tolist() for s, length in ((1, 12), (2, 5), (3, 9))]
    with torch.no_grad():
        m.fit_scales([batch(d=D_MODEL)])
    latents, residual = pooled_features(model, m, site, texts, first=1, device="cpu", batch_texts=2)
    assert latents.shape == (3, m.n) and residual.shape == (3, D_MODEL)
    for index, tokens in enumerate(texts):
        x, _ = read_site(model, site, torch.tensor([tokens]))
        _, acts = m.reconstruct(x[0, 1:])
        assert torch.allclose(latents[index], acts.mean(0), atol=1e-5) and torch.allclose(residual[index], x[0, 1:].mean(0), atol=1e-5)


def test_a_probing_task_is_balanced_and_split_in_the_order_of_the_rows():
    from lsae.evaluation.readouts import binary_task

    labels = [0, 1, 2, 1, 0, 1, 1, 2, 0, 1, 2, 2, 1, 0]
    task = binary_task(labels, positive=1, per_class=4, test_share=0.25)
    assert task["train"] == ([1, 3, 5, 0, 2, 4], [1, 1, 1, 0, 0, 0]) and task["test"] == ([6, 7], [1, 0])
    assert binary_task(labels, positive=2, per_class=5, test_share=0.2) is None   # there are only four of that class
