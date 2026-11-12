"""A cross-layer transcoder on a language model through the shared loop (T4)."""

import copy
import json

import pytest
import torch

from lsae.config import RunConfig
from lsae.data.activations import MultiSiteSource
from lsae.data.tokens import save_token_file
from lsae.evaluation.clt import evaluate_clt
from lsae.run import evaluate_run, execute

from conftest import BASE_CONFIG
from helpers import D_MODEL, N_CTX, tiny_model, tiny_tokens, unsettled
from test_clt import make as make_clt

N_LAYERS = 2


def test_the_source_gives_every_layers_mlp_input_and_output_with_positions_flattened():
    model, tokens = unsettled(tiny_model()), tiny_tokens()
    source = MultiSiteSource(model, tokens[:8], batch_contexts=4, drop_first_position=True, device="cpu")
    assert source.reader == "fused" and len(source) == 2
    batch = next(iter(source))
    assert batch.x_in.shape == (4 * (N_CTX - 1), N_LAYERS, D_MODEL) == batch.x_tgt.shape
    _, cache = model.run_with_cache(torch.from_numpy(tokens[:4]).long())
    for layer in range(N_LAYERS):
        assert torch.allclose(batch.x_in[:, layer], cache[f"blocks.{layer}.ln2.hook_normalized"][:, 1:].reshape(-1, D_MODEL), atol=1e-5)
        assert torch.allclose(batch.x_tgt[:, layer], cache[f"blocks.{layer}.hook_mlp_out"][:, 1:].reshape(-1, D_MODEL), atol=1e-5)


def test_the_evaluation_pools_error_and_variance_over_the_whole_set_layer_by_layer():
    model, rows = unsettled(tiny_model()), tiny_tokens(16, seed=5)
    torch.manual_seed(0)
    from lsae.config import CLTSection
    from lsae.trainables.clt import CrossLayerTranscoder
    section = {"kind": "clt", "n_latents": 16, "cross_layer": True, "bias": False,
               "activation": {"kind": "cross_layer_topk", "k": 6, "warmup_from": None, "warmup_steps": 0},
               "normalise": {"kind": "mean_norm_sqrt_d", "batches": 1}, "aux": None, "tanh_scale": None, "dead_tokens": 1000}
    clt = CrossLayerTranscoder(CLTSection.model_validate(section), n_layers=N_LAYERS, d_in=D_MODEL, d_out=D_MODEL)
    source = MultiSiteSource(model, rows, batch_contexts=8, drop_first_position=True, device="cpu")
    batches = list(source)
    clt.fit_scales(batches[:1])
    result = evaluate_clt(model, clt, rows, batch_contexts=8, drop_first_position=True, device="cpu")
    y = torch.cat([b.x_tgt for b in batches])
    y_hat = torch.cat([clt.reconstruct(b.x_in)[0] for b in batches])
    by_hand = [((y[:, l] - y_hat[:, l]).pow(2).sum() / (y[:, l] - y[:, l].mean(0)).pow(2).sum()).item() for l in range(N_LAYERS)]
    assert result["fvu_per_layer"] == pytest.approx(by_hand, rel=1e-4)
    assert result["fvu"] == pytest.approx(sum(by_hand) / N_LAYERS, rel=1e-4)
    assert result["l0"] == pytest.approx(6.0) and sum(result["l0_per_layer"]) == pytest.approx(6.0)
    assert 0.0 <= result["dead_frac"] <= 1.0 and result["tokens"] == 16 * (N_CTX - 1)


def clt_cfg(tmp_path, name="unit-clt", activation=None, terms=None, aux=None, steps_contexts=320, lr=3e-3) -> RunConfig:
    rows = max(400, steps_contexts)
    save_token_file(tmp_path / "tokens.npy", tiny_tokens(rows + 24), source={})
    d = copy.deepcopy(BASE_CONFIG)
    d["run"].update({"name": name, "arm": "J", "out_dir": str(tmp_path / "runs")})
    d["site"] = None
    d["data"].update({"token_file": str(tmp_path / "tokens.npy"), "train": [0, rows], "val": [rows, rows + 8],
                      "test": [rows + 8, rows + 24], "batch_contexts": 8})
    d["trainable"] = {"kind": "clt", "n_latents": 32, "cross_layer": True, "bias": False,
                      "activation": activation or {"kind": "jumprelu", "bandwidth": 1.0, "initial_threshold": 0.03},
                      "normalise": {"kind": "mean_norm_sqrt_d", "batches": 2}, "aux": aux, "tanh_scale": None,
                      "dead_tokens": 100000}
    d["objective"] = {"terms": terms or []}
    d["optim"].update({"lr": lr, "train_contexts": steps_contexts, "warmup_steps": 5, "max_grad_norm": None})
    d["log"]["every_steps"] = 1
    d["eval"] = {"split": "test", "contexts": 16, "batch_contexts": 8, "spliced_loss": False}
    return RunConfig.model_validate(d)


def test_a_transcoder_run_trains_and_is_scored(tmp_path):
    cfg = clt_cfg(tmp_path, activation={"kind": "cross_layer_topk", "k": 8, "warmup_from": 16, "warmup_steps": 20},
                  aux={"kind": "auxk", "k": 8, "coefficient": 1 / 32, "dead_tokens": 100000})
    final = execute(cfg, model=unsettled(tiny_model()))
    rows = [json.loads(line) for line in (tmp_path / "runs" / "unit-clt" / "metrics.jsonl").read_text().splitlines()]
    assert final["steps"] == len(rows) == 40
    assert rows[0]["l0"] == pytest.approx(16.0) and rows[-1]["l0"] == pytest.approx(8.0)       # the budget came down
    assert rows[-1]["fvu"] < rows[0]["fvu"]
    assert final["eval"]["l0"] == pytest.approx(8.0) and len(final["eval"]["fvu_per_layer"]) == N_LAYERS
    assert final["activation_reader"] == "fused"


def test_a_multiplier_on_the_total_brings_a_jumprelu_transcoder_to_its_budget(tmp_path):
    terms = [{"count": "l0", "target": 6.0, "sense": "upper", "penalty": {"kind": "hinge", "rho": 0.0},
              "controller": {"kind": "pi", "step_size": 0.05, "proportional_gain": 0.5, "initial": 0.0},
              "target_warmup": {"start": 24.0, "steps": 100}}]
    # Adam moves a threshold by about the learning rate per step, so the rate bounds how fast sparsity can come
    cfg = clt_cfg(tmp_path, terms=terms, steps_contexts=2400, lr=1e-2)
    final = execute(cfg, model=unsettled(tiny_model()))
    rows = [json.loads(line) for line in (tmp_path / "runs" / "unit-clt" / "metrics.jsonl").read_text().splitlines()]
    assert rows[0]["l0"] > 20                                                    # starts dense: half of 64 latents
    tail = sum(r["l0"] for r in rows[-50:]) / 50
    assert tail == pytest.approx(6.0, rel=0.1)
    assert rows[0]["l0/target"] == pytest.approx(24.0, rel=0.05) and rows[-1]["l0/target"] == 6.0
    assert final["objective"]["l0"]["target"] == 6.0


def test_a_saved_transcoder_run_can_be_scored_again(tmp_path):
    cfg = clt_cfg(tmp_path, activation={"kind": "layer_topk", "k": 3, "warmup_from": None, "warmup_steps": 0})
    model = unsettled(tiny_model())
    final = execute(cfg, model=model)
    again = evaluate_run(tmp_path / "runs" / "unit-clt", model=model)
    assert again["fvu"] == pytest.approx(final["eval"]["fvu"], rel=1e-6) and again["l0_per_layer"] == [3.0, 3.0]
