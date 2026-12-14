"""Run one config from start to finish: ``python -m lsae.run configs/<test>/<run>.yaml``.

Everything that defines the run is in the YAML file. The only command-line switch,
``--force``, replaces an existing finished run of the same name.
"""

import os
import argparse
import json
from pathlib import Path

import torch
import yaml

from lsae.build import build_trainable
from lsae.config import TOY_MODEL, RunConfig, load_config
from lsae.data.tokens import TokenStore
from lsae.evaluation.clt import evaluate_clt
from lsae.evaluation.mask import evaluate_layers, evaluate_mask
from lsae.evaluation.metrics import evaluate, solve_gate_scale
from lsae.evaluation.toy import evaluate_toy
from lsae.toy import ToyModel
from lsae.training.loop import checkpoint, train
from lsae.training.runlog import RunDir, environment


def load_model(name: str, device: str, dtype: str | None = None):
    if name == TOY_MODEL:
        return ToyModel()
    from transformer_lens import HookedTransformer

    dtype = dtype or os.environ.get("LSAE_MODEL_DTYPE")      # e.g. bfloat16: the frozen model in half precision, for the largest models
    if dtype:
        import torch

        model = HookedTransformer.from_pretrained_no_processing(name, device=device, dtype=getattr(torch, dtype))
    else:
        model = HookedTransformer.from_pretrained(name, device=device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def _token_store(cfg: RunConfig) -> tuple[TokenStore, str]:
    """The token file and its hash; an error if the config names another file's hash."""
    store = TokenStore(cfg.data.token_file)
    digest = store.sha256()
    if cfg.data.token_sha256 is not None and digest != cfg.data.token_sha256:
        raise ValueError(f"{cfg.data.token_file} has sha256 {digest}; the config expects {cfg.data.token_sha256}")
    return store, digest


def _layerwise(cfg: RunConfig) -> bool:
    """A neuron mask trained on reconstruction alone, each layer by itself (``loss: fvu``)."""
    return cfg.trainable.kind == "neuron_mask" and cfg.trainable.loss == "fvu"


def _evaluate(cfg: RunConfig, model, trainable, store: TokenStore | None, spliced_loss: bool | None = None) -> dict:
    if cfg.is_toy:
        return evaluate_toy(model, trainable)
    spliced_loss = cfg.eval.spliced_loss if spliced_loss is None else spliced_loss
    rows = store.rows(getattr(cfg.data, cfg.eval.split))[:cfg.eval.contexts]
    if _layerwise(cfg):  # each of its layers by itself, on unmodified inputs
        return evaluate_layers(model, trainable, rows, cfg.eval.batch_contexts, cfg.data.drop_first_position, cfg.run.device)
    if cfg.trainable.kind == "neuron_mask":
        return evaluate_mask(model, trainable, rows, cfg.eval.batch_contexts, cfg.data.drop_first_position,
                             cfg.run.device)
    if cfg.trainable.kind == "clt":
        return evaluate_clt(model, trainable, rows, cfg.eval.batch_contexts, cfg.data.drop_first_position,
                            cfg.run.device, spliced_loss=spliced_loss)
    return evaluate(model, trainable, rows, cfg.site, cfg.eval.batch_contexts,
                    cfg.data.drop_first_position, spliced_loss, cfg.run.device)


def _evaluate_matched(cfg: RunConfig, model, trainable, store: TokenStore | None) -> dict | None:
    """The evaluation again with the gate's scale solved so that the count is the budget; None when not asked for."""
    matched = None if cfg.is_toy else cfg.eval.matched
    if matched is None:
        return None
    if _layerwise(cfg):
        # every layer at its own budget (``target_l0`` is not read: a layer's budget is its k, or its share of the
        # mask's), each layer's scale solved on the first ``contexts`` rows of ``split``
        rows = store.rows(getattr(cfg.data, cfg.eval.split))[:cfg.eval.contexts]
        solve_on = store.rows(getattr(cfg.data, matched.split))[:matched.contexts]
        scored = evaluate_layers(model, trainable, rows, cfg.eval.batch_contexts, cfg.data.drop_first_position,
                                 cfg.run.device, solve_on=solve_on, tolerance=matched.tolerance)
        return {**scored, "solved_on": {"split": matched.split, "contexts": matched.contexts}}
    if cfg.trainable.kind == "neuron_mask":
        from lsae.evaluation.mask import solve_layer_scales, solve_mask_scale

        rows = store.rows(getattr(cfg.data, matched.split))[:matched.contexts]
        first = 1 if cfg.data.drop_first_position else 0
        solved = solve_mask_scale(model, trainable, rows, cfg.eval.batch_contexts, first, matched.target_l0, matched.tolerance)
        if cfg.trainable.mask.kind == "band":
            # published baselines, 13 Dec: a band mask is scored with one scale a layer, every layer at its own
            # budget (the brief's rule for this arm); the common scale every other threshold arm is scored by is
            # kept beside it under ``common_scale``
            trainable.gate_scale = solved["gate_scale"]
            try:
                common = _evaluate(cfg, model, trainable, store)
            finally:
                trainable.gate_scale = 1.0
            common = {**common, "gate_scale": solved["gate_scale"],
                      "solved_on": {"split": matched.split, "contexts": matched.contexts, "active": solved["active"]}}
            budget = matched.target_l0 / trainable.n_layers
            layers = solve_layer_scales(model, trainable, rows, cfg.eval.batch_contexts, first, budget, matched.tolerance)
            trainable.layer_scale = torch.tensor(layers["layer_scales"], dtype=torch.float64)
            try:
                scored = _evaluate(cfg, model, trainable, store)
            finally:
                trainable.layer_scale = None
            return {**scored, "gate_scale": 1.0, "layer_scales": layers["layer_scales"], "common_scale": common,
                    "solved_on": {"split": matched.split, "contexts": matched.contexts, "active": layers["active"],
                                  "active_per_layer": layers["active_per_layer"], "each_layer_at": budget}}
        trainable.gate_scale = solved["gate_scale"]
        try:
            scored = _evaluate(cfg, model, trainable, store)
        finally:
            trainable.gate_scale = 1.0
        return {**scored, "gate_scale": solved["gate_scale"],
                "solved_on": {"split": matched.split, "contexts": matched.contexts, "active": solved["active"]}}
    import numpy as np

    from lsae.data.activations import read_site

    first = 1 if cfg.data.drop_first_position else 0
    rows = store.rows(getattr(cfg.data, matched.split))[:matched.contexts]
    batches = []
    for start in range(0, rows.shape[0] - cfg.eval.batch_contexts + 1, cfg.eval.batch_contexts):
        tokens = torch.from_numpy(np.array(rows[start:start + cfg.eval.batch_contexts], dtype=np.int64)).to(cfg.run.device)
        x_in, _ = read_site(model, cfg.site, tokens)
        batches.append(x_in[:, first:].reshape(-1, x_in.shape[-1]))
    solved = solve_gate_scale(trainable, batches, matched.target_l0, matched.tolerance)
    del batches
    trainable.gate_scale = solved["gate_scale"]
    try:
        scored = _evaluate(cfg, model, trainable, store)
    finally:
        trainable.gate_scale = 1.0
    return {**scored, "gate_scale": solved["gate_scale"],
            "solved_on": {"split": matched.split, "contexts": matched.contexts, "l0": solved["l0"]}}


def _validation_at_k(cfg: RunConfig, model, trainable, store: TokenStore, matched: dict | None) -> dict:
    """What the improvement loop chooses on: KL at exactly K on validation rows the scale was not solved on (the
    scale is the matched scoring's, solved on the first validation rows)."""
    rows = store.rows(cfg.log.probe.final_rows)
    trainable.gate_scale = 1.0 if matched is None else matched["gate_scale"]
    if matched is not None and "layer_scales" in matched:      # a band mask: one scale a layer
        trainable.layer_scale = torch.tensor(matched["layer_scales"], dtype=torch.float64)
    try:
        scored = evaluate_mask(model, trainable, rows, cfg.eval.batch_contexts, cfg.data.drop_first_position, cfg.run.device)
    finally:
        trainable.gate_scale = 1.0
        trainable.layer_scale = None
    return {"rows": list(cfg.log.probe.final_rows), "gate_scale": 1.0 if matched is None else matched["gate_scale"],
            **{key: scored[key] for key in ("tokens", "kl", "ce_delta", "active", "active_per_layer", "active_sd_over_tokens")}}


def execute(cfg: RunConfig, model=None, force: bool = False) -> dict:
    store, digest = (None, None) if cfg.is_toy else _token_store(cfg)
    run = RunDir(cfg.run.out_dir, cfg.run.name, force=force)
    run.write_config(cfg)
    model = model if model is not None else load_model(cfg.model.name, cfg.run.device, cfg.model.dtype)

    val_tokens = None
    if cfg.log.validate_at:
        n = cfg.eval.matched.contexts if cfg.eval.matched is not None else cfg.eval.contexts
        val_tokens = store.rows(cfg.data.val)[:n]
    probe = None if cfg.is_toy else cfg.log.probe
    trainable, objective, summary = train(cfg, model, None if cfg.is_toy else store.train_rows(cfg.data), run, val_tokens,
                                          probe_tokens=None if probe is None else store.rows(probe.rows))
    run.save_checkpoint(checkpoint(cfg, trainable, objective))
    final = {
        "run": cfg.run.name,
        "test": cfg.run.test,
        "arm": cfg.run.arm,
        "seed": cfg.run.seed,
        **summary,
        "data": {"kind": "toy"} if cfg.is_toy else {"token_file": cfg.data.token_file, "token_sha256": digest},
        "eval_split": None if cfg.is_toy else cfg.eval.split,
        "eval": _evaluate(cfg, model, trainable, store),
        "environment": environment(cfg.run.device),
    }
    if getattr(trainable, "greedy_history", None):
        final["greedy"] = {"allocation": trainable.greedy_k.tolist(), "history": trainable.greedy_history}
    if getattr(trainable, "band_check", None):   # what a band mask's fitted bands keep on their calibration tokens
        final["band_calibration"] = trainable.band_check
    matched = _evaluate_matched(cfg, model, trainable, store)
    if matched is not None:
        final["eval_matched"] = matched
    if probe is not None and probe.final_rows is not None:
        final["validation_at_k"] = _validation_at_k(cfg, model, trainable, store, matched)
    if cfg.trainable.kind == "neuron_mask" and int(trainable.threshold_count) > 0:
        # the thresholds' average over the last steps, scored like the last values beside it
        trainable.use_averaged = True
        try:
            averaged = matched if matched is None else _evaluate_matched(cfg, model, trainable, store)
            averaged = averaged if averaged is not None else _evaluate(cfg, model, trainable, store)
        finally:
            trainable.use_averaged = False
        final["eval_averaged"] = {**averaged, "steps_averaged": int(trainable.threshold_count)}
    if getattr(trainable, "log_gate_count", None) is not None and int(trainable.log_gate_count) > 0:
        # the gate ships a mean of its threshold; the last value's count and error are recorded beside it
        trainable.use_last_value = True
        try:
            last = _evaluate(cfg, model, trainable, store, spliced_loss=False)
        finally:
            trainable.use_last_value = False
        quality = "explained_variance" if "explained_variance" in last else "fvu"
        final["eval_last_value"] = {"l0": last["l0"], quality: last[quality]}
    run.write_final(final)
    return final


def load_run(run_dir: str | Path, model=None):
    """A finished run's config, its token file, the model and the trained object from its checkpoint."""
    run_dir = Path(run_dir)
    cfg = RunConfig.model_validate(yaml.safe_load((run_dir / "config.yaml").read_text()))
    store = None if cfg.is_toy else _token_store(cfg)[0]
    model = model if model is not None else load_model(cfg.model.name, cfg.run.device, cfg.model.dtype)
    state = torch.load(run_dir / "checkpoint.pt", map_location=cfg.run.device, weights_only=True)
    trainable = build_trainable(cfg, model).to(cfg.run.device)
    trainable.load_state_dict(state["trainable"])
    return cfg, store, model, trainable


def evaluate_run(run_dir: str | Path, model=None) -> dict:
    """Score a finished run's checkpoint again with the evaluation settings in its config."""
    cfg, store, model, trainable = load_run(run_dir, model)
    return _evaluate(cfg, model, trainable, store)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--force", action="store_true", help="replace a finished run of the same name")
    args = parser.parse_args()
    final = execute(load_config(args.config), force=args.force)
    print(json.dumps({key: final[key] for key in ("run", "steps", "tokens", "train_seconds")}))
    print(json.dumps({key: value for key, value in final["eval"].items() if key != "frequency_histogram"}))
    print(json.dumps(final["objective"]))


if __name__ == "__main__":
    main()
