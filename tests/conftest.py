"""Shared fixtures: a complete run config as a plain dict, small enough for CPU tests."""

import copy

import pytest


BASE_CONFIG = {
    "run": {"name": "unit-A-k4-s0", "test": "unit", "arm": "A", "seed": 0, "out_dir": "runs", "device": "cpu"},
    "model": {"name": "gpt2"},
    "site": {"input": "blocks.1.hook_resid_pre", "target": "blocks.1.hook_resid_pre"},
    "data": {
        "token_file": "data/tokens/unit.npy",
        "token_sha256": None,
        "train": [0, 64],
        "val": [64, 72],
        "test": [72, 88],
        "batch_contexts": 4,
        "drop_first_position": True,
        "order_seed": None,
    },
    "trainable": {
        "kind": "dictionary",
        "n_latents": 64,
        "activation": {"kind": "jumprelu", "bandwidth": 0.01, "initial_threshold": 0.001},
        "pre_bias": True,
        "tied_init": True,
        "normalise": {"kind": "unit_mean_sq", "batches": 2},
        "recon": {"space": "raw", "reduction": "mean"},
        "calibration": {"target_l0": 4.0, "batches": 1, "min_threshold": 1e-4},
        "aux": {"k": 8, "coefficient": 0.03125, "dead_tokens": 10_000_000},
    },
    "objective": {
        "terms": [
            {
                "count": "l0",
                "target": 4.0,
                "sense": "upper",
                "penalty": {"kind": "hinge", "rho": 0.001},
                "controller": {"kind": "dual_ascent", "step_size": 0.01, "cap": 5.0,
                               "ema_momentum": 0.99, "initial": 0.0},
            }
        ]
    },
    "optim": {
        "lr": 5e-4,
        "betas": [0.9, 0.999],
        "eps": 1e-8,
        "schedule": "cosine",
        "warmup_steps": 4,
        "min_lr_factor": 0.1,
        "max_grad_norm": 10.0,
        "train_contexts": 64,
    },
    "log": {"every_steps": 2, "checkpoint_every_steps": None},
    "eval": {"split": "test", "contexts": 16, "batch_contexts": 4, "spliced_loss": True},
}


@pytest.fixture
def config_dict():
    return copy.deepcopy(BASE_CONFIG)
