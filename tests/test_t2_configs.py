"""T2's per-layer runs as configs, and the table the allocation is computed from."""

import json

import pytest

from lsae.config import RunConfig
from lsae.experiments import t1, t2
from test_t1_configs import differing


def test_the_grid_is_five_layers_by_five_budgets_less_what_t1_already_runs():
    configs = t2.configs(methods=("TopK",))
    names = [c["run"]["name"] for c in configs]
    assert len(names) == len(set(names)) == 23           # 25, minus layer 8 at k = 16 and 64
    assert "t2-TopK-l2-k16-s42" in names and "t2-TopK-l10-k256-s42" in names
    assert "t2-TopK-l8-k32-s42" in names and "t2-TopK-l8-k16-s42" not in names
    for c in configs:
        cfg = RunConfig.model_validate(c)
        assert cfg.run.test == "t2" and cfg.n_steps == 37500


@pytest.mark.parametrize("method", ["TopK", "A"])
def test_a_t2_run_is_the_t1_arm_at_another_layer_and_nothing_else(method):
    c = t2.config(method, layer=4, k=64)
    changed = differing(t1.config(method, k=64, seed=42), c)
    assert changed == {"run.name", "run.test", "run.arm", "site.input", "site.target"}
    assert c["site"] == {"input": "blocks.4.hook_resid_pre", "target": "blocks.4.hook_resid_pre"}


def test_budgets_t1_does_not_use_follow_the_same_recipe():
    cfg = RunConfig.model_validate(t2.config("A", layer=2, k=256))
    assert cfg.trainable.calibration.target_l0 == 256.0 and cfg.objective.terms[0].target == 256.0
    cfg = RunConfig.model_validate(t2.config("TopK", layer=10, k=128))
    assert cfg.trainable.activation.k == 128 and cfg.objective.terms == []


def write(root, name, l0, ev):
    (root / name).mkdir(parents=True)
    (root / name / "final.json").write_text(json.dumps({"run": name, "eval": {"l0": l0, "explained_variance": ev}}))


def test_points_come_from_the_t2_runs_and_t1s_layer_8_runs_of_the_same_seed(tmp_path):
    write(tmp_path, "t2-TopK-l2-k16-s42", 16.0, 0.95)
    write(tmp_path, "t2-TopK-l8-k32-s42", 32.0, 0.80)
    write(tmp_path, "t1-TopK-k16-s42", 16.0, 0.70)      # layer 8 at k = 16 is T1's run
    write(tmp_path, "t1-TopK-k16-s0", 16.0, 0.71)       # another seed: not part of the curve
    write(tmp_path, "t1-A-k16-s42", 15.8, 0.72)
    write(tmp_path, "t1-C-x1-k16-s42", 16.3, 0.69)      # not a method T2 runs
    points = t2.points(tmp_path)
    assert all("ce_delta" in p for p in points)             # the spliced-loss increase rides along when a run has it
    assert sorted((p["method"], p["layer"], p["l0"], p["explained_variance"]) for p in points) == [
        ("A", 8, 15.8, 0.72), ("TopK", 2, 16.0, 0.95), ("TopK", 8, 16.0, 0.70), ("TopK", 8, 32.0, 0.80)]
