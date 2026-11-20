"""The drift check of 19 Nov (plan addendum): the learned mask on Qwen2.5-0.5B at 30%, seed 42, with a lower rate,
a narrower kernel or a short schedule; every other setting is the gate 1 run's."""
from lsae.config import RunConfig
from lsae.experiments import neurons

from test_screen import differing


def test_each_variant_changes_only_its_setting_and_its_name():
    base = neurons.config("M-dual", neurons.QWEN, 35016, 42)
    runs = {c["run"]["name"]: c for c in neurons.drift_configs()}
    assert set(runs) == {"nq-M-dual-lr0.01-K35016-s42", "nq-M-dual-lr0.03-K35016-s42",
                         "nq-M-dual-bw0.05-K35016-s42", "nq-M-dual-short-K35016-s42"}
    names = {"run.name", "run.arm"}
    assert differing(runs["nq-M-dual-lr0.01-K35016-s42"], base) == names | {"optim.lr"}
    assert runs["nq-M-dual-lr0.01-K35016-s42"]["optim"]["lr"] == 0.01
    assert runs["nq-M-dual-lr0.03-K35016-s42"]["optim"]["lr"] == 0.03
    assert differing(runs["nq-M-dual-bw0.05-K35016-s42"], base) == names | {"trainable.mask.bandwidth"}
    assert runs["nq-M-dual-bw0.05-K35016-s42"]["trainable"]["mask"]["bandwidth"] == 0.05
    short = runs["nq-M-dual-short-K35016-s42"]
    assert differing(short, base) == names | {"optim.train_contexts", "trainable.mask.average_from_step"}
    cfg = RunConfig.model_validate(short)
    assert cfg.n_steps == 500 and cfg.trainable.mask.average_from_step == 475
    assert all(RunConfig.model_validate(c).n_steps == 5000 for n, c in runs.items() if "short" not in n)


def test_the_base_is_the_gate_1_run_that_drifted():
    import yaml
    from pathlib import Path
    path = Path(__file__).parents[1] / "runs" / "nq-M-dual-K35016-s42" / "config.yaml"
    if not path.exists():
        import pytest
        pytest.skip("the gate 1 run is not on this machine")
    made = RunConfig.model_validate(neurons.config("M-dual", neurons.QWEN, 35016, 42)).to_dict()
    # defaults filled in, as the run recorded them; optim.repeat came later and its default is what the run did
    later = {"optim.repeat": False, "optim.accumulate": 1, "log.snapshot_at": []}   # added after the run, at their defaults
    assert differing(made, yaml.safe_load(path.read_text())) == set(later)
    assert all(made[k.split(".")[0]][k.split(".")[1]] == v for k, v in later.items())
