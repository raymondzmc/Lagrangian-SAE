"""The plan of 2026-11-17 (plans/2026-11-17-icml-neuron-basis.md): settings, budgets and the timing pilot."""

from lsae.config import RunConfig
from lsae.experiments import neurons, t3

from test_screen import differing


def test_the_larger_qwen_reads_the_smaller_ones_tokens_and_has_its_own_size():
    q = neurons.QWEN15
    assert (q.test, q.model, q.n_layers, q.n_neurons) == ("nq15", "Qwen/Qwen2.5-1.5B", 28, 8960)
    assert (q.token_file, q.token_sha256, q.train, q.val, q.test_rows) == (
        t3.QWEN.token_file, t3.QWEN.token_sha256, t3.QWEN.train, t3.QWEN.val, t3.QWEN.test_rows)
    assert q.budgets == (12544, 75264) and all(k % 28 == 0 for k in q.budgets)   # 5% and 30% of 250,880


def test_the_timing_pilot_is_a_tenth_of_one_threshold_run_at_eight_contexts_and_again_at_four():
    runs = {c["run"]["name"]: c for c in neurons.timing_configs()}
    assert set(runs) == {"nq15-M-timing-b8-K12544-s42", "nq15-M-timing-b4-K12544-s42"}
    for contexts, c in ((8, runs["nq15-M-timing-b8-K12544-s42"]), (4, runs["nq15-M-timing-b4-K12544-s42"])):
        cfg = RunConfig.model_validate(c)
        assert cfg.n_steps == 500 and c["data"]["batch_contexts"] == contexts and c["eval"]["batch_contexts"] == contexts
        assert c["eval"]["split"] == "val" and c["eval"]["contexts"] == 96
    full = t3.config("M-dual", 12544, 42, step_size=0.1, proportional_gain=1.0, lr=0.1, setting=neurons.QWEN15)
    assert differing(runs["nq15-M-timing-b8-K12544-s42"], full) == {"run.name", "run.arm", "optim.train_contexts", "eval.split", "eval.contexts"}
    # and the full run is T3's Qwen run on the larger model at its own budget
    small = t3.config("M-dual", 5832, 42, step_size=0.1, proportional_gain=1.0, lr=0.1, setting=t3.QWEN)
    assert differing(full, small) == {"run.name", "run.test", "model.name", "trainable.mask.initial_active", "objective.terms",
                                      "eval.contexts"}   # scored on all 2,000 test contexts, where T3 used 800
    assert full["eval"]["contexts"] == 2000
    assert full["objective"]["terms"][0]["target"] == 12544.0
