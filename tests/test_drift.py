"""The drift diagnosis (plans/archive/2026-11-20-debug-high-percentage-activations): measurements on a mask's snapshots,
checked on the tiny model."""
import numpy as np
import pytest
import torch

from lsae.build import build_objective
from lsae.config import ObjectiveSection
from lsae.experiments import drift

from helpers import tiny_model, tiny_tokens, unsettled
from test_mask import thresholds

ROWS = tiny_tokens(32, seed=7)
SOLVE, SCORE = ROWS[:16], ROWS[16:]


def drifted(model, seed=3, spread=0.6):
    """A prepared mask and a copy of its start thresholds, then the thresholds moved at random (a stand-in for drift)."""
    m = thresholds(model)
    start = m.threshold.detach().clone()
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        m.threshold.mul_(torch.exp(spread * torch.randn(m.threshold.shape, generator=g)))
    return m, start


def test_matched_holds_the_count_at_k_and_puts_the_scale_back():
    model = unsettled(tiny_model())
    m, _ = drifted(model)
    r = drift.matched(model, m, SOLVE, SCORE, 8, 1, 16.0)
    assert r["active"] == pytest.approx(16.0, rel=0.1) and r["kl"] > 0 and m.gate_scale == 1.0
    assert len(r["active_per_layer"]) == 2


def test_units_reports_each_layer_and_a_wider_kernel_holds_more_tokens_in_its_band():
    model = unsettled(tiny_model())
    narrow = drift.units(model, thresholds(model, bandwidth=0.1), ROWS, 8, 1, lr=0.1)
    wide = drift.units(model, thresholds(model, bandwidth=0.8), ROWS, 8, 1, lr=0.1)
    assert [r["layer"] for r in narrow] == [0, 1]
    assert all(w["band_share"] > n["band_share"] for n, w in zip(narrow, wide))
    assert all(0 < r["kept_share"] < 1 for r in narrow)
    assert narrow[0]["step_over_theta"] == pytest.approx(0.1 / narrow[0]["theta_median"])


def test_direction_finds_the_estimator_agreeing_with_the_real_effect_more_often_than_chance():
    model = unsettled(tiny_model())
    m, _ = drifted(model, spread=0.2)
    r = drift.direction(model, m, ROWS, 8, 1, n_neurons=40, delta=0.1, seed=0)
    assert r["neurons"] == 40 and r["moved"] > 10
    assert r["sign_agreement"] > 0.6
    assert m.threshold.grad is None


def test_direction_leaves_the_thresholds_as_they_were():
    model = unsettled(tiny_model())
    m, _ = drifted(model)
    before = m.threshold.detach().clone()
    drift.direction(model, m, ROWS, 8, 1, n_neurons=10, delta=0.1)
    assert torch.equal(before, m.threshold.detach())


def test_consistency_is_high_when_every_batch_is_the_same_and_lower_when_they_differ():
    model = unsettled(tiny_model())
    m, _ = drifted(model)
    same = drift.consistency(model, m, np.concatenate([ROWS[:8]] * 4), 8)
    varied = drift.consistency(model, m, ROWS, 8)
    assert same["batches"] == varied["batches"] == 4
    assert same["kl"]["median_ratio"] > 100 > varied["kl"]["median_ratio"]   # identical batches: no spread at all
    objective = build_objective(ObjectiveSection.model_validate({"terms": [
        {"count": "active", "target": 4.0, "sense": "upper", "penalty": {"kind": "hinge", "rho": 0.0},
         "controller": {"kind": "fixed", "value": 5.0}}]}))
    with_penalty = drift.consistency(model, m, ROWS, 8, objective)
    assert set(with_penalty) == {"batches", "kl", "total"}
    assert with_penalty["total"]["median_ratio"] != with_penalty["kl"]["median_ratio"]


def test_putting_every_layer_back_recovers_the_start_and_one_layer_recovers_part_of_it():
    model = unsettled(tiny_model())
    m, start = drifted(model, spread=1.0)
    before = m.threshold.detach().clone()
    r = drift.layer_damage(model, m, start, SOLVE, SCORE, 8, 1, 16.0)
    assert [row["layer"] for row in r["layers"]] == [0, 1]
    assert r["start_kl"] != r["drifted_kl"]
    assert torch.equal(before, m.threshold.detach())
    # the tiny model has two layers: putting back layer 1 as well as layer 0 is the start itself
    assert all(row["recovered"] == pytest.approx(r["drifted_kl"] - row["kl"]) for row in r["layers"])


def test_per_layer_counts_are_hit_layer_by_layer():
    model = unsettled(tiny_model())
    m, _ = drifted(model)
    counts = drift.solve_layer_counts(model, m, SOLVE, 8, 1, [4.0, 12.0])
    assert counts == pytest.approx([4.0, 12.0], rel=0.05)


def test_budgets_or_choice_swaps_per_layer_counts_and_keeps_the_total():
    model = unsettled(tiny_model())
    m, start = drifted(model, spread=1.0)
    before = m.threshold.detach().clone()
    r = drift.budgets_or_choice(model, m, start, SOLVE, SCORE, 8, 1, 16.0)
    assert set(r) >= {"drifted", "start", "start_choice_drifted_budgets", "drifted_choice_start_budgets"}
    for key in ("start_choice_drifted_budgets", "drifted_choice_start_budgets"):
        assert r[key]["active"] == pytest.approx(16.0, rel=0.15)
    assert torch.equal(before, m.threshold.detach())


def test_starvation_reports_the_spread_of_counts_over_tokens_at_k():
    model = unsettled(tiny_model())
    m, _ = drifted(model)
    with torch.no_grad():
        m.threshold.mul_(2.0)   # far fewer kept at the training gate: only the matched gate brings it back to K
    r = drift.starvation(model, m, SOLVE, SCORE, 8, 1, 16.0)
    q = r["count_over_k"]
    assert q[0.01] <= q[0.1] <= q[0.5] <= q[0.9] <= q[0.99]
    assert q[0.5] == pytest.approx(1.0, rel=0.3)
    assert -1 <= r["rank_correlation_count_kl"] <= 1 and m.gate_scale == 1.0


# ---------------------------------------------------------------------------------------------- one run's diagnosis

TINY = {"solve": 8, "score": 16, "damage": 16, "direction": 16, "consistency": 32, "units": 16}


def snapshot_run(tmp_path, name="snap"):
    import sys
    from lsae.config import RunConfig
    from lsae.run import execute
    from test_mask_run import mask_cfg
    d = mask_cfg(tmp_path, name=name, contexts=2200).to_dict()
    d["data"].update({"train": [0, 2000], "val": [2000, 2150], "test": [2150, 2200]})
    d["log"]["snapshot_at"] = [0.0, 0.25, 0.5, 0.75, 1.0]
    model = unsettled(tiny_model())
    execute(RunConfig.model_validate(d), model=model)
    return tmp_path / "runs" / name, model


def test_a_diagnosis_scores_every_snapshot_at_k_and_measures_start_worst_and_end(tmp_path):
    run, model = snapshot_run(tmp_path)
    r = drift.diagnose(run, model, sizes=TINY, neurons=8, delta=0.1)
    steps = [p["step"] for p in r["trajectory"]]
    assert steps == [0, 50, 100, 150, 200]
    assert all(p["active"] == pytest.approx(8.0, rel=0.1) for p in r["trajectory"])
    worst = max((p for p in r["trajectory"] if p["step"] > 10), key=lambda p: p["kl"])   # after the 10 warm-up steps
    assert r["points"] == {"start": 0, "mid": worst["step"], "end": 200}
    for point in ("start", "mid", "end"):
        assert set(r["measured"][point]) >= {"units", "direction", "consistency", "starvation"}
    assert set(r["measured"]["mid"]) >= {"layer_damage", "budgets_or_choice"}
    assert r["measured"]["mid"]["consistency"]["total"]["neurons"] > 0


def test_a_healthy_run_is_measured_where_the_drifting_run_was_worst(tmp_path):
    run, model = snapshot_run(tmp_path)
    r = drift.diagnose(run, model, sizes=TINY, neurons=4, delta=0.1, mid_fraction=0.74)
    assert r["points"]["mid"] == 150


def test_a_curve_only_diagnosis_scores_the_snapshots_and_measures_nothing(tmp_path):
    run, model = snapshot_run(tmp_path)
    r = drift.diagnose(run, model, sizes=TINY, curve_only=True)
    assert len(r["trajectory"]) == 5 and "measured" not in r


def test_the_script_measures_later_runs_where_the_first_was_worst_and_writes_a_top_k_curve(tmp_path, monkeypatch):
    import importlib.util
    import json
    import shutil
    import sys
    from pathlib import Path
    target, model = snapshot_run(tmp_path / "a", name="target")
    other, _ = snapshot_run(tmp_path / "b", name="other")
    curve = tmp_path / "curve"
    shutil.copytree(other, curve)
    shutil.rmtree(curve / "snapshots")
    final = json.loads((curve / "final.json").read_text())
    final["validation"] = [{"step": 1, "kl": 0.5, "active": 8.0}]
    (curve / "final.json").write_text(json.dumps(final))
    spec = importlib.util.spec_from_file_location("drift_diagnose", Path(__file__).parents[1] / "scripts" / "drift_diagnose.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    monkeypatch.setattr(script, "load_model", lambda name, device: model)
    monkeypatch.setattr(drift, "SIZES", TINY)
    monkeypatch.setattr(sys, "argv", ["drift_diagnose.py", str(target), str(other), str(curve), "--first-is-target", "--neurons", "4"])
    script.main()
    t, o, c = (json.loads((p / "diagnosis.json").read_text()) for p in (target, other, curve))
    assert o["points"]["mid"] == min((p["step"] for p in o["trajectory"]), key=lambda s: abs(s / 200 - t["points"]["mid"] / 200))
    assert c["trajectory"] == [{"step": 1, "kl": 0.5, "active": 8.0}]


def test_validation_at_k_solves_on_the_first_rows_scores_the_rest_and_leaves_the_final_alone(tmp_path):
    import json
    run, model = snapshot_run(tmp_path)
    before = (run / "final.json").read_text()
    out = drift.validation_at_k(run, model, solve_contexts=40, contexts=100)
    assert out["active"] == pytest.approx(8.0, rel=0.1) and out["solved_on"] == [0, 40] and out["scored"] == [40, 140]
    assert json.loads((run / "validation_matched.json").read_text()) == out
    assert (run / "final.json").read_text() == before   # fetching back a finished run must find it unchanged
    drift.merge_validation(run)
    assert json.loads((run / "final.json").read_text())["validation_matched"] == out


# ---------------------------------------------------------------------------------------------- one-run plan, wave 1

def _objective(value=0.5, target=16.0):
    return build_objective(ObjectiveSection.model_validate({"terms": [
        {"count": "active", "target": target, "sense": "upper", "penalty": {"kind": "hinge", "rho": 0.0},
         "controller": {"kind": "fixed", "value": value}}]}))


def test_the_one_step_test_tries_each_rate_on_each_batch_and_puts_the_thresholds_back():
    model = unsettled(tiny_model())
    m, _ = drifted(model, spread=0.3)
    before = m.threshold.detach().clone()
    train = tiny_tokens(8 * 20, seed=11)
    r = drift.one_step(model, m, _objective(), train, SOLVE, SCORE, 8, 1, 16.0, rates=(0.0, 0.01, 0.3),
                       warm=4, batches=3, averaged=3, raw_moves=(0.001, 0.01), gap=1, groups=2)
    assert torch.equal(before, m.threshold.detach()) and m.threshold.grad is None and m.gate_scale == 1.0
    a = {row["rate"]: row for row in r["real"]}
    assert set(a) == {0.0, 0.01, 0.3} and all(len(row["changes"]) == 3 for row in a.values())
    assert a[0.0]["mean"] == 0.0 and a[0.0]["flipped_share"] == 0.0                     # no step, no change
    assert a[0.3]["flipped_share"] > a[0.01]["flipped_share"] > 0                        # a larger step flips more
    b = {row["rate"]: row for row in r["averaged"]}
    assert all(len(row["changes"]) == 2 for row in b.values()) and b[0.0]["mean"] == 0.0 and "standard_error" in b[0.3]
    c = {row["move"]: row for row in r["raw"]}
    assert set(c) == {0.001, 0.01} and all(len(row["changes"]) == 2 for row in c.values())
    assert all(x <= 0.001 + 1e-9 for x in c[0.001]["median_move"])                       # the largest move is the named one
    assert r["base_kl"] > 0 and r["counts"] == {"warm": 4, "batches": 3, "averaged": 3, "gap": 1, "groups": 2}
    assert 0 <= r["hinge_on_share"] <= 1


def test_the_one_step_test_refuses_too_few_training_batches():
    model = unsettled(tiny_model())
    m, _ = drifted(model)
    with pytest.raises(ValueError):
        drift.one_step(model, m, _objective(), tiny_tokens(8 * 5, seed=11), SOLVE, SCORE, 8, 1, 16.0, warm=4, batches=3, averaged=3, gap=1, groups=2)


def test_which_tokens_gives_the_worst_hundredths_share_of_the_kl_and_the_kl_at_each_position():
    model = unsettled(tiny_model())
    m, _ = drifted(model)
    r = drift.which_tokens(model, m, SOLVE, SCORE, 8, 1, 16.0)
    assert 0.01 <= r["worst_1pct_share"] <= 1.0 and r["worst_10pct_share"] >= r["worst_1pct_share"]
    assert len(r["kl_by_position"]) == SCORE.shape[1] - 1 and r["kl"] == pytest.approx(sum(r["kl_by_position"]) / len(r["kl_by_position"]), rel=1e-4)


def test_the_average_of_two_masks_is_scored_as_one_mask_beside_each_of_them(tmp_path):
    run, model = snapshot_run(tmp_path)
    r = drift.averaged_snapshots(run, model, steps=(50, 100, 150), sizes=TINY)
    assert [p["step"] for p in r["snapshots"]] == [50, 100, 150] and r["averaged"]["kl"] > 0
    assert r["averaged"]["active"] == pytest.approx(8.0, rel=0.1)


def test_an_instrumented_mask_counts_reversals_and_the_distance_its_thresholds_travel(tmp_path):
    from lsae.config import RunConfig
    from lsae.run import execute
    from test_mask_run import mask_cfg
    d = mask_cfg(tmp_path, name="inst").to_dict()
    d["trainable"]["instrument"] = True
    d["log"]["snapshot_at"] = [0.0, 1.0]
    execute(RunConfig.model_validate(d), model=unsettled(tiny_model()))
    first, last = (torch.load(tmp_path / "runs" / "inst" / "snapshots" / f"step-{s:06d}.pt", weights_only=True) for s in (0, 200))
    path, rev = last["trainable"]["path_length"], last["trainable"]["reversals"]
    assert float(path.min()) >= 0 and float(path.sum()) > 0 and float(rev.max()) <= 199 and float(rev.sum()) > 0
    net = (last["trainable"]["threshold"] - first["trainable"]["threshold"]).abs()
    assert bool((net <= path + 1e-5).all())                                              # net movement never exceeds the path
    r = drift.movement(first["trainable"], last["trainable"], steps=200)
    assert 0 <= r["median_reversal_rate"] <= 1 and 0 <= r["median_net_over_path"] <= 1


# ------------------------------------------------------------------ the kernel band, per threshold (25 Nov, item 5b)


def test_band_occupancy_counts_per_threshold_and_a_threshold_far_from_every_token_has_none():
    model = unsettled(tiny_model())
    m = thresholds(model, bandwidth=0.2)
    r = drift.band_occupancy(model, m, ROWS, 8, 1, step_tokens=8 * 11)
    by_layer = drift.units(model, m, ROWS, 8, 1, lr=0.1)
    assert r["thresholds"] == m.threshold.numel() and r["tokens"] == ROWS.shape[0] * 11
    assert r["mean_band_share"] == pytest.approx(sum(u["band_share"] for u in by_layer) / len(by_layer))
    assert r["share_none"] <= r["share_under_one_a_step"] <= r["share_under_ten_a_step"] <= 1
    with torch.no_grad():
        m.threshold[0, :8] = 1e6
    far = drift.band_occupancy(model, m, ROWS, 8, 1, step_tokens=8 * 11)
    assert far["share_none"] >= r["share_none"] + 8 / m.threshold.numel() - 1e-9
    assert far["share_under_one_a_step_by_layer"][0] >= 8 / m.n_neurons
    wide = drift.band_occupancy(model, thresholds(model, bandwidth=0.8), ROWS, 8, 1, step_tokens=8 * 11)
    assert wide["median_a_step"] > r["median_a_step"]
