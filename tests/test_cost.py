"""GPU-hours of a test, projected from short timing runs."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from lsae.experiments import cost, t1

ROOT = Path(__file__).resolve().parents[1]
TOKENS_PER_STEP = 8 * 1023
DEAD_STEP = 10_000_000 // TOKENS_PER_STEP + 1  # first step at which a latent can count as dead


def log_rows(n_steps, early, late, every=20):
    """A run's log in which a step costs ``early`` seconds until latents can be dead, ``late`` after."""
    out, seconds = [], 0.0
    for step in range(n_steps):
        seconds += early if step < DEAD_STEP else late
        if step % every == 0 or step == n_steps - 1:
            out.append({"step": step, "tokens": (step + 1) * TOKENS_PER_STEP, "seconds": seconds, "dead_frac": 0.0})
    return out


def write_timing_run(root, arm, n_steps, early, late, fixed):
    config = next(c for c in t1.timing_configs() if c["run"]["arm"] == arm)
    run_dir = root / config["run"]["name"]
    run_dir.mkdir(parents=True)
    rows = log_rows(n_steps, early, late)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config))
    (run_dir / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (run_dir / "final.json").write_text(json.dumps({
        "run": config["run"]["name"], "arm": arm, "steps": n_steps, "train_seconds": rows[-1]["seconds"],
        "environment": {"device": "Test GPU"}}))
    return config["run"]["name"], rows[-1]["seconds"] + fixed


def test_a_timing_run_is_read_before_and_after_latents_can_count_as_dead(tmp_path):
    name, wall = write_timing_run(tmp_path, "A", 2500, early=0.10, late=0.14, fixed=90.0)
    timing = cost.read_timing(tmp_path / name, wall)
    assert timing.kind == "A" and timing.steps == 2500
    assert timing.early == pytest.approx(0.10) and timing.late == pytest.approx(0.14)
    assert timing.fixed_seconds == pytest.approx(90.0)


def test_a_timing_run_that_stops_before_that_point_has_no_late_rate(tmp_path):
    name, wall = write_timing_run(tmp_path, "C-x1", 400, early=0.10, late=0.99, fixed=90.0)
    timing = cost.read_timing(tmp_path / name, wall)
    assert timing.early == pytest.approx(0.10) and timing.late is None


def test_a_full_run_costs_the_fixed_part_plus_every_step_at_the_late_rate():
    timing = cost.Timing(kind="A", steps=2500, wall_seconds=400.0, train_seconds=310.0, early=0.10, late=0.14)
    assert cost.run_seconds(timing, steps=37500, aux_extra=0.0) == pytest.approx(90 + 37500 * 0.14)


def test_a_short_timing_run_borrows_the_auxiliary_cost_per_step_measured_elsewhere():
    timing = cost.Timing(kind="C-x1", steps=400, wall_seconds=130.0, train_seconds=40.0, early=0.10, late=None)
    assert cost.run_seconds(timing, steps=37500, aux_extra=0.04) == pytest.approx(90 + 37500 * 0.14)


def test_the_auxiliary_cost_is_the_largest_slowdown_seen_and_never_negative():
    a = cost.Timing("A", 2500, 400.0, 310.0, early=0.10, late=0.14)
    topk = cost.Timing("TopK", 2500, 400.0, 310.0, early=0.12, late=0.19)
    short = cost.Timing("C-x1", 400, 130.0, 40.0, early=0.10, late=None)
    assert cost.aux_extra([a, topk, short]) == pytest.approx(0.07)
    faster_later = cost.Timing("A", 2500, 400.0, 310.0, early=0.10, late=0.09)
    assert cost.aux_extra([faster_later, short]) == 0.0


def test_every_t1_arm_is_costed_with_the_timing_run_of_its_kind():
    kinds = {arm: cost.kind_of(arm) for arm in ("A", "A-rho0", "A-nocal", "B", "D-hi", "E", "E-pilot-kp10",
                                                "C-x0.5", "C-nocal", "TopK", "BatchTopK", "tc-A", "tc-C-x1", "tc-TopK")}
    assert kinds == {"A": "A", "A-rho0": "A", "A-nocal": "A", "B": "A", "D-hi": "A", "E": "A", "E-pilot-kp10": "A",
                     "C-x0.5": "C-x1", "C-nocal": "C-x1", "TopK": "TopK", "BatchTopK": "BatchTopK",
                     "tc-A": "tc-A", "tc-C-x1": "tc-A", "tc-TopK": "tc-TopK"}
    assert {cost.kind_of(c["run"]["arm"]) for c in t1.timing_configs()} == {c["run"]["arm"] for c in t1.timing_configs()}
    assert cost.kind_of("TopK-l2") == "TopK" and cost.kind_of("A-l10") == "A"   # T2: the same arm at another layer


def test_the_t1_plan_lists_every_run_with_its_length():
    plan = cost.t1_plan()
    assert len(plan) == len({run.name for run in plan}) == 108
    assert sum(run.steps == 37500 for run in plan) == 102   # 12 static arms, B, three D values and E: 6 runs each
    assert sum(run.steps == 5000 for run in plan) == 6      # the pilots that choose E's gain
    assert sum(run.arm.startswith("D-") for run in plan) == 18


def test_wall_clock_time_of_each_finished_run_comes_from_the_queue_log():
    log = ("2026-11-12T07:30:00Z start timing-A\n"
           "2026-11-12T07:36:40Z done timing-A\n"
           "2026-11-12T07:36:41Z start timing-TopK\n"
           "2026-11-12T07:37:10Z FAILED timing-TopK\n"
           "2026-11-12T07:37:10Z skip timing-C-x1\n"
           "2026-11-12T07:37:10Z queue finished\n")
    assert cost.wall_seconds(log) == {"timing-A": 400.0}


def test_estimate_gives_hours_per_arm_and_in_total():
    timings = {kind: cost.Timing(kind, 2500, 400.0, 310.0, early=0.08, late=0.096)
               for kind in ("A", "C-x1", "TopK", "BatchTopK", "tc-A", "tc-TopK")}
    rows, total_hours = cost.estimate(timings.values(), cost.t1_plan())
    full = (90 + 37500 * 0.096) / 3600
    pilot = (90 + 5000 * 0.096) / 3600
    by_arm = {row["arm"]: row for row in rows}
    assert by_arm["A"]["runs"] == 6 and by_arm["A"]["hours_each"] == pytest.approx(full)
    assert by_arm["E-pilot-kp1"]["runs"] == 2 and by_arm["E-pilot-kp1"]["hours_each"] == pytest.approx(pilot)
    assert total_hours == pytest.approx(102 * full + 6 * pilot)


def test_estimate_refuses_a_plan_whose_kind_was_not_timed():
    all_but_topk = [cost.Timing(kind, 2500, 400.0, 310.0, early=0.08, late=0.096)
                    for kind in ("A", "C-x1", "BatchTopK", "tc-A", "tc-TopK")]
    with pytest.raises(KeyError, match="arm TopK needs the timing run of kind TopK"):
        cost.estimate(all_but_topk, cost.t1_plan())


def test_the_script_prints_the_projection_from_a_runs_directory_and_a_queue_log(tmp_path):
    lines, clock = [], 0
    for arm, n_steps in (("A", 2500), ("TopK", 2500), ("C-x1", 400), ("BatchTopK", 400), ("tc-A", 400), ("tc-TopK", 400)):
        name, wall = write_timing_run(tmp_path / "runs", arm, n_steps, early=0.08, late=0.096, fixed=90.0)
        start = f"2026-11-12T08:{clock // 60:02d}:{clock % 60:02d}Z"
        clock += round(wall)
        lines += [f"{start} start {name}", f"2026-11-12T08:{clock // 60:02d}:{clock % 60:02d}Z done {name}"]
    (tmp_path / "queue.log").write_text("\n".join(lines) + "\n")
    result = subprocess.run([sys.executable, str(ROOT / "scripts" / "estimate_cost.py"), "t1", "--runs", str(tmp_path / "runs"),
                             "--queue-log", str(tmp_path / "queue.log"), "--price", "0.40"],
                            capture_output=True, text=True, cwd=ROOT)
    assert result.returncode == 0, result.stderr
    out = result.stdout
    assert "| A | 2500 | 90 | 80.0 | 96.0 |" in out          # kind, steps, fixed seconds, ms per step early and late
    assert "| C-x1 | 400 | 90 | 80.0 | n/a |" in out
    hours = (102 * (90 + 37500 * 0.096) + 6 * (90 + 5000 * 0.096)) / 3600
    assert f"108 runs, {hours:.1f} GPU-hours" in out and f"${hours * 0.40:.2f}" in out
    assert "Test GPU" in out
