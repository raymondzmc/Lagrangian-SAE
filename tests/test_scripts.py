"""The scripts that turn ``runs/`` into tables and into dependent configs, run as a user would."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def final(arm, k, seed, l0, ev, ce_delta, coef=None):
    objective = {} if coef is None else {"l0": {"target": float(k), "final": coef, "mean_last_10pct": coef,
                                                "frac_at_cap": 0.0, "frac_at_zero": 0.0, "steps": 100}}
    return {"run": f"t1-{arm}-k{k}-s{seed}", "test": "t1", "arm": arm, "seed": seed, "objective": objective,
            "eval": {"l0": l0, "explained_variance": ev, "ce_delta": ce_delta}}


def write_runs(root):
    runs = []
    for seed, shift in ((42, 0.0), (0, 0.002), (1, -0.002)):
        runs.append(final("A", 16, seed, 16.1, 0.900 + shift, 0.100, coef=0.7))
        runs.append(final("TopK", 16, seed, 16.0, 0.860 + shift, 0.200))
        runs.append(final("C-x0.5", 16, seed, 8.0, 0.80 + shift, 0.30, coef=0.5))
        runs.append(final("C-x1", 16, seed, 32.0, 0.90 + shift, 0.10, coef=1.0))
    for run in runs:
        (root / run["run"]).mkdir(parents=True)
        (root / run["run"] / "final.json").write_text(json.dumps(run))


def script(name, *args):
    result = subprocess.run([sys.executable, str(ROOT / "scripts" / name), *args],
                            capture_output=True, text=True, cwd=ROOT)
    assert result.returncode == 0, result.stderr
    return result.stdout


def test_tables_reports_each_arm_and_its_verdict_against_arm_a(tmp_path):
    write_runs(tmp_path)
    out = script("tables.py", "t1", "--runs", str(tmp_path))
    assert "| A | 16 | 3 | 16.10 ± 0.00 | 3/3 | 0.9000 ± 0.0020 |" in out
    assert "| 16 | TopK | 3 | A beats X | A beats X | single run |" in out
    # C at k = 16 is interpolated between its runs at L0 8 and 32: 0.85 against A's 0.90
    assert "| 16 | C | 3 | A beats X |" in out and "interpolated" in out


def test_tables_read_the_transcoder_arms_against_the_transcoder_reference_and_keep_pilots_apart(tmp_path):
    write_runs(tmp_path)
    extra = []
    for seed in (42, 0, 1):
        extra.append(final("tc-A", 16, seed, 16.0, 0.70, 0.030, coef=0.2))
        extra.append(final("tc-TopK", 16, seed, 16.0, 0.75, 0.020))            # ahead of tc-A, far behind the SAE arm A
    extra.append(final("E-pilot-kp10", 16, 42, 16.0, 0.74, 0.5, coef=1.5))     # a shortened run, not an arm
    for run in extra:
        (tmp_path / run["run"]).mkdir(parents=True)
        (tmp_path / run["run"] / "final.json").write_text(json.dumps(run))
    out = script("tables.py", "t1", "--runs", str(tmp_path))
    assert "| 16 | tc-TopK | 3 | X beats A | X beats A | single run |" in out
    assert "| 16 | tc-A |" not in out.split("Arm X")[1]                        # the reference is not compared with the SAE's
    verdicts, pilots = out.split("Arm X")[1].split("Pilots")
    assert "E-pilot" not in verdicts and "| E-pilot-kp10 | 16 |" in pilots
    assert "| E-pilot-kp10 | 16 |" not in out.split("Arm X")[0]


def test_tables_state_the_plans_outcome_for_each_budget(tmp_path):
    write_runs(tmp_path)
    out = script("tables.py", "t1", "--runs", str(tmp_path))
    assert "Outcome at k = 16: incomplete: B, D not finished (C is beaten by A)" in out
    extra = []
    for seed, shift in ((42, 0.0), (0, 0.002), (1, -0.002)):
        extra.append(final("B", 16, seed, 16.0, 0.901 + shift, 0.102, coef=0.7))        # within 0.005 and within 5% of A's loss
        extra.append(final("D-mid", 16, seed, 16.0, 0.80 + shift, 0.30, coef=0.04))
        extra.append(final("A-rho0", 16, seed, 16.1, 0.900 + shift, 0.100, coef=0.7))
    for run in extra:
        (tmp_path / run["run"]).mkdir(parents=True)
        run["eval"].update({"dead_frac": 0.25, "dense_frac": 0.001})
        (tmp_path / run["run"] / "final.json").write_text(json.dumps(run))
    out = script("tables.py", "t1", "--runs", str(tmp_path))
    assert "Outcome at k = 16: weaker: a hinge at the right coefficient is what wins" in out
    assert 'Outcome at k = 16: A and A-rho0 match: "augmented" comes out of the name' in out
    assert "| B | 16 | 3 | 16.00 ± 0.00 | 3/3 | 0.9010 ± 0.0020 | 0.1020 ± 0.0000 | 0.700 | 0% | 0% | 25.0% | 0.1% |" in out
    assert "| 16 | B | 3 | X matches A | X matches A |" in out


def test_derive_writes_arm_b_and_d_from_finished_arm_a_runs(tmp_path):
    write_runs(tmp_path / "runs")
    out = script("derive_configs.py", "--runs", str(tmp_path / "runs"), "--out", str(tmp_path / "configs"))
    written = sorted(p.name for p in (tmp_path / "configs").glob("*.yaml"))
    assert "t1-B-k16-s42.yaml" in written and "t1-D-hi-k16-s1.yaml" in written
    assert len(written) == 12  # B and three D values for each of three seeds
    assert out.count("wrote") == 12


# ------------------------------------------------- bringing runs back from a rented machine


def merge(staging, dest):
    return subprocess.run(["bash", str(ROOT / "scripts" / "remote" / "merge_runs.sh"), str(staging), str(dest)],
                          capture_output=True, text=True)


def run_dir(root, name, final=None, metrics="{}\n"):
    path = root / name
    path.mkdir(parents=True)
    (path / "metrics.jsonl").write_text(metrics)
    if final is not None:
        (path / "final.json").write_text(json.dumps(final))
    return path


def test_fetched_runs_are_added_and_unfinished_ones_are_refreshed(tmp_path):
    staging, dest = tmp_path / "staging", tmp_path / "runs"
    run_dir(staging, "t1-A-k16-s42", final={"run": "t1-A-k16-s42", "steps": 37500})
    run_dir(staging, "t1-A-k64-s42", metrics="{}\n{}\n")            # still running on the machine
    run_dir(dest, "t1-A-k64-s42", metrics="{}\n")                   # fetched earlier, half as far
    result = merge(staging, dest)
    assert result.returncode == 0, result.stderr
    assert json.loads((dest / "t1-A-k16-s42" / "final.json").read_text())["steps"] == 37500
    assert (dest / "t1-A-k64-s42" / "metrics.jsonl").read_text() == "{}\n{}\n"
    assert "new finished runs: 1 (t1-A-k16-s42)" in result.stdout


def test_a_finished_local_run_is_never_replaced_by_a_different_one_of_the_same_name(tmp_path):
    staging, dest = tmp_path / "staging", tmp_path / "runs"
    run_dir(staging, "timing-A", final={"run": "timing-A", "train_seconds": 317.6})
    run_dir(staging, "timing-TopK", final={"run": "timing-TopK", "train_seconds": 273.0})
    run_dir(dest, "timing-A", final={"run": "timing-A", "train_seconds": 485.9}, metrics="old\n")
    result = merge(staging, dest)
    assert result.returncode == 1
    assert "timing-A" in result.stderr and "differs" in result.stderr
    assert json.loads((dest / "timing-A" / "final.json").read_text())["train_seconds"] == 485.9   # untouched
    assert (dest / "timing-A" / "metrics.jsonl").read_text() == "old\n"
    assert (dest / "timing-TopK" / "final.json").exists()                                       # the rest still arrives


def test_fetching_the_same_finished_run_twice_is_not_a_conflict(tmp_path):
    staging, dest = tmp_path / "staging", tmp_path / "runs"
    final = {"run": "timing-A", "train_seconds": 317.6}
    run_dir(staging, "timing-A", final=final)
    run_dir(dest, "timing-A", final=final)
    result = merge(staging, dest)
    assert result.returncode == 0, result.stderr
    assert "new finished runs: 0" in result.stdout


def test_a_later_fetch_adds_the_checkpoint_of_a_finished_run_already_here(tmp_path):
    staging, dest = tmp_path / "staging", tmp_path / "runs"
    final = {"run": "timing-A", "train_seconds": 317.6}
    run_dir(staging, "timing-A", final=final)
    (staging / "timing-A" / "checkpoint.pt").write_text("weights")
    run_dir(dest, "timing-A", final=final, metrics="kept\n")
    result = merge(staging, dest)
    assert result.returncode == 0, result.stderr
    assert (dest / "timing-A" / "checkpoint.pt").read_text() == "weights"
    assert (dest / "timing-A" / "metrics.jsonl").read_text() == "kept\n"   # nothing already here is replaced


def test_fetch_brings_runs_and_keeps_each_machines_logs_apart(tmp_path):
    """fetch.sh end to end, with ``ssh`` replaced by a stand-in that runs the remote command here."""
    machine, laptop, fake_bin = tmp_path / "machine", tmp_path / "laptop", tmp_path / "bin"
    run_dir(machine / "runs", "t1-A-k16-s42", final={"run": "t1-A-k16-s42"})
    (machine / "runs" / "t1-A-k16-s42" / "checkpoint.pt").write_text("large")
    (machine / "logs").mkdir()
    (machine / "logs" / "queue.log").write_text("2026-11-12T08:00:00Z start t1-A-k16-s42\n")
    laptop.mkdir()
    fake_bin.mkdir()
    (fake_bin / "ssh").write_text('#!/bin/bash\nexec bash -c "${@: -1}"\n')
    (fake_bin / "ssh").chmod(0o755)
    env = {"PATH": f"{fake_bin}:/usr/bin:/bin", "LSAE_SSH_OPTIONS": "-F unused"}
    result = subprocess.run(["bash", str(ROOT / "scripts" / "remote" / "fetch.sh"), "2222", "10.0.0.1", str(machine)],
                            capture_output=True, text=True, cwd=laptop, env=env)
    assert result.returncode == 0, result.stderr
    assert (laptop / "runs" / "t1-A-k16-s42" / "final.json").exists()
    assert not (laptop / "runs" / "t1-A-k16-s42" / "checkpoint.pt").exists()   # only with --checkpoints
    assert (laptop / "logs" / "remote" / "10.0.0.1-2222" / "queue.log").read_text().startswith("2026-11-12T08:00:00Z")
    assert "new finished runs: 1 (t1-A-k16-s42)" in result.stdout

    # a machine that has not written anything yet is not an error
    empty = tmp_path / "fresh"
    empty.mkdir()
    again = subprocess.run(["bash", str(ROOT / "scripts" / "remote" / "fetch.sh"), "2223", "10.0.0.2", str(empty)],
                           capture_output=True, text=True, cwd=laptop, env=env)
    assert again.returncode == 0, again.stderr
    assert "new finished runs: 0" in again.stdout


def test_t2_reads_its_points_from_finished_runs_and_names_incomplete_methods(tmp_path):
    for layer, scale in ((2, 0.05), (4, 0.10), (6, 0.15), (8, 0.20), (10, 0.25)):
        for k in (16, 64, 256):
            name = f"t1-TopK-k{k}-s42" if (layer == 8 and k in (16, 64)) else f"t2-TopK-l{layer}-k{k}-s42"
            (tmp_path / name).mkdir()
            fvu = scale * (k / 16) ** -0.5
            (tmp_path / name / "final.json").write_text(json.dumps({"run": name, "eval": {"l0": float(k), "explained_variance": 1 - fvu}}))
    (tmp_path / "t1-A-k16-s42").mkdir()
    (tmp_path / "t1-A-k16-s42" / "final.json").write_text(json.dumps({"run": "t1-A-k16-s42", "eval": {"l0": 15.8, "explained_variance": 0.7}}))
    out = script("t2_allocation.py", "--runs", str(tmp_path))
    assert "left out, not every layer has two budgets yet: A" in out
    assert "| TopK | 8 | 3 |" in out and "| TopK | 16 |" in out
    assert "Outcome by the reading rule:" in out


def test_fetch_with_checkpoints_does_not_ask_again_for_a_checkpoint_already_here(tmp_path):
    machine, laptop, fake_bin = tmp_path / "machine", tmp_path / "laptop", tmp_path / "bin"
    for name in ("t1-A-k16-s42", "t1-A-k64-s42"):
        run_dir(machine / "runs", name, final={"run": name})
        (machine / "runs" / name / "checkpoint.pt").write_text("weights of " + name)
    (machine / "logs").mkdir()
    run_dir(laptop / "runs", "t1-A-k16-s42", final={"run": "t1-A-k16-s42"})
    (laptop / "runs" / "t1-A-k16-s42" / "checkpoint.pt").write_text("already here")
    fake_bin.mkdir()
    # the stand-in for ssh records the command it was asked to run, then runs it
    (fake_bin / "ssh").write_text(f'#!/bin/bash\necho "${{@: -1}}" >> {tmp_path}/asked\nexec bash -c "${{@: -1}}"\n')
    (fake_bin / "ssh").chmod(0o755)
    env = {"PATH": f"{fake_bin}:/usr/bin:/bin"}
    result = subprocess.run(["bash", str(ROOT / "scripts" / "remote" / "fetch.sh"), "2222", "10.0.0.1", str(machine),
                             "--checkpoints"], capture_output=True, text=True, cwd=laptop, env=env)
    assert result.returncode == 0, result.stderr
    assert (laptop / "runs" / "t1-A-k64-s42" / "checkpoint.pt").read_text() == "weights of t1-A-k64-s42"
    assert (laptop / "runs" / "t1-A-k16-s42" / "checkpoint.pt").read_text() == "already here"
    asked = (tmp_path / "asked").read_text()
    assert "--exclude=runs/t1-A-k16-s42/checkpoint.pt" in asked and "t1-A-k64-s42/checkpoint.pt" not in asked


# ------------------------------------------------- T5's floor arms


def test_derive_t5_writes_the_floor_arms_once_every_per_layer_run_has_finished(tmp_path):
    runs, configs = tmp_path / "runs", tmp_path / "configs"

    def plt(seed):
        (runs / f"t5-plt-s{seed}").mkdir(parents=True)
        (runs / f"t5-plt-s{seed}" / "final.json").write_text(json.dumps({"eval": {"l0_per_layer": [1.0, 0.25]}}))

    for seed in range(9):
        plt(seed)
    out = script("derive_t5.py", "--runs", str(runs), "--out", str(configs))
    assert "nothing written" in out and not list(configs.glob("*.yaml"))
    plt(9)
    out = script("derive_t5.py", "--runs", str(runs), "--out", str(configs))
    written = sorted(p.name for p in configs.glob("*.yaml"))
    assert len(written) == 20 and "t5-clt-floor-s0.yaml" in written and "t5-clt-budget-floors-s9.yaml" in written
    assert "floors: 1.0000, 0.2500" in out


# ------------------------------------------------- tables for T3, T4 and T5


def test_tables_for_t3_set_each_arm_against_uniform_top_k_and_state_the_outcome(tmp_path):
    from test_t3 import some_runs

    for run in some_runs():
        (tmp_path / run["run"]).mkdir()
        (tmp_path / run["run"] / "final.json").write_text(json.dumps(run))
    out = script("tables.py", "t3", "--runs", str(tmp_path))
    assert "| 100 | M-dual | 3 | 98.3 ± 2.9 | 1.0667 ± 0.1155 |" in out
    assert "| 40.0% | 47.5% |" in out                        # the lowest seed, and the mean
    assert "| 100 | topk-pooled | 3 |" in out and "| 5.0% | 5.0% |" in out
    assert "| 100 | 42 | 100 | 1.0000 | 50.0% | 1.0318 | 48.4% | interpolated |" in out
    assert "Fixed coefficient at K = 100: matches the multiplier (1.6 points behind on average)" in out
    assert "Outcome: 4: moderate" in out
    assert "| 100 | 20.0 | 78.3 | 0.0 |" in out               # the learned allocation by layer
    assert "| 100 | 0.5000, 0.5000, 0.5000 | 0.00500 |" in out  # the multiplier, and per active neuron


def test_tables_for_t4_give_each_budgets_arms_and_its_outcome(tmp_path):
    from test_t4 import finished_run

    for seed, l0 in ((42, 160.0), (0, 158.0), (1, 163.0)):
        finished_run(tmp_path, "J-quad-x1", 10, seed, l0, 0.27, 0.02, multiplier=5.0)
        finished_run(tmp_path, "J-dual", 10, seed, 121.2, 0.30, 0.03, multiplier=800.0)
        finished_run(tmp_path, "CL-TopK", 10, seed, 120.0, 0.29 + seed / 10000, 0.01)
    finished_run(tmp_path, "J-quad-x0.5", 10, 42, 200.0, 0.25, 0.02, multiplier=2.5)
    finished_run(tmp_path, "J-quad-x2", 10, 42, 140.0, 0.28, 0.02, multiplier=10.0)
    out = script("tables.py", "t4", "--runs", str(tmp_path))
    assert "k = 10, budget 120" in out
    assert "| J-quad-x1 | 3 | 160.3 ± 2.5 | 33.3%, 31.7%, 35.8% | 0.2700 ± 0.0000 | 2.0% | 40.0% | 5.0 |" in out
    assert "| J-dual | 3 | 121.2 ± 0.0 | 1.0%, 1.0%, 1.0% |" in out
    assert "Outcome at k = 10: holds: the miss is reproduced and removed." in out
    assert "hitting the budget is not enough" in out          # 0.30 against 0.29, spread 0.0042
    assert "| J-dual | 10.1 | 10.1 |" in out                  # mean L0 by layer


def test_tables_for_t5_count_how_each_arms_seeds_are_classified(tmp_path):
    from test_t5 import feature, result

    def run(arm, seed, objective=None, **kwargs):
        name = f"t5-{arm}-s{seed}"
        (tmp_path / name).mkdir()
        (tmp_path / name / "final.json").write_text(json.dumps(
            {"run": name, "test": "t5", "arm": arm, "seed": seed, "objective": objective or {}, "eval": result(**kwargs)}))

    run("plt", 0, features=[feature(2), feature(2)])
    run("plt", 1, features=[feature(4, matches_and=True)])
    run("clt", 0, ablated=1.0, l1=0.0, share=0.0)
    run("clt-floor", 3, ablated=0.875, share=0.5, features=[feature(1), feature(2, only_true=False)],
        objective={"l0": {"mean_last_10pct": 0.03, "frac_at_zero": 0.0}, "l0_l1": {"mean_last_10pct": 0.709, "frac_at_zero": 0.18}})
    (tmp_path / "_superseded" / "t5-clt-s9").mkdir(parents=True)          # set aside: not read
    (tmp_path / "_superseded" / "t5-clt-s9" / "final.json").write_text("{}")
    out = script("tables.py", "t5", "--runs", str(tmp_path))
    assert "| plt | 2 | 2 | faithful, AND split over several latents: 1; faithful, one AND latent: 1 | 1.00 | 0.25 | 1.00 | 0.75 | 1.00 | 2 |" in out
    assert "| clt | 1 | 0 | shortcut: 1 | 1.00 | 0.00 | 1.00 | 1.00 | 0.00 | 0 |" in out
    # the arms with a multiplier, seed by seed: second-layer latents by how many inputs each fires on, the multipliers
    assert "| clt-floor | 3 | 1.000, 0.250 | 1.0000 | 0.8750 | 0.50 | 1, 2 | 1 of 2 | l0_l1: 0.71 (18% of steps at zero) | partly shortcut |" in out


def test_a_local_queue_claims_a_run_once_and_takes_over_a_claim_whose_process_is_gone(tmp_path):
    import importlib.util
    import os

    spec = importlib.util.spec_from_file_location("run_local", "scripts/run_local.py")
    run_local = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_local)
    run_dir = tmp_path / "runs" / "x"
    assert run_local.claim(run_dir) and (run_dir / ".lock").read_text() == str(os.getpid())
    assert not run_local.claim(run_dir)           # held by a live process (this one)
    (run_dir / ".lock").write_text("999999999")   # no such process
    assert run_local.claim(run_dir) and (run_dir / ".lock").read_text() == str(os.getpid())


def test_rescoring_names_the_measures_that_changed_beyond_the_tolerance():
    import importlib.util

    spec = importlib.util.spec_from_file_location("rescore", "scripts/rescore.py")
    rescore = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rescore)
    first = {"l0": 16.128, "explained_variance": 0.82064, "ce_delta": 0.3799, "dead_frac": 0.0012}
    again = {"l0": 16.0, "explained_variance": 0.82064, "ce_delta": 0.37991, "dead_frac": 0.0012}
    assert rescore.differs(first, again, tolerance=1e-3) == ["l0"]
    assert rescore.differs(first, first, tolerance=1e-3) == []
