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


def test_derive_writes_arm_b_and_d_from_finished_arm_a_runs(tmp_path):
    write_runs(tmp_path / "runs")
    out = script("derive_configs.py", "--runs", str(tmp_path / "runs"), "--out", str(tmp_path / "configs"))
    written = sorted(p.name for p in (tmp_path / "configs").glob("*.yaml"))
    assert "t1-B-k16-s42.yaml" in written and "t1-D-hi-k16-s1.yaml" in written
    assert len(written) == 12  # B and three D values for each of three seeds
    assert out.count("wrote") == 12
