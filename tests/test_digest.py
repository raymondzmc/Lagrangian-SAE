"""The digest, its check against the raw file, the query tool and the index."""

import json

import pandas as pd
import pytest
import yaml

from lsae.ops import digest as D
from lsae.run import execute
from lsae.training.probe import SCHEMA

from helpers import tiny_model, unsettled
from test_probe import probed


def test_three_significant_figures():
    assert [D.sig(x) for x in (0.123456, 12.3456, 1234.5, 0.0001234, 0, None, float("nan"))] == ["0.123", "12.3", "1230", "0.000123", "0", "-", "-"]
    assert D.sig(4312.4, 4) == "4312" and D.sig(0.00001234) == "1.23e-05" and D.sig(58834944) == "5.88e+07" and D.sig(25816.3) == "25800"
    assert D.percent(0.9, 1.0) == "-10.0%" and D.percent(None, 1.0) == "-"


def test_the_fixed_rules():
    s = pd.Series([5.0, 3.0, 1.2, 1.005, 1.0, 1.0], index=[0, 10, 20, 30, 40, 50])
    assert D.settles(s, lambda v: abs(v - 1.0) <= 0.01) == 30
    assert D.settles(pd.Series([1.0, 5.0], index=[0, 10]), lambda v: v < 2) is None
    assert D.reaches(pd.Series([0.0, 0.5, 0.95, 1.0], index=[0, 10, 20, 30])) == 20
    flat = pd.Series([1.0] * 11, index=range(900, 1001, 10))
    assert D.slope_over_tail(flat, 1000) == 0.0
    falling = pd.Series([2.0 - 0.001 * i for i in range(0, 101, 10)], index=range(900, 1001, 10))
    assert D.slope_over_tail(falling, 1000) == pytest.approx(-0.1 / 1.95, rel=1e-6)
    assert D.log_spaced(list(range(0, 5001, 10)), 12)[0] == 0 and D.log_spaced(list(range(0, 5001, 10)), 12)[-1] == 5000
    assert len(D.log_spaced(list(range(0, 5001, 10)), 12)) <= 12


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("digest")
    model = unsettled(tiny_model())
    execute(probed(tmp_path, "base", mask={"kind": "topk_layer", "k": [4, 4]}, terms=[], correction="recon_skip", train="correction"), model=model)
    execute(probed(tmp_path, "joint", correction="recon_skip", train="both", correction_lr=1e-3), model=model)
    root = tmp_path / "runs"
    (root / "joint" / "hypothesis.md").write_text(
        "---\nparent: base\nchange: thresholds trained with the correction: no fixed top-k\nbaseline: base\n"
        "mask_alone: none\nprevious_best: none\n---\n## Hypothesis\n\nThe thresholds move.\n\n## Predictions\n\n- selection_movement_from_start above 0\n")
    return root


def test_a_digest_has_its_eight_sections_in_order_fits_150_lines_and_shows_no_test_number(runs):
    text = D.build(runs / "joint")
    heads = [line for line in text.splitlines() if line.startswith("## ")]
    assert [h[3] for h in heads] == list("abcdefgh")
    assert len(text.splitlines()) <= D.MAX_LINES
    assert "- parent: base" in text and "thresholds trained with the correction: no fixed top-k" in text and "The thresholds move." in text
    assert "trainable.mask.kind: topk_layer -> threshold" in text
    final = json.loads((runs / "joint" / "final.json").read_text())
    assert D.sig(final["validation_at_k"]["kl"]) in text
    assert D.sig(final["eval"]["kl"]) not in text or final["eval"]["kl"] == final["validation_at_k"]["kl"]
    assert "eval_matched" not in text and "test" not in text.lower().replace("latest", "")
    assert f"| {final['trained_parameters']} |" in text
    for flag in ("reached the count", "NaN or spike", "still improving at the end", "train-validation gap"):
        assert f"- {flag}: " in text
    assert "best validation_kl on the probe batch" in text and "| layer | active_count |" in text


def test_the_check_fails_loudly_when_a_number_in_the_text_is_not_the_raw_files(runs):
    text = D.build(runs / "joint")
    D.check(runs / "joint", text)
    line = next(ln for ln in text.splitlines() if "probe validation_kl at own count, final step" in ln)
    cells = line.split(" | ")
    broken = text.replace(line, " | ".join([cells[0], "9.99"] + cells[2:]))
    with pytest.raises(AssertionError, match="digest check failed"):
        D.check(runs / "joint", broken)
    with pytest.raises(AssertionError, match="digest check failed"):
        D.check(runs / "joint", text.replace("best validation_kl on the probe batch", "best validation_kl somewhere"))


def test_the_query_tool_returns_at_most_40_rows_in_schema_units_and_refuses_unknown_names(runs):
    out = D.query([runs / "joint"], "active_count", (0, 1), None)
    rows = [line for line in out.splitlines() if line.startswith("| ") and line[2].isdigit()]
    assert 0 < len(rows) <= 40 and "| step | layer 0 | layer 1 |" in out and "neurons per token" in out
    narrow = D.query([runs / "joint"], "validation_kl", None, (0, 30))
    assert [line.split(" | ")[0] for line in narrow.splitlines() if line.startswith("| ") and line[2].isdigit()] == ["| 0", "| 10", "| 20", "| 30"]
    both = D.query([runs / "joint", runs / "base"], "validation_kl", None, None)
    assert "| step | joint | base |" in both
    with pytest.raises(KeyError):
        D.query([runs / "joint"], "jac_tk", None, None)


def test_the_glossary_has_a_line_per_quantity_and_the_index_one_line_per_run(runs, tmp_path):
    text = D.schema_text()
    assert all(f"`{name}`" in text for name in SCHEMA)
    assert all(len(entry) == 4 and entry[0] and entry[1] and entry[3] for entry in SCHEMA.values())
    index = tmp_path / "INDEX.md"
    D.add_to_index(runs / "base", "baseline", index)
    line = D.add_to_index(runs / "joint", "inconclusive", index)
    D.add_to_index(runs / "joint", "discard", index)        # a second verdict replaces the first
    lines = index.read_text().splitlines()
    assert sum(ln.startswith("| joint |") for ln in lines) == 1 and lines[-1].endswith("| discard | - |")
    assert "is the baseline" in lines[-2] and "%" in line and "| base |" in line


def test_the_cross_run_table_has_a_row_per_run_and_the_difference_from_each_runs_own_baseline(runs):
    text = D.review([runs / "base", runs / "joint"])
    lines = text.splitlines()
    assert len(lines) == 4 and lines[2].startswith("| base |") and lines[3].startswith("| joint |")
    assert "%" in lines[3].split(" | ")[2] and lines[2].split(" | ")[2] == "-"


def test_the_check_is_not_fooled_by_a_hypothesis_that_uses_a_flags_words(runs):
    path = runs / "joint" / "hypothesis.md"
    before = path.read_text()
    path.write_text(before + "- reached the count: within 1% of K, as the joint arm\n")
    try:
        text = D.build(runs / "joint")          # builds: the flag's own line carries the number
        flag = next(ln for ln in text.splitlines() if ln.startswith("- reached the count:") and "active_count" in ln)
        with pytest.raises(AssertionError, match="digest check failed"):
            D.check(runs / "joint", text.replace(flag, "- reached the count: yes (active_count 999.0 against K 8.0, +0.0%)"))
    finally:
        path.write_text(before)
