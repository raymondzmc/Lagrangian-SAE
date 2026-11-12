"""T2: fit error-versus-L0 curves per layer and split one budget across layers."""

import math

import numpy as np
import pytest

from lsae.experiments.allocation import allocate, allocate_common_beta, fit_power_law


def reference_allocate(c, K, beta):
    """The closed form as written in the plan (experiments.md, T2)."""
    w = [x ** (1 / (1 + beta)) for x in c]
    k = [K * x / sum(w) for x in w]
    optimal = sum(ci * ki ** -beta for ci, ki in zip(c, k))
    equal = sum(ci * (K / len(c)) ** -beta for ci in c)
    return k, 1 - optimal / equal


def test_fit_recovers_an_exact_power_law():
    k = np.array([16.0, 32.0, 64.0, 128.0])
    fit = fit_power_law(k, 0.9 * k ** -0.4)
    assert fit.c == pytest.approx(0.9) and fit.beta == pytest.approx(0.4) and fit.r2 == pytest.approx(1.0)


def test_fit_quality_drops_when_the_points_are_not_a_power_law():
    k = np.array([16.0, 32.0, 64.0, 128.0])
    fit = fit_power_law(k, np.array([0.30, 0.10, 0.09, 0.02]))
    assert fit.r2 < 0.97


def test_common_exponent_allocation_matches_the_plans_formula():
    c, K, beta = [0.2, 0.5, 1.1, 1.6, 2.0], 80.0, 0.45
    k, gain = allocate_common_beta(c, K, beta)
    k_ref, gain_ref = reference_allocate(c, K, beta)
    assert k == pytest.approx(k_ref) and gain == pytest.approx(gain_ref)
    assert sum(k) == pytest.approx(K) and gain > 0


def test_general_allocation_agrees_with_the_closed_form_when_exponents_are_equal():
    c, K, beta = [0.2, 0.5, 1.1, 1.6, 2.0], 320.0, 0.45
    result = allocate(c, [beta] * 5, K)
    k_ref, gain_ref = reference_allocate(c, K, beta)
    assert result.k == pytest.approx(k_ref, rel=1e-6)
    assert result.gain == pytest.approx(gain_ref, rel=1e-6)


def test_at_the_optimum_every_layer_has_the_same_marginal_gain():
    c, beta, K = [0.3, 0.8, 1.5], [0.3, 0.5, 0.7], 96.0
    result = allocate(c, beta, K)
    assert sum(result.k) == pytest.approx(K)
    marginal = [b * ci * ki ** (-b - 1) for ci, b, ki in zip(c, beta, result.k)]
    assert marginal == pytest.approx([result.price] * 3, rel=1e-6)


def test_no_split_beats_the_optimum_on_a_two_layer_grid():
    c, beta, K = [0.3, 1.5], [0.35, 0.6], 64.0
    result = allocate(c, beta, K)
    total = lambda k0: c[0] * k0 ** -beta[0] + c[1] * (K - k0) ** -beta[1]
    best = min(total(k0) for k0 in np.linspace(1.0, K - 1.0, 6301))
    assert result.optimal <= best + 1e-9
    assert result.optimal == pytest.approx(best, rel=1e-5)


def test_identical_layers_get_equal_budgets_and_no_gain():
    result = allocate([0.7] * 4, [0.4] * 4, 128.0)
    assert result.k == pytest.approx([32.0] * 4)
    assert result.gain == pytest.approx(0.0, abs=1e-12)
    assert math.isclose(result.equal, result.optimal)


# ------------------------------------------------------------------ the report


def _points():
    """Two methods, three layers, exact power laws; layer 2 is the hardest."""
    curves = {0: (0.2, 0.4), 1: (0.6, 0.4), 2: (1.8, 0.4)}
    rows = []
    for method, factor in (("TopK", 1.0), ("A", 0.9)):
        for layer, (c, beta) in curves.items():
            for k in (16, 32, 64, 128):
                rows.append({"method": method, "layer": layer, "l0": float(k),
                             "explained_variance": 1.0 - factor * c * k ** -beta})
    return rows


def test_the_report_gives_a_predicted_gain_per_method_and_budget():
    from lsae.experiments.allocation import t2_report

    report = t2_report(_points(), per_layer_budgets=[16, 64])
    assert {(r["method"], r["per_layer_budget"]) for r in report["rows"]} == {
        ("TopK", 16), ("TopK", 64), ("A", 16), ("A", 64)}
    row = next(r for r in report["rows"] if r["method"] == "TopK" and r["per_layer_budget"] == 16)
    k_ref, gain_ref = reference_allocate([0.2, 0.6, 1.8], 48.0, 0.4)
    assert row["gain"] == pytest.approx(gain_ref, rel=1e-6)
    assert [row["k"][layer] for layer in (0, 1, 2)] == pytest.approx(k_ref, rel=1e-6)
    assert min(fit["r2"] for fit in report["fits"]) == pytest.approx(1.0)


def test_the_report_flags_budgets_that_leave_the_measured_range():
    from lsae.experiments.allocation import t2_report

    report = t2_report(_points(), per_layer_budgets=[16, 256])
    by_budget = {r["per_layer_budget"]: r for r in report["rows"] if r["method"] == "TopK"}
    assert by_budget[256]["extrapolated"] is True   # some layer is given more than 128
    assert by_budget[16]["extrapolated"] is True    # the easy layer is given fewer than 16


def test_the_reading_rule_is_applied_to_the_range_of_gains():
    from lsae.experiments.allocation import t2_outcome

    assert t2_outcome([0.01, 0.03, 0.049]).startswith("supporting section")
    assert t2_outcome([0.05, 0.08]).startswith("worth one trained confirmation")
    assert t2_outcome([0.02, 0.09]).startswith("mixed")
    assert t2_outcome([0.01, 0.06]).startswith("mixed")  # one value over 5% is enough, whatever the mean


def test_the_report_can_weigh_layers_by_what_their_error_costs_the_model():
    """With ``error="ce_delta"`` each layer's curve is its spliced-loss increase, not its unexplained variance."""
    from lsae.experiments.allocation import t2_report

    points = []
    for layer, (c_fvu, c_loss) in enumerate([(1.0, 0.1), (1.0, 0.9)]):       # equal reconstruction error, unequal cost
        for k in (8.0, 16.0, 32.0, 64.0):
            points.append({"method": "TopK", "layer": layer, "l0": k, "explained_variance": 1 - c_fvu * k ** -0.5,
                           "ce_delta": c_loss * k ** -0.5})
    by_error = t2_report(points, per_layer_budgets=[16])["rows"][0]
    by_loss = t2_report(points, per_layer_budgets=[16], error="ce_delta")["rows"][0]
    assert by_error["gain"] == pytest.approx(0.0, abs=1e-9) and by_error["k"][0] == pytest.approx(16.0)
    k_ref, gain_ref = reference_allocate([0.1, 0.9], 32.0, 0.5)
    assert by_loss["gain"] == pytest.approx(gain_ref, rel=1e-6) and gain_ref > 0.05
    assert [by_loss["k"][0], by_loss["k"][1]] == pytest.approx(k_ref, rel=1e-6) and by_loss["k"][1] > by_loss["k"][0]
