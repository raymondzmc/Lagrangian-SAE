"""Penalties, coefficient controllers and how an objective term wires them together."""

import pytest
import torch

from lsae.objectives import penalties
from lsae.objectives.controllers import DualAscent, Fixed, PI, Ramp
from lsae.objectives.objective import Count, Objective, Term


# ---------------------------------------------------------------- penalties


def test_hinge_is_zero_at_or_under_the_budget():
    count = torch.tensor([10.0, 22.0], requires_grad=True)  # mean 16 = target
    loss = penalties.hinge(count, coefficient=3.0, target=16.0, sense=1, rho=0.5)
    assert loss.item() == 0.0


def test_hinge_value_and_gradient_over_the_budget():
    count = torch.tensor([18.0, 22.0], requires_grad=True)  # mean 20, relative excess 0.25
    alpha, rho, k = 3.0, 0.5, 16.0
    loss = penalties.hinge(count, coefficient=alpha, target=k, sense=1, rho=rho)
    assert loss.item() == pytest.approx(alpha * 0.25 + 0.5 * rho * 0.25**2)
    loss.backward()
    per_token = (alpha + rho * 0.25) / k / 2
    assert torch.allclose(count.grad, torch.tensor([per_token, per_token]))


def test_hinge_as_a_floor_penalises_counts_below_the_target():
    count = torch.tensor([0.5, 0.5])
    loss = penalties.hinge(count, coefficient=2.0, target=1.0, sense=-1, rho=0.0)
    assert loss.item() == pytest.approx(2.0 * 0.5)
    above = penalties.hinge(torch.tensor([3.0]), coefficient=2.0, target=1.0, sense=-1, rho=0.0)
    assert above.item() == 0.0


def test_linear_penalty_is_coefficient_times_mean_count():
    count = torch.tensor([10.0, 30.0])
    assert penalties.linear(count, coefficient=0.1).item() == pytest.approx(2.0)


def test_quadratic_target_is_the_per_token_form_shipped_in_saelens():
    # SAELens 49261ae: per_item = 2 / target_l0 * (l0 - target_l0) ** 2; loss = (coef * per_item).mean()
    count = torch.tensor([14.0, 18.0])  # mean is on target, tokens are not
    loss = penalties.quadratic_target(count, coefficient=1.0, target=16.0)
    assert loss.item() == pytest.approx(2.0 / 16.0 * 4.0)


# -------------------------------------------------------------- controllers


def test_fixed_coefficient_never_changes():
    c = Fixed(value=0.7)
    c.update(100.0)
    assert c.value == 0.7


def test_ramp_rises_linearly_from_zero_then_holds():
    c = Ramp(value=2.0, warmup_steps=4)
    seen = []
    for _ in range(6):
        seen.append(c.value)
        c.update(0.0)
    assert seen == pytest.approx([0.0, 0.5, 1.0, 1.5, 2.0, 2.0])


def test_dual_ascent_follows_the_published_update():
    # ema <- g ema + (1 - g) L0;  alpha <- clamp(alpha + eta (ema - k), 0, cap); ema starts at k
    k, eta, gamma = 16.0, 0.01, 0.99
    c = DualAscent(target=k, sense=1, step_size=eta, cap=5.0, ema_momentum=gamma)
    assert c.value == 0.0 and c.ema == k
    c.update(32.0)
    assert c.ema == pytest.approx(16.16)
    assert c.value == pytest.approx(eta * 0.16)  # raw units, not divided by k
    c.update(32.0)
    ema2 = gamma * 16.16 + (1 - gamma) * 32.0
    assert c.value == pytest.approx(eta * 0.16 + eta * (ema2 - k))


def test_dual_ascent_is_clamped_at_zero_and_at_the_cap():
    low = DualAscent(target=16.0, sense=1, step_size=0.01, cap=5.0, ema_momentum=0.0)
    low.update(0.0)
    assert low.value == 0.0
    high = DualAscent(target=16.0, sense=1, step_size=1.0, cap=5.0, ema_momentum=0.0)
    high.update(1000.0)
    assert high.value == 5.0


def test_controllers_count_the_steps_spent_at_zero_and_at_the_cap():
    c = DualAscent(target=16.0, sense=1, step_size=1.0, cap=5.0, ema_momentum=0.0)
    for l0 in [16.0, 1000.0, 1000.0, 0.0]:  # coefficient used: 0, 0, 5, 5
        c.update(l0)
    stats = c.stats()
    assert stats["steps"] == 4
    assert stats["frac_at_zero"] == pytest.approx(0.5)
    assert stats["frac_at_cap"] == pytest.approx(0.5)


def test_dual_ascent_on_a_floor_rises_when_the_count_is_below_it():
    c = DualAscent(target=1.0, sense=-1, step_size=0.1, cap=10.0, ema_momentum=0.0)
    c.update(0.0)
    assert c.value == pytest.approx(0.1)
    c.update(5.0)
    assert c.value == 0.0


def test_pi_update_uses_the_relative_violation_with_a_proportional_term():
    # alpha <- max(0, alpha + eta g + kappa (g - g_prev)),  g = (L0 - k) / k
    k, eta, kappa = 16.0, 0.16, 0.2
    c = PI(target=k, sense=1, step_size=eta, proportional_gain=kappa)
    c.update(32.0)  # g = 1; no previous violation, so no proportional kick on the first step
    assert c.value == pytest.approx(eta * 1.0)
    c.update(24.0)  # g = 0.5
    assert c.value == pytest.approx(eta * 1.0 + eta * 0.5 + kappa * (0.5 - 1.0))  # 0.14


def test_pi_has_no_cap_and_a_floor_at_zero():
    c = PI(target=16.0, sense=1, step_size=10.0, proportional_gain=0.0)
    for _ in range(5):
        c.update(160.0)
    assert c.value == pytest.approx(5 * 10.0 * 9.0)
    for _ in range(100):
        c.update(0.0)
    assert c.value == 0.0
    assert c.stats()["frac_at_cap"] == 0.0


def test_controller_state_round_trips():
    c = DualAscent(target=16.0, sense=1, step_size=0.01, cap=5.0, ema_momentum=0.99)
    c.update(40.0)
    d = DualAscent(target=16.0, sense=1, step_size=0.01, cap=5.0, ema_momentum=0.99)
    d.load_state(c.state())
    c.update(20.0)
    d.update(20.0)
    assert d.value == c.value and d.ema == c.ema and d.stats() == c.stats()


# ---------------------------------------------------------------- objective


def _count(values, requires_grad=False):
    ste = torch.tensor(values, requires_grad=requires_grad)
    return Count(ste=ste, hard=ste.detach().clone())


def _hinge_term(controller, rho=0.0, target=16.0):
    return Term(count="l0", target=target, sense=1, penalty="hinge", rho=rho, controller=controller)


def test_loss_uses_the_coefficient_from_before_the_update():
    controller = DualAscent(target=16.0, sense=1, step_size=1.0, cap=5.0, ema_momentum=0.0)
    objective = Objective([_hinge_term(controller)])
    counts = {"l0": _count([32.0, 32.0])}
    assert objective.loss(counts).item() == 0.0  # alpha is still 0
    objective.update(counts)
    assert objective.loss(counts).item() == pytest.approx(5.0 * 1.0)  # alpha hit the cap


def test_gradient_flows_through_the_estimator_count_only():
    objective = Objective([_hinge_term(Fixed(value=2.0))])
    ste = torch.tensor([20.0, 20.0], requires_grad=True)
    hard = torch.tensor([20.0, 20.0], requires_grad=True)
    objective.loss({"l0": Count(ste=ste, hard=hard)}).backward()
    assert ste.grad is not None and hard.grad is None


def test_update_reads_the_hard_count():
    controller = DualAscent(target=16.0, sense=1, step_size=1.0, cap=50.0, ema_momentum=0.0)
    objective = Objective([_hinge_term(controller)])
    objective.update({"l0": Count(ste=torch.tensor([16.0]), hard=torch.tensor([20.0]))})
    assert controller.value == pytest.approx(4.0)


def test_an_objective_without_terms_adds_nothing():
    objective = Objective([])
    loss = objective.loss({"l0": _count([100.0])})
    assert loss.item() == 0.0
    objective.update({"l0": _count([100.0])})
    assert objective.log() == {}


def test_a_term_on_an_unknown_count_is_an_error():
    objective = Objective([_hinge_term(Fixed(value=1.0))])
    with pytest.raises(KeyError, match="l0"):
        objective.loss({"active": _count([1.0])})


def test_log_reports_coefficient_violation_and_controller_state():
    controller = DualAscent(target=16.0, sense=1, step_size=0.01, cap=5.0, ema_momentum=0.99)
    objective = Objective([_hinge_term(controller)])
    counts = {"l0": _count([24.0, 24.0])}
    objective.loss(counts)
    objective.update(counts)
    log = objective.log()
    assert log["l0/coef"] == pytest.approx(controller.value)
    assert log["l0/ema"] == pytest.approx(controller.ema)
    assert log["l0/violation"] == pytest.approx(0.5)
    assert log["l0/penalty"] == 0.0


def test_two_terms_on_different_counts_are_summed_and_updated_independently():
    budget = Term(count="l0/total", target=10.0, sense=1, penalty="hinge", rho=0.0,
                  controller=Fixed(value=1.0))
    floor = Term(count="l0/layer1", target=1.0, sense=-1, penalty="hinge", rho=0.0,
                 controller=Fixed(value=4.0))
    objective = Objective([budget, floor])
    counts = {"l0/total": _count([15.0]), "l0/layer1": _count([0.5])}
    assert objective.loss(counts).item() == pytest.approx(1.0 * 0.5 + 4.0 * 0.5)


def test_linear_and_quadratic_terms_dispatch_to_their_penalties():
    lin = Term(count="l0", target=16.0, sense=1, penalty="linear", controller=Fixed(value=0.1))
    quad = Term(count="l0", target=16.0, sense=1, penalty="quadratic_target", controller=Fixed(value=1.0))
    counts = {"l0": _count([14.0, 18.0])}
    assert Objective([lin]).loss(counts).item() == pytest.approx(1.6)
    assert Objective([quad]).loss(counts).item() == pytest.approx(0.5)


# ------------------------------------------------------------------ a target that moves


def test_a_terms_target_can_start_elsewhere_and_move_linearly_to_its_final_value():
    from lsae.objectives.controllers import PI
    from lsae.objectives.objective import Count, Term

    controller = PI(target=100.0, sense=1, step_size=0.1, proportional_gain=0.0)
    term = Term(count="l0", target=100.0, sense=1, penalty="hinge", controller=controller,
                warmup_from=1000.0, warmup_steps=10)
    count = Count(ste=torch.full((4,), 500.0, requires_grad=True), hard=torch.full((4,), 500.0))
    assert term.current_target() == 1000.0
    assert term.loss(count).item() == 0.0                      # 500 is under the starting budget of 1,000
    for _ in range(5):
        term.update(count)
    assert term.current_target() == pytest.approx(550.0)       # halfway from 1,000 to 100
    assert controller.value == 0.0                             # under the budget at every step so far
    for _ in range(5):
        term.update(count)
    assert term.current_target() == 100.0
    # the controller chased the target as it moved: over budget once the target fell below 500
    passed = [1000.0 + i / 10 * (100.0 - 1000.0) for i in range(5, 10)]
    expected = sum(0.1 * (500.0 - t) / t for t in passed if t < 500.0)
    assert controller.value == pytest.approx(expected)
    term.update(count)                                         # now 400% over the final budget
    assert controller.value == pytest.approx(expected + 0.1 * 4.0)
    controller.value = 2.0
    assert term.loss(count).item() == pytest.approx(2.0 * 4.0)
    assert term.log()["target"] == 100.0


def test_a_term_without_a_warm_up_keeps_its_target_and_does_not_log_it():
    from lsae.objectives.controllers import Fixed
    from lsae.objectives.objective import Count, Term

    term = Term(count="l0", target=16.0, sense=1, penalty="hinge", controller=Fixed(1.0))
    count = Count(ste=torch.full((4,), 20.0), hard=torch.full((4,), 20.0))
    term.loss(count), term.update(count)
    assert term.current_target() == 16.0 and "target" not in term.log()


def test_a_terms_target_can_also_come_down_by_a_constant_factor_per_step():
    from lsae.objectives.controllers import Fixed
    from lsae.objectives.objective import Count, Term

    term = Term(count="l0", target=100.0, sense=1, penalty="hinge", controller=Fixed(1.0),
                warmup_from=10000.0, warmup_steps=10, warmup_shape="geometric")
    count = Count(ste=torch.full((4,), 50.0), hard=torch.full((4,), 50.0))
    assert term.current_target() == 10000.0
    for _ in range(5):
        term.update(count)
    assert term.current_target() == pytest.approx(1000.0)      # halfway in ratio: the geometric mean of 10,000 and 100
    term.update(count)
    assert term.current_target() == pytest.approx(1000.0 * 10 ** -0.2)
    for _ in range(6):
        term.update(count)
    assert term.current_target() == 100.0


def test_the_shape_of_a_moving_target_comes_from_the_config_and_is_linear_unless_said():
    from lsae.build import build_objective
    from lsae.config import ObjectiveSection

    def built(warmup):
        term = {"count": "l0", "target": 100.0, "sense": "upper", "penalty": {"kind": "hinge", "rho": 0.0},
                "controller": {"kind": "fixed", "value": 1.0}, "target_warmup": warmup}
        return build_objective(ObjectiveSection.model_validate({"terms": [term]})).terms[0]

    count = Count(ste=torch.full((4,), 50.0), hard=torch.full((4,), 50.0))
    linear, geometric = built({"start": 10000.0, "steps": 10}), built({"start": 10000.0, "steps": 10, "shape": "geometric"})
    for _ in range(5):
        linear.update(count), geometric.update(count)
    assert linear.current_target() == pytest.approx(5050.0) and geometric.current_target() == pytest.approx(1000.0)
    with pytest.raises(ValueError):
        built({"start": 10000.0, "steps": 10, "shape": "exponential"})


# ------------------------------------------------------------------ a target held from both sides


def test_the_relative_penalty_is_the_coefficient_times_the_signed_relative_distance_from_the_target():
    from lsae.objectives import penalties

    count = torch.tensor([10.0, 14.0], requires_grad=True)             # mean 12 against a target of 16: a quarter under
    value = penalties.relative(count, coefficient=-2.0, target=16.0, sense=1)
    assert value.item() == pytest.approx(-2.0 * -0.25)
    value.backward()
    assert (count.grad < 0).all()                                      # a negative coefficient pays for more active units
    over = penalties.relative(torch.tensor([20.0, 28.0]), coefficient=3.0, target=16.0, sense=1)
    assert over.item() == pytest.approx(3.0 * 0.5)


def test_a_signed_multiplier_goes_below_zero_when_the_count_is_under_its_target():
    one_sided = PI(target=16.0, sense=1, step_size=1.0, proportional_gain=0.0)
    two_sided = PI(target=16.0, sense=1, step_size=1.0, proportional_gain=0.0, signed=True)
    for controller in (one_sided, two_sided):
        controller.update(8.0)                                         # half the target: violation -0.5
        controller.update(8.0)
    assert one_sided.value == 0.0 and two_sided.value == pytest.approx(-1.0)
    two_sided.update(32.0)
    assert two_sided.value == pytest.approx(0.0)


def test_a_term_with_a_signed_multiplier_pushes_the_count_towards_its_target_from_below_too():
    from lsae.build import build_objective
    from lsae.config import ObjectiveSection

    term = {"count": "l0", "target": 16.0, "sense": "upper", "penalty": {"kind": "relative"},
            "controller": {"kind": "pi", "step_size": 1.0, "proportional_gain": 0.0, "initial": 0.0, "signed": True}}
    objective = build_objective(ObjectiveSection.model_validate({"terms": [term]}))
    ste = torch.full((4,), 8.0, requires_grad=True)
    counts = {"l0": Count(ste=ste, hard=ste.detach())}
    objective.update(counts)                                           # under the target: the multiplier turns negative
    loss = objective.loss(counts)
    loss.backward()
    assert objective.terms[0].controller.value == pytest.approx(-0.5) and loss.item() == pytest.approx(0.25)
    assert (ste.grad < 0).all()                                        # so descent on the loss raises the count


def test_a_signed_multiplier_is_refused_with_a_one_sided_penalty():
    from lsae.config import ObjectiveSection

    term = {"count": "l0", "target": 16.0, "sense": "upper", "penalty": {"kind": "hinge", "rho": 0.0},
            "controller": {"kind": "pi", "step_size": 1.0, "proportional_gain": 0.0, "initial": 0.0, "signed": True}}
    with pytest.raises(ValueError, match="signed"):
        ObjectiveSection.model_validate({"terms": [term]})
    term["controller"]["signed"] = False
    assert ObjectiveSection.model_validate({"terms": [term]}).terms[0].controller.signed is False


# ------------------------------------------------ a coefficient on one count, driven by another


def test_a_term_can_weigh_one_count_while_its_controller_follows_another():
    """The sparsity coefficient rises while the error is under its target and falls while it is over."""
    controller = PI(target=0.2, sense=-1, step_size=0.1, proportional_gain=0.0, initial=0.5)
    objective = Objective([Term(count="l0", target=0.2, sense=-1, penalty="linear", controller=controller, driver="fvu")])
    l0 = Count(ste=torch.tensor([30.0, 50.0], requires_grad=True), hard=torch.tensor([30.0, 50.0]))

    under = {"l0": l0, "fvu": Count(ste=torch.tensor([0.1]), hard=torch.tensor([0.1]))}
    assert objective.loss(under).item() == pytest.approx(0.5 * 40.0)        # the penalty is on the count of latents
    objective.update(under)
    assert controller.value == pytest.approx(0.5 + 0.1 * 0.5)              # error at half its target: relative slack 0.5

    over = {"l0": l0, "fvu": Count(ste=torch.tensor([0.3]), hard=torch.tensor([0.3]))}
    objective.update(over)
    assert controller.value == pytest.approx(0.55 - 0.1 * 0.5)
    assert objective.log()["l0/violation"] == pytest.approx(-0.5)           # the violation logged is the driver's


def test_a_term_driven_by_a_count_that_is_not_reported_is_an_error():
    objective = Objective([Term(count="l0", target=0.2, sense=-1, penalty="linear",
                                controller=Fixed(1.0), driver="fvu")])
    l0 = Count(ste=torch.tensor([1.0]), hard=torch.tensor([1.0]))
    objective.loss({"l0": l0})
    with pytest.raises(KeyError, match="fvu"):
        objective.update({"l0": l0})


def test_the_driver_comes_from_the_config():
    from lsae.build import build_objective
    from lsae.config import ObjectiveSection

    section = ObjectiveSection.model_validate({"terms": [{
        "count": "l0", "target": 0.2, "sense": "lower", "penalty": {"kind": "linear"}, "driven_by": "fvu",
        "controller": {"kind": "pi", "step_size": 0.1, "proportional_gain": 0.0, "initial": 0.0}}]})
    assert build_objective(section).terms[0].driver == "fvu"
    plain = ObjectiveSection.model_validate({"terms": [{
        "count": "l0", "target": 16.0, "sense": "upper", "penalty": {"kind": "linear"},
        "controller": {"kind": "fixed", "value": 0.1}}]})
    assert build_objective(plain).terms[0].driver is None
