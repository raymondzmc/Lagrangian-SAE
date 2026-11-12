"""Rules that set a penalty's coefficient over training.

A controller exposes ``value``, the coefficient used in the loss at the current step,
and ``update(mean_count)``, called once after each optimiser step with the batch-mean
hard count. Every controller records how many steps its coefficient spent at zero and
at its cap, which a constrained run cannot be read without.
"""


class Controller:
    cap: float | None = None

    def __init__(self, initial: float = 0.0):
        self.value = float(initial)
        self._steps = 0
        self._at_zero = 0
        self._at_cap = 0

    def update(self, mean_count: float) -> None:
        self._steps += 1
        self._at_zero += self.value == 0.0
        self._at_cap += self.cap is not None and self.value >= self.cap
        self._advance(float(mean_count))

    def _advance(self, mean_count: float) -> None:
        raise NotImplementedError

    def stats(self) -> dict:
        n = max(self._steps, 1)
        return {
            "steps": self._steps,
            "frac_at_zero": self._at_zero / n,
            "frac_at_cap": self._at_cap / n,
            "final": self.value,
        }

    def extra_log(self) -> dict:
        return {}

    def state(self) -> dict:
        return dict(vars(self))

    def load_state(self, state: dict) -> None:
        vars(self).update(state)


class Fixed(Controller):
    """A constant coefficient."""

    def __init__(self, value: float):
        super().__init__(initial=value)

    def _advance(self, mean_count: float) -> None:
        pass


class Ramp(Controller):
    """Linear warm-up from zero: ``value * min(1, step / warmup_steps)``.

    Same schedule as SAELens's CoefficientScheduler (sae_lens/training/optim.py).
    """

    def __init__(self, value: float, warmup_steps: int):
        self.final = float(value)
        self.warmup_steps = int(warmup_steps)
        super().__init__(initial=self.final if self.warmup_steps <= 0 else 0.0)

    def _advance(self, mean_count: float) -> None:
        if self.warmup_steps > 0:
            self.value = self.final * min(1.0, self._steps / self.warmup_steps)


class DualAscent(Controller):
    """The paper's multiplier update.

    ``ema <- gamma * ema + (1 - gamma) * L0`` and then
    ``alpha <- clamp(alpha + eta * (ema - k), 0, cap)``. The step uses the raw
    difference, not the relative one; the moving average starts at the target.
    For a floor (sense -1) the sign of the difference is reversed.
    """

    def __init__(self, target: float, sense: int, step_size: float, cap: float | None,
                 ema_momentum: float, initial: float = 0.0):
        super().__init__(initial=initial)
        self.target = float(target)
        self.sense = int(sense)
        self.step_size = float(step_size)
        self.cap = None if cap is None else float(cap)
        self.ema_momentum = float(ema_momentum)
        self.ema = float(target)

    def _advance(self, mean_count: float) -> None:
        self.ema = self.ema_momentum * self.ema + (1.0 - self.ema_momentum) * mean_count
        value = self.value + self.step_size * self.sense * (self.ema - self.target)
        value = max(value, 0.0)
        self.value = value if self.cap is None else min(value, self.cap)

    def extra_log(self) -> dict:
        return {"ema": self.ema}


class PI(Controller):
    """Uncapped proportional-integral update on the relative violation.

    ``alpha <- max(0, alpha + eta * g + kappa * (g - g_prev))`` with
    ``g = sense * (L0 - k) / k``. With ``kappa`` equal to the quadratic penalty
    coefficient this is gradient descent-ascent on the augmented Lagrangian
    (Ramirez and Lacoste-Julien, arXiv 2509.22500; Sohrabi et al., arXiv 2406.04558).

    ``signed`` drops the floor at zero: the multiplier of an equality constraint, which
    turns negative while the count is under its target.
    """

    def __init__(self, target: float, sense: int, step_size: float, proportional_gain: float,
                 initial: float = 0.0, signed: bool = False):
        super().__init__(initial=initial)
        self.target = float(target)
        self.sense = int(sense)
        self.step_size = float(step_size)
        self.proportional_gain = float(proportional_gain)
        self.signed = bool(signed)
        self.previous = None

    def _advance(self, mean_count: float) -> None:
        g = self.sense * (mean_count - self.target) / self.target
        previous = g if self.previous is None else self.previous
        value = self.value + self.step_size * g + self.proportional_gain * (g - previous)
        self.value = value if self.signed else max(0.0, value)
        self.previous = g
