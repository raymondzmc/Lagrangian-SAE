"""The sparsity objective: a list of terms, each a penalty on a named count with its controller.

The thing being trained reports counts by name ("l0" for one dictionary; later
"l0/total" or "l0/layer1" for models with several sites). The objective knows nothing
else about it. One step is: ``loss(counts)`` before the optimiser step, using each
coefficient as it stands, then ``update(counts)`` after it.
"""

from dataclasses import dataclass, field

import torch

from lsae.objectives import penalties
from lsae.objectives.controllers import Controller


@dataclass
class Count:
    """A per-token count of active units, shape [tokens]."""

    ste: torch.Tensor  # carries the step estimator's gradient to the thresholds
    hard: torch.Tensor  # the same numbers without a graph


@dataclass
class Term:
    count: str
    target: float
    sense: int  # +1: the target is a budget; -1: it is a floor
    penalty: str  # "hinge" | "relative" | "linear" | "quadratic_target"
    controller: Controller
    rho: float = 0.0  # quadratic coefficient of the hinge
    warmup_from: float | None = None  # the target starts here and moves to ``target``
    warmup_steps: int = 0
    warmup_shape: str = "linear"  # "linear": by a constant amount per step; "geometric": by a constant factor
    # The count whose value the controller follows, when it is not the one the penalty is on: the
    # coefficient of a sparsity penalty that is adapted until the reconstruction error meets a target.
    driver: str | None = None
    _step: int = 0
    _last: dict = field(default_factory=dict, repr=False)

    def current_target(self) -> float:
        if self.warmup_from is None or self.warmup_steps <= 0:
            return self.target
        progress = min(1.0, self._step / self.warmup_steps)
        if progress >= 1.0:
            return self.target
        if self.warmup_shape == "geometric":
            return self.warmup_from * (self.target / self.warmup_from) ** progress
        if self.warmup_shape != "linear":
            raise ValueError(f"unknown shape of a moving target {self.warmup_shape!r}")
        return self.warmup_from + progress * (self.target - self.warmup_from)

    def loss(self, count: Count) -> torch.Tensor:
        coefficient = self.controller.value
        target = self.current_target()
        if self.penalty == "hinge":
            value = penalties.hinge(count.ste, coefficient, target, self.sense, self.rho)
        elif self.penalty == "relative":
            value = penalties.relative(count.ste, coefficient, target, self.sense)
        elif self.penalty == "linear":
            value = penalties.linear(count.ste, coefficient)
        elif self.penalty == "quadratic_target":
            value = penalties.quadratic_target(count.ste, coefficient, target)
        else:
            raise ValueError(f"unknown penalty {self.penalty!r}")
        self._last = {"coef": coefficient, "penalty": float(value.detach())}
        return value

    def update(self, count: Count, driver: Count | None = None) -> None:
        mean_count = float((count if driver is None else driver).hard.float().mean())
        target = self.current_target()
        if hasattr(self.controller, "target"):
            self.controller.target = target  # the controller chases the target as it stands this step
        self._last["violation"] = penalties.relative_violation(mean_count, target, self.sense)
        self.controller.update(mean_count)
        self._step += 1

    def log(self) -> dict:
        out = {"coef": self.controller.value}
        for key in ("penalty", "violation"):
            if key in self._last:
                out[key] = self._last[key]
        if self.warmup_from is not None:
            out["target"] = self.current_target()
        out.update(self.controller.extra_log())
        return out


class Objective:
    def __init__(self, terms: list[Term]):
        self.terms = list(terms)
        # a term's name in the log: its count, unless another term prices the same count (fixed-KL task, step 6), when
        # a term whose multiplier follows another count is named after both
        counts = [t.count for t in self.terms]
        for t in self.terms:
            t.name = t.count if counts.count(t.count) == 1 or t.driver is None else f"{t.count}_by_{t.driver}"

    def _named(self, name: str, counts: dict[str, Count]) -> Count:
        if name not in counts:
            raise KeyError(f"objective term needs count {name!r}; available: {sorted(counts)}")
        return counts[name]

    def _count(self, term: Term, counts: dict[str, Count]) -> Count:
        return self._named(term.count, counts)

    def loss(self, counts: dict[str, Count]) -> torch.Tensor:
        values = [term.loss(self._count(term, counts)) for term in self.terms]
        return torch.stack(values).sum() if values else torch.zeros(())

    def update(self, counts: dict[str, Count]) -> None:
        for term in self.terms:
            driver = None if term.driver is None else self._named(term.driver, counts)
            term.update(self._count(term, counts), driver)

    def log(self) -> dict:
        return {f"{term.name}/{key}": value for term in self.terms for key, value in term.log().items()}

    def summary(self) -> dict:
        return {term.name: {"target": term.target, **term.controller.stats()} for term in self.terms}

    def state(self) -> list[dict]:
        return [term.controller.state() for term in self.terms]

    def load_state(self, states: list[dict]) -> None:
        for term, state in zip(self.terms, states, strict=True):
            term.controller.load_state(state)
