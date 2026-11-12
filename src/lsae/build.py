"""Turn config sections into objects. The only place that knows which kind maps to which class."""

from lsae.config import DictionarySection, ObjectiveSection
from lsae.objectives.controllers import DualAscent, Fixed, PI, Ramp
from lsae.objectives.objective import Objective, Term
from lsae.trainables.dictionary import Dictionary

SENSE = {"upper": 1, "lower": -1}


def build_controller(section, target: float, sense: int):
    if section.kind == "fixed":
        return Fixed(value=section.value)
    if section.kind == "ramp":
        return Ramp(value=section.value, warmup_steps=section.warmup_steps)
    if section.kind == "dual_ascent":
        return DualAscent(target=target, sense=sense, step_size=section.step_size, cap=section.cap,
                          ema_momentum=section.ema_momentum, initial=section.initial)
    if section.kind == "pi":
        return PI(target=target, sense=sense, step_size=section.step_size,
                  proportional_gain=section.proportional_gain, initial=section.initial)
    raise ValueError(f"unknown controller {section.kind!r}")


def build_objective(section: ObjectiveSection) -> Objective:
    terms = []
    for term in section.terms:
        sense = SENSE[term.sense]
        terms.append(Term(
            count=term.count, target=term.target, sense=sense, penalty=term.penalty.kind,
            rho=getattr(term.penalty, "rho", 0.0),
            controller=build_controller(term.controller, term.target, sense),
        ))
    return Objective(terms)


def build_trainable(section: DictionarySection, d_in: int, d_out: int):
    if section.kind == "dictionary":
        return Dictionary(section, d_in=d_in, d_out=d_out)
    raise ValueError(f"unknown trainable {section.kind!r}")
