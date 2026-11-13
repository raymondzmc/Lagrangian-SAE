"""Turn config sections into objects. The only place that knows which kind maps to which class."""

from lsae.config import ObjectiveSection, RunConfig
from lsae.data.activations import site_widths
from lsae.objectives.controllers import DualAscent, Fixed, PI, Ramp
from lsae.objectives.objective import Objective, Term
from lsae.trainables.clt import CrossLayerTranscoder
from lsae.trainables.dictionary import Dictionary
from lsae.trainables.mask import NeuronMask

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
                  proportional_gain=section.proportional_gain, initial=section.initial, signed=section.signed)
    raise ValueError(f"unknown controller {section.kind!r}")


def build_objective(section: ObjectiveSection) -> Objective:
    terms = []
    for term in section.terms:
        sense = SENSE[term.sense]
        terms.append(Term(
            count=term.count, target=term.target, sense=sense, penalty=term.penalty.kind,
            rho=getattr(term.penalty, "rho", 0.0),
            controller=build_controller(term.controller, term.target, sense),
            warmup_from=None if term.target_warmup is None else term.target_warmup.start,
            warmup_steps=0 if term.target_warmup is None else term.target_warmup.steps,
            warmup_shape="linear" if term.target_warmup is None else term.target_warmup.shape,
            driver=term.driven_by,
        ))
    return Objective(terms)


def build_trainable(cfg: RunConfig, model):
    section = cfg.trainable
    if section.kind == "dictionary":
        d_in, d_out = site_widths(model, cfg.site)
        return Dictionary(section, d_in=d_in, d_out=d_out)
    if section.kind == "neuron_mask":
        return NeuronMask(section, model, first_position=1 if cfg.data.drop_first_position else 0)
    if section.kind == "clt":
        if cfg.is_toy:
            return CrossLayerTranscoder(section, n_layers=model.n_layers, d_in=model.width, d_out=model.width)
        return CrossLayerTranscoder(section, n_layers=model.cfg.n_layers, d_in=model.cfg.d_model,
                                    d_out=model.cfg.d_model)
    raise ValueError(f"unknown trainable {section.kind!r}")
