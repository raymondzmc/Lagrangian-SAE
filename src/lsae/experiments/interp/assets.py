"""Which run is which arm, an arm at exactly its count, and the method scaled to a baseline's KL.

Arms: ``method``, ``topk`` (top-k + trained correction, tuned), ``cutoff`` (tracked cut-off + trained correction),
``m2`` (top-k with the rank-1 term), ``band`` (M3 (C): the percentile band + trained correction). Conditions of a seed,
by key:

- ``<arm>@<count>``: the arm's run at that count, scored at exactly the count (as ``scripts/behaviour.py`` sets it).
- ``method=<baseline>@128``: the method's 128 run with every threshold times one common factor, solved on validation
  rows so that its validation KL equals the baseline's at 128 (the registered equal-KL comparison).
- ``shuffled@128``: the method's 128 run with its thresholds permuted within each layer and the count set again (a
  control: what the learned assignment of thresholds to neurons adds).

Several conditions can share one loaded mask; ``Arm.ready()`` puts the condition's scales on it and returns it.
"""

import copy
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from lsae.evaluation.mask import evaluate_mask, mask_budget, solve_layer_scales, solve_mask_scale
from lsae.experiments import improve, published as P
from lsae.run import load_run

MODELS = {"il06": "Qwen/Qwen3-0.6B", "il17": "Qwen/Qwen3-1.7B"}
COUNTS = (64, 128)
MATCHED_AT = 128
BASELINES = ("topk", "cutoff", "m2", "band")
PUBLISHED_KEY = {"method": "method", "topk": "tuned", "m2": "rank1", "band": "band_corrected"}
# the tracked cut-off's tuned rate at each count (the reported runs: 1e-4 at 64 and 3e-5 at 128 a layer on both models)
CUTOFF_RATE = {64: "0.0001", 128: "3e-05"}
KL_TOLERANCE = 0.002          # relative: how close the scaled method's validation KL is brought to the baseline's


def candidates(test: str, arm: str, count: int, seed: int) -> list[str]:
    """The reported run of an arm, then its repeat that kept a checkpoint."""
    k = improve.k_for(test, count)
    if arm == "cutoff":
        first = f"{test}-cutoff-track-rcorr-fresh-b1-lr{CUTOFF_RATE[count]}-K{k}-s{seed}"
    else:
        first = P.name(PUBLISHED_KEY[arm], count, seed, test)
    return [first, first.replace(f"-K{k}-", f"-ck-K{k}-")]


def find(test: str, arm: str, count: int, seed: int, runs: Path = Path("runs")) -> Path | None:
    for name in candidates(test, arm, count, seed):
        if (runs / name / "checkpoint.pt").exists() and (runs / name / "config.yaml").exists():
            return runs / name
    return None


@dataclass
class Arm:
    key: str
    run: Path
    cfg: object
    first: int
    gate_scale: float
    layer_scales: list[float] | None
    _mask: object

    def ready(self):
        """The arm's mask with this condition's scales on it."""
        self._mask.gate_scale = self.gate_scale
        if self.layer_scales is not None:
            self._mask.layer_scale = torch.tensor(self.layer_scales, dtype=torch.float64)
        return self._mask

    @property
    def n_layers(self) -> int:
        return self._mask.n_layers

    @property
    def n_neurons(self) -> int:
        return self._mask.n_neurons


def at_count(run: Path, model, key: str) -> Arm:
    """A run's mask at exactly its count: the scale of its matched evaluation if ``final.json`` has it (solved on
    validation rows), else solved here the same way."""
    cfg, store, _, mask = load_run(run, model)
    first = 1 if cfg.data.drop_first_position else 0
    target = mask_budget(cfg)
    matched = {}
    if (run / "final.json").exists():
        matched = json.loads((run / "final.json").read_text()).get("eval_matched") or {}
    reuse = "gate_scale" in matched and cfg.eval.matched is not None and cfg.eval.matched.split == "val"
    rows = store.rows(cfg.data.val)[:cfg.eval.matched.contexts]
    if cfg.trainable.mask.kind == "band":
        if reuse and "layer_scales" in matched:
            scales = matched["layer_scales"]
        else:
            scales = solve_layer_scales(model, mask, rows, cfg.eval.batch_contexts, first, target / mask.n_layers)["layer_scales"]
        return Arm(key, run, cfg, first, 1.0, list(scales), mask)
    if reuse:
        scale = matched["gate_scale"]
    else:
        with torch.no_grad():
            scale = solve_mask_scale(model, mask, rows, cfg.eval.batch_contexts, first, target)["gate_scale"]
    return Arm(key, run, cfg, first, float(scale), None, mask)


@torch.no_grad()
def kl_of(model, arm: Arm, rows: np.ndarray) -> dict:
    """An arm's KL to the unmodified model and its count on ``rows``."""
    mask = arm.ready()
    device = str(mask.baseline.device)
    r = evaluate_mask(model, mask, rows, arm.cfg.eval.batch_contexts, bool(arm.first), device)
    return {"kl": r["kl"], "active": r["active"]}


@torch.no_grad()
def match_kl(model, arm: Arm, rows: np.ndarray, target: float, tolerance: float = KL_TOLERANCE, max_steps: int = 30) -> dict:
    """The common factor on a threshold mask's thresholds at which its KL on ``rows`` is ``target``: bisection on the
    log of the factor (a larger factor keeps fewer neurons and the KL rises). The arm is left as it was."""
    mask = arm._mask
    if mask.cfg.mask.kind != "threshold":
        raise ValueError("only a threshold mask has thresholds to scale")
    before = arm.gate_scale

    def at(scale: float) -> dict:
        arm.gate_scale = scale
        return kl_of(model, arm, rows)

    try:
        low = high = before            # the KL is under the target at ``low`` and at or over it at ``high``
        for _ in range(30):
            if at(low)["kl"] < target:
                break
            low /= 1.5
        for _ in range(30):
            if at(high)["kl"] >= target:
                break
            high *= 1.5
        scale, read = high, at(high)
        for _ in range(max_steps):
            if abs(read["kl"] - target) <= tolerance * target:
                break
            scale = (low * high) ** 0.5
            read = at(scale)
            if read["kl"] < target:
                low = scale
            else:
                high = scale
        return {"gate_scale": scale, **read, "target": target}
    finally:
        arm.gate_scale = before


def shuffled(arm: Arm, seed: int = 0) -> Arm:
    """A copy of a threshold arm with its thresholds permuted within each layer (its correction and everything else as
    trained). The caller sets its count again."""
    mask = copy.deepcopy(arm._mask)
    if mask.cfg.mask.kind != "threshold" or mask.threshold.shape[-1] != mask.n_neurons:
        raise ValueError("a control for a mask with one threshold a neuron")
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for layer in range(mask.n_layers):
            order = torch.randperm(mask.n_neurons, generator=generator).to(mask.threshold.device)
            mask.threshold[layer] = mask.threshold[layer][order]
    mask.use_averaged = False      # every arm here is scored at its last thresholds, as ``scripts/behaviour.py`` scores it
    return Arm("shuffled", arm.run, arm.cfg, arm.first, arm.gate_scale, None, mask)


def conditions(test: str, seed: int, model, runs: Path = Path("runs"), control: bool = True, solved: dict | None = None) -> tuple[dict, dict]:
    """Every condition of a seed whose run has a checkpoint, and the record of how each was set (run, scales, the
    validation KL and count of the equal-KL pairs). ``solved`` (a record made earlier) is reused in place of solving
    again, so a measure's job sets every arm exactly as the preparation did."""
    arms, record = {}, {}
    for count in COUNTS:
        for arm in ("method",) + BASELINES:
            run = find(test, arm, count, seed, runs)
            if run is None:
                continue
            key = f"{arm}@{count}"
            arms[key] = at_count(run, model, key)
            record[key] = {"run": run.name, "gate_scale": arms[key].gate_scale, "layer_scales": arms[key].layer_scales}
    method = arms.get(f"method@{MATCHED_AT}")
    if method is None:
        return arms, record
    store_rows = None
    for baseline in BASELINES:
        base = arms.get(f"{baseline}@{MATCHED_AT}")
        if base is None:
            continue
        key = f"method={baseline}@{MATCHED_AT}"
        if solved is not None and key in solved:
            record[key] = solved[key]
        else:
            if store_rows is None:
                from lsae.run import _token_store

                cfg = method.cfg
                store_rows = _token_store(cfg)[0].rows(cfg.data.val)[:cfg.eval.matched.contexts]
            target = kl_of(model, base, store_rows)
            found = match_kl(model, method, store_rows, target["kl"])
            record[key] = {"run": method.run.name, "gate_scale": found["gate_scale"], "layer_scales": None,
                           "validation_kl": found["kl"], "validation_active": found["active"],
                           "baseline_validation_kl": target["kl"], "baseline_validation_active": target["active"]}
        arms[key] = Arm(key, method.run, method.cfg, method.first, float(record[key]["gate_scale"]), None, method._mask)
    if control:
        key = f"shuffled@{MATCHED_AT}"
        ctrl = shuffled(method, seed)
        ctrl.key = key
        if solved is not None and key in solved:
            ctrl.gate_scale = float(solved[key]["gate_scale"])
            record[key] = solved[key]
        else:
            cfg = method.cfg
            if store_rows is None:
                from lsae.run import _token_store

                store_rows = _token_store(cfg)[0].rows(cfg.data.val)[:cfg.eval.matched.contexts]
            with torch.no_grad():
                found = solve_mask_scale(model, ctrl._mask, store_rows, cfg.eval.batch_contexts, ctrl.first, mask_budget(cfg))
            ctrl.gate_scale = float(found["gate_scale"])
            record[key] = {"run": method.run.name, "gate_scale": ctrl.gate_scale, "layer_scales": None,
                           "validation_active": found["active"], "thresholds": "permuted within each layer"}
        arms[key] = ctrl
    return arms, record
