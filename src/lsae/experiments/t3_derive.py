"""T3 configs whose values come from finished runs, so no number is typed by hand.

- The learned mask (``M-dual``) takes its multiplier step and learning rate from a pilot.
  A pilot qualifies when, over the second half of its run, the mean number of active
  neurons is within 2% of the budget and its standard deviation is at most 5% of the
  budget (no oscillation); among those, the lowest KL on the validation split wins.
  Nothing is chosen until every pilot has finished.
- ``M-fixed-x{m}``: a constant coefficient per active neuron, m times what the multiplier
  of the ``M-dual`` run with the same budget and seed implies (its mean over the last 10% of
  steps, divided by the budget).
- ``topk-realloc``: per-layer top-k with each layer's k set to that run's per-layer average.
- If a learned mask ends outside the range of sparsities the uniform baseline was run at,
  one more uniform run is added on the far side, so the comparison stays an interpolation.
"""

import json
import math
import statistics
from pathlib import Path

from lsae.experiments import t3

PILOT_TOLERANCE = 0.02
OSCILLATION_TOLERANCE = 0.05
FIXED_FACTORS = {"M-fixed-x0.5": 0.5, "M-fixed-x1": 1.0, "M-fixed-x2": 2.0}


def _final(runs: Path, name: str) -> dict | None:
    path = runs / name / "final.json"
    return json.loads(path.read_text()) if path.exists() else None


def choose_pilot(runs_dir: str | Path, setting: t3.Setting = t3.GPT2) -> tuple[dict | None, list[str]]:
    runs = Path(runs_dir)
    budget, seed = setting.budgets[1], t3.SEEDS[0]
    quality = {}
    for eta, lr in t3.PILOTS:
        name = f"{setting.test}-M-pilot-eta{eta:g}-lr{lr:g}-K{budget}-s{seed}"
        final = _final(runs, name)
        if final is None:
            return None, []
        counts = [json.loads(line)["active"] for line in (runs / name / "metrics.jsonl").read_text().splitlines()]
        tail = counts[len(counts) // 2:]
        quality[eta, lr] = (abs(statistics.fmean(tail) - budget) / budget, statistics.pstdev(tail) / budget,
                            final["eval"]["kl"])
    on_budget = {key: q for key, q in quality.items() if q[0] <= PILOT_TOLERANCE and q[1] <= OSCILLATION_TOLERANCE}
    if on_budget:
        eta, lr = min(on_budget, key=lambda key: (on_budget[key][2], on_budget[key][1]))
        why = "lowest validation KL among the pilots that held the budget within 2% without oscillating"
    else:
        eta, lr = min(quality, key=lambda key: quality[key][0])
        why = "no pilot was within 2% of the budget; this one came closest"
    table = "; ".join(f"eta{e:g}-lr{l:g}: off by {q[0]:.1%}, oscillation {q[1]:.1%}, KL {q[2]:.3f}"
                      for (e, l), q in quality.items())
    note = f"{setting.test} learned mask: chose eta{eta:g}-lr{lr:g} ({why}). Pilots: {table}"
    return {"step_size": eta, "proportional_gain": 10 * eta, "lr": lr}, [note]


def dual_configs(runs_dir: str | Path, setting: t3.Setting = t3.GPT2) -> list[dict]:
    chosen, _ = choose_pilot(runs_dir, setting)
    if chosen is None:
        return []
    return [t3.config("M-dual", budget, seed, setting=setting, **chosen) for budget in setting.budgets for seed in t3.SEEDS]


def from_dual(runs_dir: str | Path, setting: t3.Setting = t3.GPT2) -> tuple[list[dict], list[str]]:
    runs = Path(runs_dir)
    chosen, notes = choose_pilot(runs, setting)
    if chosen is None:
        return [], []
    configs = []
    for budget in setting.budgets:
        low, high = t3.neighbours(budget, setting)
        for seed in t3.SEEDS:
            final = _final(runs, f"{setting.test}-M-dual-K{budget}-s{seed}")
            if final is None:
                continue
            multiplier = final["objective"]["active"]["mean_last_10pct"]
            for arm, factor in FIXED_FACTORS.items():
                configs.append(t3.config(arm, budget, seed, coefficient=factor * multiplier / budget, lr=chosen["lr"],
                                         setting=setting))
            per_layer = final["eval"]["active_per_layer"]
            realised = final["eval"]["active"]
            configs.append(t3.config("topk-realloc", budget, seed, setting=setting,
                                     per_layer=t3.round_allocation(per_layer, total=round(realised))))
            if not low <= realised <= high:
                step = setting.n_layers
                size = math.ceil(realised / step) * step if realised > high else math.floor(realised / step) * step
                configs.append(t3.config("topk-uniform", size, seed, setting=setting))
                notes.append(f"M-dual K{budget}-s{seed} ended at {realised:.0f} active neurons, outside the uniform "
                             f"baseline's {low} to {high}; a uniform run at {size} is added so that it is bracketed")
    return configs, notes
