"""Write the plan of 2026-11-17's configs that depend on its own finished runs: ``python scripts/derive_neurons.py``.

- gate 1: re-allocated top-k at 30% and 50% from the new learned runs; the greedy allocation at the move its pilots
  chose; both corrections at the rate their pilots chose (``neurons.gate1_derived_configs``);
- gate 2: the static gate at the rate its pilot chose; the fixed coefficient interpolated to K from the five-value
  sweep (``neuron_ablations.derived_configs``);
- gate 3, with ``--gate3``: Qwen2.5-1.5B with uniform top-k and the two best untrained arms on Qwen2.5-0.5B.

Configs already written are left as they are; a config is written only once its inputs exist. Output goes to
``configs/neurons-derived/`` (or ``configs/neurons-gate3/``).
"""

import argparse
from pathlib import Path

from make_configs import write

from lsae.experiments import neuron_ablations, neurons


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--gate3", action="store_true")
    args = parser.parse_args()
    by_name = neurons.finals_by_name(args.runs)
    finals = [f for name, f in by_name.items() if name.split("-")[0] in ("ng", "nq", "nq15")]
    t3_finals = {name: f for name, f in by_name.items() if name.startswith("t3-")}
    t3q_finals = {name: f for name, f in by_name.items() if name.startswith("t3q-")}
    if args.gate3:
        arms = neurons.gate3_arms(finals)
        made = [write(c, Path("configs/neurons-gate3")) for c in neurons.gate3_configs(arms, finals)]
        print(f"gate 3 arms {arms}; wrote {len(made)} configs to configs/neurons-gate3")
        return
    out = Path("configs/neurons-derived")
    configs = (neurons.gate1_derived_configs(finals) + neuron_ablations.derived_configs(finals, t3_finals)
               + neuron_ablations.derived_configs(finals, t3q_finals, neuron_ablations.QWEN))
    new = [c for c in configs if not (out / f"{c['run']['name']}.yaml").exists()]
    for c in new:
        write(c, out)
    print(f"{len(configs)} derived configs can be written; {len(new)} new written to {out}")
    for setting in (neurons.GPT2, neurons.QWEN):
        for k in neurons.budgets(setting):
            move = neurons.chosen_move(finals, setting.test, k)
            if move is not None:
                print(f"  {setting.test} K{k}: greedy move {move:g}")
        for share in neurons.CORRECTION_SHARES:
            k = neurons.budget(setting, share)
            lr = neurons.chosen_rate(finals, setting.test, k, "topk-uniform+rcorr", neurons.CORRECTION_RATES)
            if lr is not None:
                print(f"  {setting.test} K{k}: correction rate {lr:g}")
    lr = neurons.chosen_rate(finals, "ng", neuron_ablations.KS[0], "HC-static", neuron_ablations.HC_RATES)
    if lr is not None:
        print(f"  static gate rate {lr:g}")


if __name__ == "__main__":
    main()
