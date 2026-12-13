"""Write the config files for a test: ``python scripts/make_configs.py t1``, ``t2``, ``smoke`` or ``timing``.

Only runs that do not depend on another run's result are written here; see
``scripts/derive_configs.py`` for the rest.
"""

import argparse
from pathlib import Path

import yaml

from lsae.config import RunConfig
from lsae.experiments import followup, layerwise, onerun, qwen3, controller, crosslayer, dead, finetune, neuron_ablations, neurons, scale, screen, t1, t2, t3, t4, t5

GENERATORS = {"layerwise-quick": layerwise.quick_configs, "layerwise-fair": layerwise.fair_configs, "t1": t1.static_configs, "smoke": t1.smoke_configs, "timing": t1.timing_configs,
              "t2": t2.configs, "t1s": t1.supplement_configs, "t1-followup": lambda: t1.followup_configs() + t1.c_extension_configs(), "t3": t3.static_configs,
              "t3-pilot": t3.pilot_configs, "t3-extra": t3.extra_configs,
              "t3q": lambda: t3.static_configs(t3.QWEN) + t3.extra_configs(t3.QWEN),
              "t3q-pilot": lambda: t3.pilot_configs(t3.QWEN), "t4": t4.static_configs, "t4-pilot": lambda: t4.pilot_configs("J-dual") + t4.pilot_configs("J-dual-eq"),
              "t4-timing": t4.timing_configs, "t5": t5.static_configs,
              "screen-ref": screen.reference_configs, "screen-1": screen.stage1_configs,
              "screen-ref-long": screen.long_reference_configs, "screen-1b": screen.stage1b_configs, "screen-1c": screen.stage1c_configs, "screen-gthr": screen.global_threshold_configs,
              "screen-batch": screen.batch_configs, "controller": controller.configs, "finetune-pilot": finetune.pilot_configs, "high-l0": controller.high_l0_configs, "scale": scale.configs, "crosslayer": crosslayer.configs, "scale-high": scale.high_configs, "controller-averaged": controller.averaged_configs,
              "crosslayer-smoke": lambda: [crosslayer.smoke_config()], "dead-first": dead.first_wave_configs,
              "neurons-timing": neurons.timing_configs, "neurons-drift": neurons.drift_configs,
              "neurons-diag0": lambda: neurons.diagnosis_configs(0) + neurons.diagnosis_configs("check"),
              "neurons-diag2": lambda: neurons.diagnosis_configs(2, final_multiplier=neurons.finals_by_name("runs", "nq-M-dual-K35016-s42")["nq-M-dual-K35016-s42"]["objective"]["active"]["final"]),
              "onerun-step2": lambda: onerun.step2_configs(
                  good_multiplier=neurons.finals_by_name("runs", "nq-M-dual-lr0.01-K35016-s42")["nq-M-dual-lr0.01-K35016-s42"]["objective"]["active"]["final"],
                  worst_multiplier=__import__("torch").load("runs/nq-M-dual-snap-K35016-s42/snapshots/step-001500.pt", weights_only=True, map_location="cpu")["objective"][0]["value"]),
              "onerun-stA-seeds": lambda: onerun.stage_a_seed_configs([f for n, f in neurons.finals_by_name("runs").items() if neurons._NAME.fullmatch(n) and n.split("-")[0] in neurons.SETTINGS]),
              "onerun-fixes": onerun.fix_pilot_configs,
              "followup-item1": lambda: followup.item1_configs(list(neurons.finals_by_name("runs", "nq-*K35016-s*").values())),
              "followup-inst": followup.healthy_instrumented_configs,
              "qwen3-timing": qwen3.timing_configs, "qwen3-timing2": lambda: qwen3.timing_configs(tag="time2", settings=qwen3.SETTINGS[1:]), "qwen3-wave1": qwen3.wave1_configs,
              "qwen3-wave1b": lambda: qwen3.wave1b_configs(list(neurons.finals_by_name("runs", "nq[01][67]-*").values())),
              "qwen3-wave2": lambda: qwen3.wave2_configs(list(neurons.finals_by_name("runs", "nq[01][67]-*").values())),
              "followup-scale": lambda: followup.scale_configs([f for n, f in neurons.finals_by_name("runs").items() if neurons._NAME.fullmatch(n) and n.split("-")[0] in neurons.SETTINGS]),
              "onerun-inst": lambda: [onerun.instrumented_config()],
              "onerun-pilots": lambda: onerun.correction_pilot_configs({p.parent.name for p in __import__("pathlib").Path("runs").glob("*/final.json")}),
              "neurons-rate": neurons.rate_configs,
              "neurons-rate2": lambda: neurons.rate_configs(neurons.REMAINING_CELLS, momentum=False),
              "neurons-fair-pilots": neurons.fair_pilot_configs,
              "neurons-fair": lambda: neurons.fair_configs(list(neurons.finals_by_name("runs", "nq-*K35016-s42").values())),
              "neurons-joint": lambda: neurons.joint_configs(list(neurons.finals_by_name("runs").values())),
              "neurons-gate1": lambda: neurons.gate1_static_configs(neurons.t3_realloc("runs")),
              "neurons-gate2": lambda: neuron_ablations.configs(neurons.finals_by_name("runs", "t3-M-dual-*")),
              "neurons-qwen-ablations": lambda: neuron_ablations.configs(neurons.finals_by_name("runs", "t3q-M-dual-*"),
                                                                         neuron_ablations.QWEN)}


def write(config: dict, directory: Path) -> Path:
    RunConfig.model_validate(config)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{config['run']['name']}.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("test", choices=sorted(GENERATORS))
    parser.add_argument("--out", type=Path, default=Path("configs"))
    args = parser.parse_args()
    paths = [write(config, args.out / args.test) for config in GENERATORS[args.test]()]
    print(f"wrote {len(paths)} configs to {args.out / args.test}")


if __name__ == "__main__":
    main()
