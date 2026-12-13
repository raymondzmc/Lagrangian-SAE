"""Write the improvement loop's configs (plans/archive/2026-11-27-improvement-loop.md): ``python scripts/derive_improve.py <what>``.

``check``: the full-size check (100 steps of three arms with the probe) -> configs/improve-check/
``round1``: the diagnosis -> configs/improve-r1/
``round2``: selections that start at magnitude ranking, the joint arm retuned, twice the steps -> configs/improve-r2/
``setup1``: Amendment 1, part B, first wave (noise, batch level, the mask's rate, the bypass check) -> configs/improve-b1/
``curves``: part B4, both arms at three rates and three budgets on the extended token file (8 contexts an update, the
thresholds at 0.1, as wave 1 chose), and B3's further run of the larger batch -> configs/improve-b4/
``long``: B4's last leg, both arms at two rates reading the whole pool of 297,000 contexts once -> configs/improve-b4-long/
``references``: the two existing arms at 128 a layer (three rates), seeds 0 and 1 at 64, and 32 and 256 -> configs/improve-ref/
``round3``: the candidates at 64 a layer on part B's set-up -> configs/improve-r3/
``round4``: the cut-off thresholds on more seeds and counts; the half-batch check -> configs/improve-r4/
``round5``: single changes to the kept form at 128 a layer; the two-sided count at 64; the kept form at 160,000 contexts -> configs/improve-r5/
``round6``: the kernel's width 0.5 on more seeds and counts, 1.0 at 128, two combinations, the frozen-threshold ablation -> configs/improve-r6/
``edges``: the baseline's seeds 0 and 1 at 32 and 256 a layer
``reference-e``: Amendment 2's reference without the correction (the frozen form, the earlier mask alone, top-k alone)
``frozen17``: the frozen form on Qwen3-1.7B on the four rates of the correction
``cutoff06``, ``cutoff17``: Amendment 2's variable-count baseline (untrained cut-off per layer with the trained correction)
``check17``, ``setup17``: Qwen3-1.7B, the full-size check and the baseline's set-up (rates at 64 and 128 a layer, the data-order pair)
``published``: fixed-KL task (3 Dec), step 4: top-k + trained correction as published -> configs/fixedkl-pub/
Configs already written are left as they are.
"""

import argparse
from pathlib import Path

from make_configs import write

from lsae.experiments import improve

WHAT = {"check": ("configs/improve-check", lambda runs: improve.timing_configs()),
        "round1": ("configs/improve-r1", lambda runs: improve.round1_configs(runs)),
        "round2": ("configs/improve-r2", lambda runs: improve.round2_configs(runs)),
        "check2": ("configs/improve-check2", lambda runs: improve.check2_configs(runs)),
        "setup1": ("configs/improve-b1", lambda runs: improve.setup_wave1()),
        "curves": ("configs/improve-b4", lambda runs: improve.curves_configs(1, 0.1) + [improve.level_check_config()]),
        "long": ("configs/improve-b4-long", lambda runs: improve.long_curves_configs(1, 0.1)),
        "references": ("configs/improve-ref", lambda runs: improve.reference_configs(1, 0.1)),
        "round3": ("configs/improve-r3", lambda runs: improve.round3_configs()),
        "round4": ("configs/improve-r4", lambda runs: improve.round4_configs()),
        "round5": ("configs/improve-r5", lambda runs: improve.round5_configs()),
        "round6": ("configs/improve-r6", lambda runs: improve.round6_configs()),
        "check17": ("configs/improve-check17", lambda runs: improve.check17_configs()),
        "setup17": ("configs/improve-b17", lambda runs: improve.setup17_configs()),
        "edges": ("configs/improve-r7", lambda runs: improve.edge_baselines()),
        "cutoff06": ("configs/improve-cutoff", lambda runs: improve.cutoff06_configs()),
        "cutoff17": ("configs/improve-cutoff17", lambda runs: improve.cutoff17_configs()),
        "reference-e": ("configs/improve-e", lambda runs: improve.reference_configs_e()),
        "frozen17": ("configs/improve-d17", lambda runs: improve.frozen17_configs()),
        "topk17": ("configs/improve-d17", lambda runs: improve.topk17_rest()),
        "frozen17-rest": ("configs/improve-d17", lambda runs: improve.frozen17_rest()),
        "tracked17-rest": ("configs/improve-cutoff17", lambda runs: improve.tracked17_rest()),
        "long06": ("configs/improve-f", lambda runs: improve.long_configs("il06")),
        "long17": ("configs/improve-f", lambda runs: improve.long_configs("il17")),
        "ablation17": ("configs/improve-f", lambda runs: improve.ablation17_configs()),
        "tracked06-128": ("configs/improve-cutoff", lambda runs: improve.tracked06_seeds_128()),
        "edges06": ("configs/improve-edges", lambda runs: improve.edge_seeds("il06")),
        "edges17": ("configs/improve-edges", lambda runs: improve.edge_seeds("il17")),
        "again06": ("configs/improve-ck", lambda runs: improve.again_with_checkpoints("il06")),
        "again17": ("configs/improve-ck", lambda runs: improve.again_with_checkpoints("il17")),
        "mib-model": ("configs/improve-mib", lambda runs: improve.mib_model_configs()),
        "probing-512": ("configs/improve-p512", lambda runs: improve.probing_512()),
        "published": ("configs/fixedkl-pub", lambda runs: improve.published_configs()),
        "published-check": ("configs/fixedkl-check", lambda runs: improve.published_check()),
        "pilot1": ("configs/fixedkl-pilot", lambda runs: improve.pilot_configs(1)),
        "pilot2": ("configs/fixedkl-pilot", lambda runs: improve.pilot_configs(2)),
        "pilot-followup": ("configs/fixedkl-pilot", lambda runs: improve.pilot_followup()),
        "pilot17": ("configs/fixedkl-pilot", lambda runs: improve.pilot17()),
        "fixedkl-extra": ("configs/fixedkl-extra", lambda runs: improve.fixedkl_extra()),
        "published-seeds": ("configs/fixedkl-pub", lambda runs: improve.published_seeds()),
        "repair-small": ("configs/repair", lambda runs: improve.repair_small()),
        "repair-8b": ("configs/repair", lambda runs: improve.repair_cluster()),
        "tracked06": ("configs/improve-cutoff", lambda runs: improve.tracked06_configs()),
        "tracked17": ("configs/improve-cutoff17", lambda runs: improve.tracked17_configs())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", choices=sorted(WHAT))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()
    folder, build = WHAT[args.what]
    configs = build(args.runs)
    new = [c for c in configs if not (Path(folder) / f"{c['run']['name']}.yaml").exists()]
    for c in new:
        write(c, Path(folder))
    print(f"{len(configs)} configs; {len(new)} new written to {folder}")
    for c in configs:
        print(" ", c["run"]["name"])


if __name__ == "__main__":
    main()
