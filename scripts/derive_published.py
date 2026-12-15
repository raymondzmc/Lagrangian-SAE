"""Write the configs of the published baselines (plans/2026-12-13-published-baselines.md) and each run's hypothesis:

    python scripts/derive_published.py checks      the full-size check -> configs/published-baselines-check/
    python scripts/derive_published.py a|b|c|d     a stage's runs -> configs/published-baselines/
    python scripts/derive_published.py e           the extra seeds of the arms that came close (reads runs/)
    python scripts/derive_published.py alone       the paper's top-k alone row at the four budgets, checkpoint kept, for its benchmarks
    python scripts/derive_published.py home        M3 as published at the Goodfire report's own three bands: a check, no table row
    python scripts/derive_published.py model il17|il8|il14    every run of the baselines on Qwen3-1.7B or Qwen3-8B -> configs/published-baselines-<test>/,
                                                   its full-size check, and M1 on one card against four (il17) -> configs/published-baselines-check/
    python scripts/derive_published.py fallback <run>    M1's one rerun at 3e-6, if that run diverged (reads its log)

Configs and hypotheses already written are left as they are.
"""

import argparse
import json
from pathlib import Path

from make_configs import write

from lsae.experiments import improve, published as P

OUT, CHECK = Path("configs/published-baselines"), Path("configs/published-baselines-check")

REFERENCE = {32: (0.5455, 0.4557), 64: (0.4310, 0.3632), 128: (0.3317, 0.2856), 256: (0.2539, 0.2252)}   # top-k + trained correction, the method: three-seed means

HYPOTHESES = {
    "alone": ("the paper's top-k alone row again (nothing trained, dropped neurons at their mean), at each budget and with its checkpoint kept",
              "A reference row of the published-baselines table, not a new arm: top-k alone was run at 64 and 128 a layer and never scored on the benchmarks.",
              ["at 64 and 128 a layer the test KL is the reported run's (2.6327 and 1.4917) to three decimals",
               "benchmark accuracy near chance at 32 a layer"]),
    "rank1": ("the correction gains the rank-1 term of Shabalin and Piotrowski's third form (our reading: per layer and sign, the sum of a trained p over the kept neurons of that sign, times a trained q)",
              "M2 of the published baselines. The re-mixing matrix and the bypass already do most of what a term that reads only which neurons are kept can add, so the term changes little.",
              ["test KL within 2% of top-k + trained correction at this count and seed ({topk:.4f} on the three-seed mean)",
               "the rank-1 output vectors stay small beside the offset: the term carries under 5% of what the layer writes",
               "the method stays lower (three-seed mean {method:.4f})"]),
    "distilled": ("no correction: top-k by |a| per token and layer with dropped neurons at zero, and every weight of the model trained on the KL from a frozen copy (the distillation stage of the Goodfire report's fine-tuning)",
                  "M1 of the published baselines. A masked MLP has no linear path round its kept neurons, which the correction's bypass gives the other arms; training every weight has to route that through attention and the kept neurons.",
                  ["starts as top-k alone with zero fill, far above top-k alone with mean fill",
                   "ends above top-k + trained correction ({topk:.4f}) and above the method ({method:.4f})",
                   "still improving at the last step (the rate does not decay)"]),
    "band": ("the percentile-band mask of the Goodfire report in place of top-k, as published: nothing trained, no correction",
             "M3 (P) of the published baselines. The bands were never trained, and a band symmetric in percentile spends half a skewed neuron's budget on its weak side.",
             ["the count with every layer masked is above K before any rescaling",
              "at exactly K the KL is far above every arm with a trained correction, and below top-k alone (2.63 at 64 a layer)"]),
    "band_corrected": ("the percentile-band mask of the Goodfire report in place of top-k, with the trained correction at the tuned arm's settings (our pairing)",
                       "M3 (C) of the published baselines. A fixed mask that keeps every neuron equally often is a worse selection than a magnitude cut-off, and the correction makes up part of that.",
                       ["test KL about where top-k + trained correction is ({topk:.4f}), above the fixed cut-off and the method ({method:.4f})",
                        "the count drifts above K while the correction trains, as the fixed cut-off's did"]),
}


def arm_of(config: dict) -> str:
    kind, trainable = config["trainable"]["mask"]["kind"], config["trainable"]
    if config["run"]["arm"].startswith("topk-alone"):
        return "alone"
    if kind == "band":
        return "band_corrected" if trainable.get("correction") else "band"
    return "distilled" if trainable.get("train") == "weights" else "rank1"


def hypothesis(config: dict) -> str:
    arm = arm_of(config)
    count = round(config["eval"]["matched"]["target_l0"]) // improve.SETTINGS[P.TEST].n_layers
    seed = config["run"]["seed"]
    change, why, predictions = HYPOTHESES[arm]
    topk, method = REFERENCE[count]
    lines = "\n".join("- " + p.format(topk=topk, method=method) for p in predictions)
    return (f"---\nparent: {P.name('tuned', count, seed)}\nchange: {change}\nbaseline: {P.name('tuned', count, seed)}\n"
            f"mask_alone: none\nprevious_best: {P.name('method', count, seed)}\n---\n## Hypothesis\n\n{why}\n\n## Predictions\n\n{lines}\n")


LARGER = {"rank1": "within 2% of this model's top-k + trained correction on the three-seed mean, as on Qwen3-0.6B (within 0.6% there)",
          "distilled": "near this model's top-k + trained correction (Qwen3-0.6B: 7% above it at 32 a layer, 4% below at 256) and above the method",
          "band": "worse than top-k alone at this budget, as on Qwen3-0.6B",
          "band_corrected": "10% to 20% above this model's top-k + trained correction (Qwen3-0.6B: 12% to 17%) and above the method",
          "alone": "far above every trained arm; a reference row"}


def larger_hypothesis(config: dict, arm: str, test: str) -> str:
    """A run of the baselines on a larger model: the same change as on Qwen3-0.6B, and what that model's result
    predicts for this one."""
    count = round(config["eval"]["matched"]["target_l0"]) // improve.SETTINGS[test].n_layers
    seed = config["run"]["seed"]
    change = HYPOTHESES[arm][0]
    return (f"---\nparent: {P.name('tuned', count, seed, test)}\nchange: {change}\nbaseline: {P.name('tuned', count, seed, test)}\n"
            f"mask_alone: none\nprevious_best: {P.name('method', count, seed, test)}\n---\n## Hypothesis\n\n"
            f"The published baselines carried from Qwen3-0.6B to {P.MODEL[test]}: the same arm, built from this model's tuned top-k + trained correction run.\n\n"
            f"## Predictions\n\n- {LARGER[arm]}\n")


def emit(configs: list[dict], out: Path, runs: Path, hypotheses: bool = True) -> None:
    written = 0
    for config in configs:
        path = out / f"{config['run']['name']}.yaml"
        if not path.exists():
            write(config, out)
            written += 1
        note = runs / config["run"]["name"] / "hypothesis.md"
        if hypotheses and not note.exists():
            note.parent.mkdir(parents=True, exist_ok=True)
            note.write_text(hypothesis(config))
    print(f"{len(configs)} configs for {out} ({written} new)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", choices=["checks", "a", "b", "c", "d", "e", "alone", "home", "fallback", "model"])
    parser.add_argument("run", nargs="?", help="with fallback: the M1 run to test; with model: il17, il8 or il14")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()
    if args.what == "model":
        test = args.run
        for arm, configs in P.model_configs(test).items():
            emit(configs, Path(f"configs/published-baselines-{test}"), args.runs, hypotheses=False)
            for config in configs:
                note = args.runs / config["run"]["name"] / "hypothesis.md"
                if not note.exists():
                    note.parent.mkdir(parents=True, exist_ok=True)
                    note.write_text(larger_hypothesis(config, arm, test))
        emit(P.model_checks(test) + (P.spread_check() if test == "il17" else []), CHECK, args.runs, hypotheses=False)
    elif args.what == "checks":
        emit(P.checks(), CHECK, args.runs, hypotheses=False)
    elif args.what == "alone":
        emit(P.alone_configs(), OUT, args.runs)
    elif args.what == "home":
        emit(P.home_configs(), CHECK, args.runs, hypotheses=False)
    elif args.what in "abcd":
        emit({"a": P.stage_a, "b": P.stage_b, "c": P.stage_c, "d": P.stage_d}[args.what](), OUT, args.runs)
    elif args.what == "e":
        verdicts = {arm: P.close(args.runs, arm) for arm in ("distilled", "band_corrected")}
        for verdict in verdicts.values():
            print(json.dumps(verdict))
        emit(P.stage_e(verdicts["distilled"]["close"], verdicts["band_corrected"]["close"]), OUT, args.runs)
    else:
        rows = [json.loads(line) for line in (args.runs / args.run / "metrics.jsonl").read_text().splitlines() if line.strip()]
        if not P.diverged(rows):
            print(f"{args.run} did not diverge by the brief's test: no rerun")
            return
        config = json.loads(json.dumps(__import__("yaml").safe_load((args.runs / args.run / "config.yaml").read_text())))
        count = round(config["eval"]["matched"]["target_l0"]) // improve.SETTINGS[P.TEST].n_layers
        emit([P.distilled(count, config["run"]["seed"], P.FALLBACK_RATE)], OUT, args.runs)


if __name__ == "__main__":
    main()
