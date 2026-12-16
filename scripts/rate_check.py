"""Qwen3-8B's rate, checked by rule (15 Dec): no hand reads a number.

    python scripts/rate_check.py [--runs runs] [--emit DIR]

Qwen3-8B's one correction rate (3e-5) was carried from Qwen3-1.7B. The check: each of the three main arms (Top-k +
Correction, Tracked Cut-off, Lagrangian Mask) at 64 neurons a layer on seed 42, at 1e-5, 3e-5 and 1e-4, everything
else the main table's recipe. The rule, fixed before the runs:

1. An arm's score at a rate is its KL on the validation contexts at exactly K (``validation_at_k.kl`` of its
   ``final.json``); the test contexts are not read.
2. An arm keeps 3e-5 unless another rate is lower by more than the one-run noise line (1.4%).
3. If an arm moves, all 12 of its Qwen3-8B main-table cells are owed at the new rate; ``--emit DIR`` writes their
   configs, and the table must not show that arm's 3e-5 runs.

Prints the table and one verdict line per arm; exits 0 when every arm keeps its rate, 3 when one moves, 2 when a run
is missing. The search is apart from the main table: none of its runs is a main-table cell except the 3e-5 ones.
"""

import argparse
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lsae.experiments import improve, published as P  # noqa: E402

TEST, COUNT, SEED = "il8", 64, 42
RATES = (1e-5, 3e-5, 1e-4)
NOISE = 0.014
KEYS = {"tuned": "topk-rcorr", "cutoff": "cutoff-track", "method": "joint-cut-track"}


def candidates(arm: str, rate: float) -> list[str]:
    """The run of an arm at a rate: at the main table's rate its main-table cell, then the run that cell repeats."""
    if rate == improve.LARGE_RATE[TEST]:
        config, first = P.main_cell(TEST, arm, COUNT, SEED)
        return [config["run"]["name"]] + ([first] if first else [])
    runs = improve.large_configs(TEST, P.LARGE_CONTEXTS, (SEED,), (COUNT,), rate=rate, recipe="stable")
    return [next(c["run"]["name"] for c in runs if c["run"]["arm"].startswith(KEYS[arm]))]


def score(runs: Path, names: list[str]) -> float | None:
    for name in names:
        for file in ("final.json", "cluster-final.json"):
            path = runs / name / file
            if path.exists():
                final = json.loads(path.read_text())
                if "validation_at_k" in final:
                    return float(final["validation_at_k"]["kl"])
    return None


def decide(scores: dict[float, float]) -> float:
    """Rule 2: the main table's rate, unless another is lower by more than the noise line (then the lowest)."""
    kept = improve.LARGE_RATE[TEST]
    best = min(scores, key=scores.get)
    return best if scores[best] < scores[kept] * (1 - NOISE) else kept


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--emit", type=Path, default=None)
    args = parser.parse_args()
    print(f"### {P.MODEL[TEST]}: the correction's rate, {COUNT} neurons a layer, seed {SEED} (validation KL at exactly K)\n")
    print("| Arm | " + " | ".join(f"{rate:g}" for rate in RATES) + " | Rate kept | Verdict |")
    print("|---|" + "---|" * (len(RATES) + 2))
    missing, moved = False, {}
    for arm in KEYS:
        scores = {rate: score(args.runs, candidates(arm, rate)) for rate in RATES}
        if any(v is None for v in scores.values()):
            missing = True
            print(f"| {P.PAPER_NAMES[arm]} | " + " | ".join("not run" if scores[r] is None else f"{scores[r]:.4f}" for r in RATES) + " | - | incomplete |")
            continue
        chosen, kept = decide(scores), improve.LARGE_RATE[TEST]
        gain = 1 - min(scores.values()) / scores[kept]
        verdict = (f"keeps {kept:g} (the best rate is {gain:.1%} lower, inside the {NOISE:.1%} noise line)" if chosen == kept
                   else f"MOVES to {chosen:g} ({gain:.1%} lower): its 12 main-table cells are owed at that rate")
        if chosen != kept:
            moved[arm] = chosen
        print(f"| {P.PAPER_NAMES[arm]} | " + " | ".join(f"{scores[r]:.4f}" for r in RATES) + f" | {chosen:g} | {verdict} |")
    print()
    if args.emit and moved:
        args.emit.mkdir(parents=True, exist_ok=True)
        for arm, rate in moved.items():
            for seed in P.SEEDS:
                for count in P.COUNTS:
                    runs = improve.large_configs(TEST, P.LARGE_CONTEXTS, (seed,), (count,), rate=rate, recipe="stable")
                    config = next(c for c in runs if c["run"]["arm"].startswith(KEYS[arm]))
                    (args.emit / f"{config['run']['name']}.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        print(f"configs of the cells owed: {args.emit}")
    raise SystemExit(2 if missing else 3 if moved else 0)


if __name__ == "__main__":
    main()
