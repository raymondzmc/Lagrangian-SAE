"""Tables of the fixed-KL and task-behaviour task (plans/2026-12-03-fixed-kl-and-task-behaviour.md), from ``runs/``.

    python scripts/fixedkl_tables.py > plans/2026-12-03-fixed-kl-and-task-behaviour-tables.md

Test KL (``eval_matched.kl``) throughout. Mask arms keep K neurons a token on average over tokens; top-k keeps the
same count at every token. Counts needed for a target KL are interpolated linearly in KL against the logarithm of the
count, between the counts run (32, 64, 128 and 256 a layer); nothing is extrapolated.
"""

import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from improve_tables import COUNTS, MODELS, SEEDS, kl  # noqa: E402

ARMS3 = (("topk", "Top-k + trained correction (tuned; same count at every token)"),
         ("cutoff", "Tracked cut-off + trained correction"),
         ("form", "The method"))


def needed(points: list[tuple[int, float]], target: float) -> float | None:
    """Neurons a layer at which the curve (count, KL), KL falling with the count, crosses ``target``: linear in KL
    against log count between the two counts either side; None outside the counts run."""
    pts = sorted(p for p in points if p[1] is not None)
    for (c0, k0), (c1, k1) in zip(pts, pts[1:]):
        if k1 <= target <= k0:
            if k0 == k1:
                return float(c0)
            return math.exp(math.log(c0) + (math.log(c1) - math.log(c0)) * (k0 - target) / (k0 - k1))
    return None


def curve(arm: str, test: str, seed: int | None) -> list[tuple[int, float | None]]:
    """(count, test KL) at the four counts: one seed, or the mean over the three seeds (None if any is missing)."""
    out = []
    for count, k in COUNTS.items():
        if seed is not None:
            out.append((count, kl(arm, test, k, seed)))
        else:
            values = [kl(arm, test, k, s) for s in SEEDS]
            out.append((count, None if any(v is None for v in values) else statistics.mean(values)))
    return out


def cell(arm: str, test: str, target: float) -> str:
    mean = needed(curve(arm, test, None), target)
    each = [needed(curve(arm, test, s), target) for s in SEEDS]
    if mean is None:
        return "outside the counts run"
    inside = [e for e in each if e is not None]
    spread = f"{min(inside):.0f} to {max(inside):.0f}" if inside else "-"
    if len(inside) < len(each):
        spread += f"; {len(each) - len(inside)} seed(s) outside"
    return f"{mean:.0f} ({spread})"


def targets(test: str) -> list[tuple[str, float]]:
    """The reference KLs of this model: tuned top-k's three-seed test mean at 64 and at 128 a layer, then the
    references of steps 3 and 4 when their runs exist."""
    out = []
    for count in (64, 128):
        values = [kl("topk", test, COUNTS[count], s) for s in SEEDS]
        if all(v is not None for v in values):
            out.append((f"Tuned top-k + trained correction at {count} a layer", statistics.mean(values)))
    return out


def fixed_kl() -> None:
    print("## Active neurons a layer needed to reach a reference's KL\n")
    print("Test KL. Mask arms keep K neurons a token on average over tokens; top-k keeps the same count at every token. Each cell "
          "is the count at which the arm's three-seed mean curve reaches the target, interpolated linearly in KL against the "
          "logarithm of the count between the counts run (32, 64, 128, 256 a layer); in brackets the range over the three seeds, "
          "each seed's own curve interpolated the same way. \"Outside the counts run\" is not extrapolated.\n")
    print("| Model | Reference | Target KL | " + " | ".join(label for _, label in ARMS3) + " | The method against tuned top-k |")
    print("|---|---|---|" + "---|" * len(ARMS3) + "---|")
    for test, (model, _, _) in MODELS.items():
        for label, target in targets(test):
            cells = [cell(arm, test, target) for arm, _ in ARMS3]
            t, f = needed(curve("topk", test, None), target), needed(curve("form", test, None), target)
            ratio = "-" if t is None or f is None else f"{f / t:.2f} times the count"
            print(f"| {model} | {label} | {target:.4f} | " + " | ".join(cells) + f" | {ratio} |")
    print()
    print("The three-seed test means the curves are made from:\n")
    print("| Model | Arm | " + " | ".join(f"{c} a layer" for c in COUNTS) + " |")
    print("|---|---|" + "---|" * len(COUNTS))
    for test, (model, _, _) in MODELS.items():
        for arm, label in ARMS3:
            print(f"| {model} | {label} | " + " | ".join("not complete" if v is None else f"{v:.4f}" for _, v in curve(arm, test, None)) + " |")
    print()


if __name__ == "__main__":
    fixed_kl()
