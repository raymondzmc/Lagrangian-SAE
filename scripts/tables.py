"""Results tables for a test, generated from ``runs/``: ``python scripts/tables.py t1``.

Prints one row per arm and budget (mean and spread across seeds, at realised L0, with
the multiplier's behaviour), then each arm's verdict against arm A by the reading rules.
The plan states a margin for explained variance only; for the spliced loss the verdict
uses agreement of sign across seeds.
"""

import argparse
import json
from pathlib import Path

from lsae.experiments.reading import compare, family_value, run_key, summarise

FAMILIES = {"C": ("C-x0.5", "C-x1", "C-x2"), "D": ("D-lo", "D-mid", "D-hi")}


def fmt(mean, sd, digits=4) -> str:
    if mean is None:
        return "n/a"
    return f"{mean:.{digits}f}" + (f" ± {sd:.{digits}f}" if sd is not None else "")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("test")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()
    finals = [json.loads(p.read_text()) for p in sorted(args.runs.glob("*/final.json"))]
    finals = [f for f in finals if f["test"] == args.test]
    if not finals:
        print(f"no finished {args.test} runs in {args.runs}")
        return

    print("| Arm | k | Seeds | Realised L0 | On target | Explained variance | Loss increase | "
          "Multiplier (final) | Max share at cap | Max share at zero |\n|---|---|---|---|---|---|---|---|---|---|")
    for r in summarise(finals):
        cap = "n/a" if r["frac_at_cap_max"] is None else f"{r['frac_at_cap_max']:.0%}"
        zero = "n/a" if r["frac_at_zero_max"] is None else f"{r['frac_at_zero_max']:.0%}"
        print(f"| {r['arm']} | {r['k']} | {r['seeds']} | {fmt(r['l0_mean'], r['l0_sd'], 2)} | "
              f"{r['on_target']}/{r['seeds']} | {fmt(r['ev_mean'], r['ev_sd'])} | "
              f"{fmt(r['ce_delta_mean'], r['ce_delta_sd'])} | {fmt(r['coef_final_mean'], None, 3)} | {cap} | {zero} |")

    by_key = {run_key(f): f for f in finals}
    arms = sorted({arm for arm, _, _ in by_key})
    ks = sorted({k for _, k, _ in by_key})
    entries = {arm: (arm,) for arm in arms if not any(arm in members for members in FAMILIES.values())}
    entries.update({name: members for name, members in FAMILIES.items() if any(m in arms for m in members)})
    print("\n| k | Arm X | Seeds | Explained variance | Spliced loss | Entry |\n|---|---|---|---|---|---|")
    for k in ks:
        a = {seed: f for (arm, kk, seed), f in by_key.items() if arm == "A" and kk == k}
        for name, members in sorted(entries.items()):
            if name == "A" or not a:
                continue
            ev_a, ev_x, ce_a, ce_x, how = {}, {}, {}, {}, set()
            for seed, final_a in a.items():
                runs = [by_key[(m, k, seed)] for m in members if (m, k, seed) in by_key]
                if not runs:
                    continue
                ev_x[seed], note = family_value(runs, k, "explained_variance") if len(members) > 1 else (
                    runs[0]["eval"]["explained_variance"], "single run")
                ce_x[seed] = family_value(runs, k, "ce_delta")[0] if len(members) > 1 else runs[0]["eval"]["ce_delta"]
                ev_a[seed], ce_a[seed] = final_a["eval"]["explained_variance"], final_a["eval"]["ce_delta"]
                how.add(note)
            if not ev_x:
                continue
            ev = compare(ev_a, ev_x)
            ce = compare(ce_a, ce_x, higher_is_better=False, margin=0.0)
            print(f"| {k} | {name} | {len(ev_x)} | {ev} | {ce} | {'; '.join(sorted(how))} |")


if __name__ == "__main__":
    main()
