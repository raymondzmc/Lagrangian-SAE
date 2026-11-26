"""Results tables for a test, generated from ``runs/``: ``python scripts/tables.py t1``.

- ``t1`` (and ``t1s``, the supplement): one row per arm and budget (mean and spread across
  seeds, at realised L0, with the multiplier's behaviour), then each arm's verdict against arm
  A by the reading rules, and the plan's outcome for each budget. The plan states a margin for
  explained variance only; the one used for the spliced loss is in ``lsae.experiments.reading``.
- ``t3``: every arm against the uniform top-k baseline of its seed at its own sparsity, the
  fixed-coefficient sweep at the multiplier's sparsity, the learned allocation, the outcome.
- ``t4``: per budget, each arm's final total L0 against the budget, its error and dead
  latents, the outcome by the reading rules, the allocation by layer, and the candidates the
  multiplier's step was chosen among.
- ``t5``: per arm, how many seeds recover the two-step circuit.
- ``screen``: the small-scale screen. The summary table, whether the testbed reproduces T1's
  reading of the shared arms, every variant against A-nocal and BatchTopK on the seeds it
  has, which variants stage 1 sends on, and the ranking of those with three seeds.
"""

import argparse
import dataclasses
import json
import statistics
from pathlib import Path

import yaml

from lsae.experiments import controller, crosslayer, dead, finetune, neuron_ablations, neurons, reading, screen, t3, t4, t4_derive, t5
from lsae.experiments.reading import (LOSS_MARGIN_SHARE, compare, decisive, family_value, run_key, summarise,
                                      t1_outcome)

FAMILIES = {"C": ("C-x0.5", "C-x1", "C-x2"), "D": ("D-xlo", "D-lo", "D-mid", "D-hi", "D-xhi")}


def fmt(mean, sd, digits=4) -> str:
    if mean is None:
        return "n/a"
    return f"{mean:.{digits}f}" + (f" ± {sd:.{digits}f}" if sd is not None else "")


def spread(values: list[float], digits: int) -> str:
    values = [v for v in values if v is not None]
    if not values:
        return "n/a"
    return fmt(statistics.fmean(values), statistics.stdev(values) if len(values) > 1 else None, digits)


def percent(value) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def _t1_summary(finals: list[dict]) -> None:
    print("| Arm | k | Seeds | Realised L0 | On target | Explained variance | Loss increase | "
          "Multiplier (final) | Max share at cap | Max share at zero | Dead latents | Dense latents |\n"
          "|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in summarise(finals):
        cap = "n/a" if r["frac_at_cap_max"] is None else f"{r['frac_at_cap_max']:.0%}"
        zero = "n/a" if r["frac_at_zero_max"] is None else f"{r['frac_at_zero_max']:.0%}"
        print(f"| {r['arm']} | {r['k']} | {r['seeds']} | {fmt(r['l0_mean'], r['l0_sd'], 2)} | "
              f"{r['on_target']}/{r['seeds']} | {fmt(r['ev_mean'], r['ev_sd'])} | "
              f"{fmt(r['ce_delta_mean'], r['ce_delta_sd'])} | {fmt(r['coef_final_mean'], None, 3)} | {cap} | {zero} | "
              f"{percent(r['dead_mean'])} | {percent(r['dense_mean'])} |")


def t1_tables(finals: list[dict], runs: Path) -> None:
    pilots = [f for f in finals if "pilot" in f["arm"]]  # shortened runs that chose a setting: not arms
    finals = [f for f in finals if "pilot" not in f["arm"]]
    _t1_summary(finals)

    by_key = {run_key(f): f for f in finals}
    arms = sorted({arm for arm, _, _ in by_key})
    ks = sorted({k for _, k, _ in by_key})
    entries = {arm: (arm,) for arm in arms if not any(arm in members for members in FAMILIES.values())}
    entries.update({name: members for name, members in FAMILIES.items() if any(m in arms for m in members)})
    print("\n| k | Arm X | Seeds | Explained variance | Spliced loss | Entry |\n|---|---|---|---|---|---|")
    outcomes = {}
    for k in ks:
        decided = {}
        for name, members in sorted(entries.items()):
            # the transcoder arms are read against the transcoder's arm A, the others against arm A
            reference = "tc-A" if name.startswith("tc-") else "A"
            a = {seed: f for (arm, kk, seed), f in by_key.items() if arm == reference and kk == k}
            if name == reference or not a:
                continue
            ev_a, ev_x, ce_a, ce_x, how = {}, {}, {}, {}, set()
            for seed, final_a in a.items():
                members_here = [by_key[(m, k, seed)] for m in members if (m, k, seed) in by_key]
                if not members_here:
                    continue
                ev_x[seed], note = family_value(members_here, k, "explained_variance") if len(members) > 1 else (
                    members_here[0]["eval"]["explained_variance"], "single run")
                ce_x[seed] = (family_value(members_here, k, "ce_delta")[0] if len(members) > 1
                              else members_here[0]["eval"]["ce_delta"])
                ev_a[seed], ce_a[seed] = final_a["eval"]["explained_variance"], final_a["eval"]["ce_delta"]
                how.add(note)
            if not ev_x:
                continue
            ev = compare(ev_a, ev_x)
            ce = compare(ce_a, ce_x, higher_is_better=False,
                         margin=LOSS_MARGIN_SHARE * statistics.fmean(f["eval"]["ce_delta"] for f in a.values()))
            print(f"| {k} | {name} | {len(ev_x)} | {ev} | {ce} | {'; '.join(sorted(how))} |")
            if reference == "A":
                decided[name] = decisive(ev, ce)
        caps = [f["objective"]["l0"]["frac_at_cap"] for (arm, kk, _), f in by_key.items()
                if arm == "A" and kk == k and "l0" in f["objective"]]
        outcomes[k] = t1_outcome(decided, cap_share=max(caps, default=None))
    print()
    for k, lines in outcomes.items():
        for line in lines:
            print(f"Outcome at k = {k}: {line}")

    if pilots:
        print("\nPilots (shortened runs, scored on the validation split; not compared with the arms)\n")
        _t1_summary(pilots)


def t3_tables(finals: list[dict], runs: Path) -> None:
    report = t3.read(finals)
    print("| K | Arm | Seeds | Active neurons | KL | Loss increase | Top-1 agreement | "
          "Improvement over uniform top-k: lowest seed | mean |\n|---|---|---|---|---|---|---|---|---|")
    for r in report["rows"]:
        gains = [g for g in r["improvement"] if g is not None]
        print(f"| {r['budget']} | {r['arm']} | {len(r['seeds'])} | {spread(r['active'], 1)} | {spread(r['kl'], 4)} | "
              f"{spread(r['ce_delta'], 4)} | {statistics.fmean(r['top1']):.3f} | "
              f"{percent(min(gains) if gains else None)} | {percent(statistics.fmean(gains) if gains else None)} |")

    if report["fixed"]:
        print("\nFixed coefficient against the multiplier, at the multiplier's sparsity\n")
        print("| K | Seed | Active (multiplier) | KL (multiplier) | Improvement | KL (fixed sweep) | Improvement | How |\n"
              "|---|---|---|---|---|---|---|---|")
        for r in report["fixed"]:
            print(f"| {r['budget']} | {r['seed']} | {r['dual_active']:.0f} | {r['dual_kl']:.4f} | {percent(r['dual_improvement'])} | "
                  f"{r['fixed_kl']:.4f} | {percent(r['fixed_improvement'])} | {r['how']} |")
        print()
        for budget, verdict in t3.fixed_verdict(report["fixed"]).items():
            print(f"Fixed coefficient at K = {budget}: {verdict}")

    complete = {b: arms for b, arms in report["table"].items() if "M-dual" in arms and all(g is not None for g in arms["M-dual"])}
    if complete:
        print(f"\nOutcome: {t3.outcome(complete)}")
        missing = [name for name in t3.CONTROLS if any(name not in arms for arms in complete.values())]
        budgets = t3.SETTINGS[finals[0]["test"]].budgets
        if missing or len(complete) < len(budgets):
            print(f"(interim: {len(complete)} of {len(budgets)} budgets; controls not yet in: {', '.join(missing) or 'none'})")
        if any(name in arms for arms in complete.values() for name in t3.EXTRA_CONTROLS):
            print(f"With the two controls added to the plan's: {t3.outcome(complete, controls=t3.CONTROLS + t3.EXTRA_CONTROLS)}")

    if report["allocation"]:
        layers = len(next(iter(report["allocation"].values())))
        print("\nThe learned mask's active neurons by layer, mean over seeds\n")
        print("| K | " + " | ".join(f"L{i}" for i in range(layers)) + " |\n|---|" + "---|" * layers)
        for budget, per_layer in report["allocation"].items():
            print(f"| {budget} | " + " | ".join(f"{x:.1f}" for x in per_layer) + " |")
        print("\n| K | Multiplier, mean of the last 10% of steps, by seed | Per active neuron (nats) |\n|---|---|---|")
        for budget, values in report["multiplier"].items():
            print(f"| {budget} | {', '.join(f'{v:.4f}' for v in values)} | {statistics.fmean(values) / budget:.5f} |")


def t4_tables(finals: list[dict], runs: Path) -> None:
    report = t4.read(runs)
    for k, arms in report.items():
        print(f"k = {k}, budget {t4.N_LAYERS * k}\n")
        print("| Arm | Seeds | Total L0 | Off by, by seed | FVU | Dead (8.2M tokens without firing) | "
              "Never fired on the test split | Coefficient or multiplier at the end |\n|---|---|---|---|---|---|---|---|")
        for arm in t4.READ_ARMS:
            if arm not in arms:
                continue
            r = arms[arm]
            dead = [d for d in r["dead"] if d is not None]
            coefs = [c for c in r["multiplier"] if c is not None]
            print(f"| {arm} | {len(r['seeds'])} | {spread(r['l0'], 1)} | {', '.join(f'{o:.1%}' for o in r['off_by'])} | "
                  f"{spread(r['fvu'], 4)} | {percent(statistics.fmean(dead) if dead else None)} | "
                  f"{percent(statistics.fmean(r['never_fired']))} | {f'{statistics.fmean(coefs):.1f}' if coefs else 'n/a'} |")
        print()
        for multiplier in t4.MULTIPLIER_ARMS:
            if multiplier in arms or multiplier == "J-dual":
                for line in t4.outcome(arms, multiplier):
                    print(f"Outcome at k = {k}{'' if multiplier == 'J-dual' else ', read with ' + multiplier}: {line}")
        print("\nMean L0 by layer\n\n| Arm | " + " | ".join(f"L{i}" for i in range(t4.N_LAYERS)) + " |\n|---|" + "---|" * t4.N_LAYERS)
        for arm in t4.READ_ARMS:
            if arm in arms:
                print(f"| {arm} | " + " | ".join(f"{statistics.fmean(layer):.1f}" for layer in arms[arm]["l0_per_layer"]) + " |")
        print("\nMean FVU by layer\n\n| Arm | " + " | ".join(f"L{i}" for i in range(t4.N_LAYERS)) + " |\n|---|" + "---|" * t4.N_LAYERS)
        for arm in t4.READ_ARMS:
            if arm in arms:
                print(f"| {arm} | " + " | ".join(f"{statistics.fmean(layer):.3f}" for layer in arms[arm]["fvu_per_layer"]) + " |")
        print()
    for multiplier in t4.MULTIPLIER_ARMS:
        _, notes = t4_derive.choose_step(runs, multiplier)
        for note in notes:
            print(note)


def t5_tables(finals: list[dict], runs: Path) -> None:
    print("| Arm | Seeds | Faithful | How the seeds are classified | L0, first layer | L0, second layer | "
          "Replacement accuracy | Accuracy with the second layer's latents ablated (model: 0.75) | "
          "Share of the output that goes through the second layer | Seeds whose second layer fires on a quarter of inputs or more |\n"
          "|---|---|---|---|---|---|---|---|---|---|")
    for r in t5.summarise(finals):
        kinds = "; ".join(f"{kind}: {n}" for kind, n in sorted(r["kinds"].items()))
        print(f"| {r['arm']} | {r['seeds']} | {r['faithful']} | {kinds} | {r['l0'][0]:.2f} | {r['l0'][1]:.2f} | "
              f"{r['accuracy']:.2f} | {r['ablated']:.2f} | {r['share']:.2f} | {r['floor_met']} |")


    constrained = sorted((f for f in finals if f["arm"] in t5.DERIVED_ARMS), key=lambda f: (t5.DERIVED_ARMS.index(f["arm"]), f["seed"]))
    if constrained:
        print("\nThe arms with a multiplier, seed by seed\n")
        print("| Arm | Seed | L0 by layer | Replacement accuracy | With the second layer ablated | Share through the second layer | "
              "Inputs each second-layer latent fires on | Latents firing only where the answer is true | "
              "Multipliers, mean of the last 10% of steps | Read as |\n|---|---|---|---|---|---|---|---|---|---|")
        for f in constrained:
            e = f["eval"]
            latents = e["layer1_features"]
            multipliers = "; ".join(f"{name}: {m['mean_last_10pct']:.2f} ({m['frac_at_zero']:.0%} of steps at zero)"
                                    for name, m in f["objective"].items() if name != "l0" or f["arm"] != "clt-floor")
            print(f"| {f['arm']} | {f['seed']} | {', '.join(f'{x:.3f}' for x in e['l0_per_layer'])} | {e['replacement_accuracy']:.4f} | "
                  f"{e['ablated_accuracy']:.4f} | {e['layer1_share_of_output']:.2f} | "
                  f"{', '.join(str(x['fires_on']) for x in latents) or 'none'} | "
                  f"{sum(x['fires_only_on_true_cases'] for x in latents)} of {len(latents)} | {multipliers} | {t5.classify(e)} |")


def screen_tables(finals: list[dict], runs: Path) -> None:
    _t1_summary(finals)
    passed, lines = screen.gate(finals)
    print(f"\nTestbed against T1 (rule 2): {'reproduces it' if passed else 'does NOT reproduce it'}\n")
    for line in lines:
        print(f"- {line}")
    variants = sorted({f["arm"] for f in finals} - set(screen.REFERENCE_ARMS))
    if not variants:
        return
    print("\n| Variant | k | Seeds | On target | EV minus A-nocal | EV minus BatchTopK | Loss minus BatchTopK | "
          "Against A-nocal | Against BatchTopK |\n|---|---|---|---|---|---|---|---|---|")
    for arm in variants:
        for k in screen.KS:
            a, b = screen.against(finals, arm, "A-nocal", k), screen.against(finals, arm, "BatchTopK", k)
            if a is None or b is None:
                continue
            print(f"| {arm} | {k} | {b['seeds']} | {'yes' if b['on_target'] else 'no'} | {a['d_ev']:+.4f} | {b['d_ev']:+.4f} | "
                  f"{b['d_loss']:+.4f} | {a['verdict']} | {b['verdict']} |")
    print(f"\nStage 1 sends on (rule 3, seed {screen.SCREEN_SEED}): {', '.join(screen.advancing(finals)) or 'none'}")
    ranked = screen.ranking(finals)
    if ranked:
        print("\n| Rank | Variant | Mean EV minus BatchTopK | Mean loss minus BatchTopK | k=16 | k=64 | Beats A-nocal somewhere |\n"
              "|---|---|---|---|---|---|---|")
        for index, r in enumerate(ranked, 1):
            print(f"| {index} | {r['arm']} | {r['mean_d_ev']:+.4f} | {r['mean_d_loss']:+.4f} | {r['standing'][16]} | "
                  f"{r['standing'][64]} | {'yes' if r['candidate'] else 'no'} |")
        print(f"\nCandidates (rule 5): {', '.join(r['arm'] for r in ranked if r['candidate'])[:10**6] or 'none'}")


def _trace(runs: Path, name: str) -> list[dict]:
    return [json.loads(line) for line in (runs / name / "metrics.jsonl").read_text().splitlines()]


def sweep_reads(finals: list[dict], runs: Path) -> None:
    """Stage 1 of the plan of 2026-11-14, the part read from the batch-size sweep's own runs."""
    seeds = controller.SEEDS
    arms = {8: ("BatchTopK-b8", "gthr-0.03-b8"), 32: ("BatchTopK", "gthr-0.03"), 128: ("BatchTopK-b128", "gthr-0.03-b128")}
    by_key = {reading.run_key(f): f for f in finals}
    print("Realised L0 on the test rows, as trained\n")
    print(f"| Contexts a step | k | Arm | Seeds {', '.join(map(str, seeds))} | Mean | Furthest from k |\n|---|---|---|---|---|---|")
    for contexts, pair in arms.items():
        for k in controller.KS:
            for arm in pair:
                l0 = [by_key[arm, k, seed]["eval"]["l0"] for seed in seeds if (arm, k, seed) in by_key]
                if not l0:
                    continue
                print(f"| {contexts} | {k} | {arm} | {', '.join(f'{v:.2f}' for v in l0)} | {statistics.fmean(l0):.2f} | "
                      f"{max(abs(v / k - 1) for v in l0):.1%} |")
    print("\nExplained variance at 8 contexts a step, seed by seed\n")
    print(f"| k | Arm | Seeds {', '.join(map(str, seeds))} | Global threshold minus BatchTopK |\n|---|---|---|---|")
    for k in controller.KS:
        ev = {arm: [by_key[arm, k, seed]["eval"]["explained_variance"] for seed in seeds] for arm in arms[8]}
        for arm in arms[8]:
            diff = ", ".join(f"{a - b:+.4f}" for a, b in zip(ev[arms[8][1]], ev[arms[8][0]])) if arm == arms[8][1] else ""
            print(f"| {k} | {arm} | {', '.join(f'{v:.4f}' for v in ev[arm])} | {diff} |")
    print(f"\nThe count's trace in the 128-context runs of the global threshold (band {controller.TRACE_BAND:.0%}; "
          "logged every 5 steps of 2,312)\n")
    print("| Run | Label | Arrives at step | Largest excess after arriving | Largest shortfall after arriving | "
          "Last step outside the band | Mean of |L0/k - 1| over the last tenth |\n|---|---|---|---|---|---|---|")
    for k in controller.KS:
        for seed in seeds:
            name = f"scG-gthr-0.03-b128-k{k}-s{seed}"
            rows = _trace(runs, name)
            errors = [(row["step"], row["l0"] / k - 1) for row in rows]
            arrived = next((i for i, (_, e) in enumerate(errors) if abs(e) <= controller.TRACE_BAND), None)
            after = errors[arrived:] if arrived is not None else []
            outside = [step for step, e in after if abs(e) > controller.TRACE_BAND]
            tail = errors[-max(1, len(errors) // 10):]
            print(f"| {name} | {controller.label_trace(rows, k)} | {after[0][0] if after else 'never'} | "
                  f"{max((e for _, e in after), default=float('nan')):+.1%} | {min((e for _, e in after), default=float('nan')):+.1%} | "
                  f"{outside[-1] if outside else 'none'} | {statistics.fmean(abs(e) for _, e in tail):.1%} |")


def _pm(values: list[float], digits: int = 4) -> str:
    return fmt(statistics.fmean(values), statistics.stdev(values) if len(values) > 1 else None, digits)


def controller_tables(finals: list[dict], runs: Path) -> None:
    """Stage 2 of the plan of 2026-11-14: every arm, the rule over the six cells, and what the diagnostics say."""
    seeds = controller.SEEDS
    groups: dict = {}
    for f in finals:
        arm, k, _ = reading.run_key(f)
        groups.setdefault((arm, k), []).append(f)
    print("Scores are count-matched (the gate's common scale solved on validation rows so that L0 = k); L0 as trained is beside them.\n")
    print("| Arm | k | Seeds | L0 as trained | L0 matched | Explained variance | Loss increase | KL | Dead | Dense |\n|---|---|---|---|---|---|---|---|---|---|")
    for (arm, k), members in sorted(groups.items()):
        m = [f["eval_matched"] for f in members]
        print(f"| {arm} | {k} | {len(members)} | {_pm([f['eval']['l0'] for f in members], 2)} | {_pm([e['l0'] for e in m], 2)} | "
              f"{_pm([e['explained_variance'] for e in m])} | {_pm([e['ce_delta'] for e in m])} | {_pm([e['kl'] for e in m])} | "
              f"{percent(statistics.fmean(e['dead_frac'] for e in m))} | {percent(statistics.fmean(e['dense_frac'] for e in m))} |")

    def versus(title: str, pairs: list[tuple[str, str]]) -> None:
        rows = [(arm, ref, k, controller.against(finals, arm, ref, k)) for arm, ref in pairs for k in controller.KS]
        rows = [row for row in rows if row[3] is not None]
        if not rows:
            return
        print(f"\n{title}\n")
        print(f"| Arm | Against | k | EV difference, seeds {', '.join(map(str, seeds))} | Mean | Loss increase difference, share of the reference's | "
              "L0 as trained, by seed | Within 1% of k | Standing |\n|---|---|---|---|---|---|---|---|---|")
        for arm, ref, k, r in rows:
            print(f"| {arm} | {ref} | {k} | {', '.join(f'{d:+.4f}' for d in r['d_ev_by_seed'])} | {r['d_ev']:+.4f} | {r['d_loss_share']:+.1%} | "
                  f"{', '.join(f'{v:.2f}' for v in r['l0_as_trained'])} | {'yes' if r['on_target'] else 'no'} | {r['standing']} |")

    b = controller.BATCHES
    versus("The rule: the new controller against BatchTopK in the six cells", [(f"gthr-v2-b{n}", f"BatchTopK-b{n}") for n in b])
    passed, cells = controller.rule(finals)
    if passed is None:
        print("\nStage 2: not judged yet, a cell lacks seeds")
    elif passed:
        print("\nStage 2: PASSES. Frozen: gain 0.2, hand-over after 10% of steps.")
    else:
        failed = controller.failing(cells)
        print(f"\nStage 2: FAILS in {', '.join(f'{n} contexts at k = {k}' for n, k in failed)}; {controller.after_failure(failed)}")
    shipped_passed, shipped_cells = controller.rule_shipped(finals)
    if any(row is not None for row in shipped_cells.values()):
        print("\nThe rule at the threshold that ships (the mean of its log over the last 5% of steps), against BatchTopK as it ships\n")
        print(f"| Contexts a step | k | EV difference, seeds {', '.join(map(str, seeds))} | Mean | Loss increase difference, share of BatchTopK's | "
              "L0 at the last value, by seed | L0 as shipped, by seed | BatchTopK's L0 as shipped | Shipped L0 within 1% of k | Standing |\n"
              "|---|---|---|---|---|---|---|---|---|---|")
        for (contexts, k), r in sorted(shipped_cells.items()):
            if r is None:
                print(f"| {contexts} | {k} | not scored at the averaged threshold yet | | | | | | | |")
                continue
            listed = lambda values: ", ".join(f"{v:.2f}" for v in values)  # noqa: E731
            print(f"| {contexts} | {k} | {', '.join(f'{d:+.4f}' for d in r['d_ev_by_seed'])} | {r['d_ev']:+.4f} | {r['d_loss_share']:+.1%} | "
                  f"{listed(r['l0_last_value'])} | {listed(r['l0_as_trained'])} | {listed(r['l0_reference'])} | {'yes' if r['on_target'] else 'no'} | {r['standing']} |")
        if shipped_passed is None:
            print("\nStage 2 at the shipped threshold: not judged yet, a cell is not scored")
        elif shipped_passed:
            print("\nStage 2 at the shipped threshold: PASSES. Frozen: gain 0.2, hand-over after 10% of steps, the threshold averaged over the last 5%.")
        else:
            failed = controller.failing(shipped_cells)
            print(f"\nStage 2 at the shipped threshold: FAILS in {', '.join(f'{n} contexts at k = {k}' for n, k in failed)}")
        rows = [(gain, k, controller.against(finals, f"gthr-v2-c{gain}-b32", "BatchTopK-b32", k, scores="shipped"))
                for gain in controller.OTHER_GAINS for k in controller.KS
                if all("eval_averaged" in f for f in finals if f["arm"] == f"gthr-v2-c{gain}-b32")]
        if rows and all(r is not None for _, _, r in rows):
            print("\nThe other gains at the shipped threshold, 32 contexts\n\n| Gain | k | Mean EV difference | Loss increase difference | "
                  "L0 at the last value, by seed | L0 as shipped, by seed |\n|---|---|---|---|---|---|")
            for gain, k, r in rows:
                print(f"| {gain} | {k} | {r['d_ev']:+.4f} | {r['d_loss_share']:+.1%} | {', '.join(f'{v:.2f}' for v in r['l0_last_value'])} | "
                      f"{', '.join(f'{v:.2f}' for v in r['l0_as_trained'])} |")
    versus("Sensitivity to the gain, 32 contexts (reported, not judged)",
           [(f"gthr-v2-c{gain}-b32", "BatchTopK-b32") for gain in controller.OTHER_GAINS] + [("gthr-v2-b32", "BatchTopK-b32")])
    versus("Why the fixed step lost at 128 contexts: the diagnostics",
           [("gthr-0.03-perstep-b128", "BatchTopK-b128"), ("gthr-A-cut-b128", "BatchTopK-b128"),
            ("gthr-0.03-short-b8", "BatchTopK-short-b8"), ("gthr-0.03-short-b32", "BatchTopK-short-b32")])
    versus("The warm start with per-latent thresholds at each batch size", [(f"warm-10+bw-0.03-b{n}", f"BatchTopK-b{n}") for n in b])

    labels: dict = {}
    for f in finals:
        arm, k, _ = reading.run_key(f)
        if arm.startswith("gthr"):
            rows = _trace(runs, f["run"])
            start = next((row["step"] for row in rows if "cut_drift" not in row), 0) if "v2" in arm else 0
            contexts = int(arm.rsplit("-b", 1)[1])
            after = controller.pooled([row for row in rows if row["step"] >= start], contexts)
            labels.setdefault((arm, k), []).append(controller.label_trace(after, k))
    if labels:
        print("\nThe count's trace, from the hand-over on where there is one, at the resolution of one 128-context step (band 5%)\n\n| Arm | k | Labels, one per seed |\n|---|---|---|")
        for (arm, k), found in sorted(labels.items()):
            print(f"| {arm} | {k} | {'; '.join(found)} |")


def _matched_summary(finals: list[dict]) -> None:
    groups: dict = {}
    for f in finals:
        arm, k, _ = reading.run_key(f)
        groups.setdefault((arm, k), []).append(f)
    print("| Arm | k | Seeds | L0 as trained | L0 matched | Explained variance | Loss increase | KL | Dead | Dense |\n|---|---|---|---|---|---|---|---|---|---|")
    for (arm, k), members in sorted(groups.items()):
        m = [f["eval_matched"] for f in members]
        print(f"| {arm} | {k} | {len(members)} | {_pm([f['eval']['l0'] for f in members], 2)} | {_pm([e['l0'] for e in m], 2)} | "
              f"{_pm([e['explained_variance'] for e in m])} | {_pm([e['ce_delta'] for e in m])} | {_pm([e['kl'] for e in m])} | "
              f"{percent(statistics.fmean(e['dead_frac'] for e in m))} | {percent(statistics.fmean(e['dense_frac'] for e in m))} |")


def _versus(finals: list[dict], title: str, pairs: list[tuple[str, str]], ks, seeds) -> None:
    rows = [(arm, ref, k, controller.against(finals, arm, ref, k, seeds)) for arm, ref in pairs for k in ks]
    rows = [row for row in rows if row[3] is not None]
    if not rows:
        return
    print(f"\n{title}\n")
    print(f"| Arm | Against | k | EV difference, seeds {', '.join(map(str, seeds))} | Mean | Loss increase difference, share of the reference's | "
          "L0 as trained, by seed | Within 1% of k | Standing |\n|---|---|---|---|---|---|---|---|---|")
    for arm, ref, k, r in rows:
        print(f"| {arm} | {ref} | {k} | {', '.join(f'{d:+.4f}' for d in r['d_ev_by_seed'])} | {r['d_ev']:+.4f} | {r['d_loss_share']:+.1%} | "
              f"{', '.join(f'{v:.2f}' for v in r['l0_as_trained'])} | {'yes' if r['on_target'] else 'no'} | {r['standing']} |")


def _readouts(finals: list[dict], runs: Path) -> None:
    """Decoder scores and sparse probing, as means over the seeds of each arm and budget, then by seed against BatchTopK."""
    groups: dict = {}
    for f in sorted(finals, key=lambda f: f["run"]):
        path = runs / f["run"] / "readouts.json"
        if path.exists():
            arm, k, seed = reading.run_key(f)
            groups.setdefault((arm, k), {})[seed] = json.loads(path.read_text())
    if not groups:
        return
    print("\nReadouts, mean over seeds (decoder scores of arXiv 2508.16560, lower is better; sparse probing accuracy, mean over tasks)\n")
    print("| Arm | k | Seeds | Pairwise cosine | Projection score, n = latents / 8 | n = latents / 2 | Probe on 1 latent | 2 | 5 | Probe on the site |\n"
          "|---|---|---|---|---|---|---|---|---|---|")
    for (arm, k), by_seed in sorted(groups.items(), key=lambda item: (item[0][1], item[0][0])):
        rows = list(by_seed.values())
        mean = lambda pick: statistics.fmean(pick(r) for r in rows)  # noqa: E731
        projection = [mean(lambda r, i=i: list(r["decoder_projection_score"].values())[i]) for i in (0, 1)]
        probe = " | ".join(f"{mean(lambda r, key=key: r['probing']['mean'][key]):.3f}" if all("probing" in r for r in rows) else "n/a"
                           for key in ("top1", "top2", "top5", "site"))
        print(f"| {arm} | {k} | {len(rows)} | {mean(lambda r: r['decoder_pairwise_cosine']):.5f} | {projection[0]:.4f} | {projection[1]:.4f} | {probe} |")
    reference = next((arm for arm, _ in groups if arm.startswith("BatchTopK")), None)
    others = sorted({arm for arm, _ in groups if arm != reference and not arm.startswith("J-tanh")})
    if reference is None or not others:
        return
    print(f"\nProbe accuracy minus {reference}'s, seed by seed (a difference is worth reporting only where every seed agrees in sign)\n")
    print("| Arm | k | On 1 latent | On 5 latents | Pairwise cosine |\n|---|---|---|---|---|")
    for arm in others:
        for k in sorted({key[1] for key in groups if key[0] == arm}):
            mine, theirs = groups[arm, k], groups.get((reference, k), {})
            seeds = [seed for seed in controller.SEEDS if seed in mine and seed in theirs]
            if not seeds:
                continue
            cells = [", ".join(f"{pick(mine[s]) - pick(theirs[s]):+.3f}" for s in seeds)
                     for pick in (lambda r: r["probing"]["mean"]["top1"], lambda r: r["probing"]["mean"]["top5"])]
            cosine = ", ".join(f"{mine[s]['decoder_pairwise_cosine'] - theirs[s]['decoder_pairwise_cosine']:+.5f}" for s in seeds)
            print(f"| {arm} | {k} | {cells[0]} | {cells[1]} | {cosine} |")


def high_l0_tables(finals: list[dict], runs: Path) -> None:
    """Stage 3a: exploratory; a difference is reported only if it holds in every seed."""
    _matched_summary(finals)
    _versus(finals, "Against BatchTopK at k = 128", [("gthr-v2-b32", "BatchTopK-b32"), ("warm-10+bw-0.03-b32", "BatchTopK-b32")],
            (controller.HIGH_K,), controller.SEEDS)
    _readouts(finals, runs)


def scale_tables(finals: list[dict], runs: Path) -> None:
    """Stage 4: a tie if both candidates are within both margins at both budgets; a lead only past the margin in every seed."""
    swept = [f for f in finals if f["arm"].startswith("J-tanh")]
    gated = [f for f in finals if "eval_matched" in f]
    _matched_summary(gated)
    ks = sorted({reading.run_key(f)[1] for f in gated})
    seeds = [seed for seed in controller.SEEDS if any(f["seed"] == seed for f in gated)]
    for k_group, label in (([k for k in ks if k <= 64], "4a"), ([k for k in ks if k > 64], "4b")):
        group_seeds = [s for s in seeds if all(any(reading.run_key(f)[1:] == (k, s) for f in gated) for k in k_group)] if k_group else []
        if group_seeds:
            _versus(gated, f"Stage {label}: against BatchTopK, count-matched", [("gthr-v2", "BatchTopK"), ("warm-10+bw-0.03", "BatchTopK")], k_group, group_seeds)
    ours = sorted((f for f in gated if f["arm"] == "gthr-v2"), key=lambda f: (reading.run_key(f)[1], controller.SEEDS.index(f["seed"])))
    if ours:
        print("\nThe global threshold's count: at the last value and as shipped\n\n| k | Seed | L0 at the last value | L0 as shipped | "
              "BatchTopK's L0 as shipped, same seed |\n|---|---|---|---|---|")
        reference = {reading.run_key(f)[1:]: f["eval"]["l0"] for f in gated if f["arm"] == "BatchTopK"}
        for f in ours:
            k = reading.run_key(f)[1]
            theirs = reference.get((k, f["seed"]))
            print(f"| {k} | {f['seed']} | {controller.last_value_l0(f):.2f} ({controller.last_value_l0(f) / k - 1:+.1%}) | "
                  f"{f['eval']['l0']:.2f} ({f['eval']['l0'] / k - 1:+.1%}) | {'n/a' if theirs is None else f'{theirs:.2f}'} |")
    if swept:
        print("\nThe tanh-penalty JumpReLU, as trained\n\n| Coefficient | Seed | L0 | Explained variance | Loss increase | Never fire |\n|---|---|---|---|---|---|")
        for f in sorted(swept, key=lambda f: (float(f["arm"].split("-x")[1]), f["seed"])):
            e = f["eval"]
            print(f"| {f['arm'].split('-x')[1]} | {f['seed']} | {e['l0']:.1f} | {e['explained_variance']:.4f} | {e['ce_delta']:.4f} | {percent(e['dead_frac'])} |")
        print("\nRead at each budget by interpolation between coefficients (linear in log L0), against BatchTopK count-matched, same seed\n")
        print("| k | Seed | Coefficients either side (their L0) | Explained variance | minus BatchTopK's | Loss increase | minus BatchTopK's |\n|---|---|---|---|---|---|---|")
        for k in (128, 256):
            for seed in controller.SEEDS:
                mine = sorted((f["eval"]["l0"], f) for f in swept if f["seed"] == seed)
                theirs = next((f["eval_matched"] for f in gated if f["arm"] == "BatchTopK" and reading.run_key(f)[1:] == (k, seed)), None)
                if not mine or theirs is None:
                    continue
                ev = reading.interpolate_at_target([(l0, f["eval"]["explained_variance"]) for l0, f in mine], k)
                loss = reading.interpolate_at_target([(l0, f["eval"]["ce_delta"]) for l0, f in mine], k)
                if ev is None:
                    print(f"| {k} | {seed} | not bracketed: L0 from {mine[0][0]:.0f} to {mine[-1][0]:.0f} | | | | |")
                    continue
                below, above = [x for x in mine if x[0] < k][-1], [x for x in mine if x[0] > k][0]
                sides = f"{above[1]['arm'].split('-x')[1]} ({above[0]:.0f}), {below[1]['arm'].split('-x')[1]} ({below[0]:.0f})"
                print(f"| {k} | {seed} | {sides} | {ev:.4f} | {ev - theirs['explained_variance']:+.4f} | {loss:.4f} | {loss - theirs['ce_delta']:+.4f} |")
    read = []
    for f in sorted(gated, key=lambda f: f["run"]):
        path = runs / f["run"] / "read-gate.json"
        if path.exists():
            read.append((f, json.loads(path.read_text())["by_batch_contexts"]["8"]))
    if read:
        print("\nThe cut's noise and the gate's elasticity on held-out batches of 8 contexts (mean over the runs read)\n\n"
              "| Arm | k | Runs | Coefficient of variation of the batch's cut | Elasticity at the cut | Elasticity at the run's own gate |\n|---|---|---|---|---|---|")
        groups: dict = {}
        for f, row in read:
            groups.setdefault((f["arm"], reading.run_key(f)[1]), []).append(row)
        for (arm, k), rows in sorted(groups.items()):
            mean = lambda key: statistics.fmean(row[key] for row in rows)  # noqa: E731
            print(f"| {arm} | {k} | {len(rows)} | {mean('cut_cv'):.1%} | {mean('elasticity_at_cut'):.2f} | {mean('elasticity_at_gate'):.2f} |")
    _readouts(finals, runs)


def finetune_tables(finals: list[dict], runs: Path) -> None:
    """Stage 3b: the four fine-tune arms and the rule."""
    _matched_summary(finals)
    verdict = finetune.rule(finals)
    print(f"\nImplementation check: {verdict['check']}")
    if verdict["cells"]:
        print("\n| k | Seed | KC's loss increase against KA's | against KB's | More than 5% under both |\n|---|---|---|---|---|")
        for (k, seed), cell in sorted(verdict["cells"].items()):
            print(f"| {k} | {seed} | {cell['vs_KA']:+.1%} | {cell['vs_KB']:+.1%} | {'yes' if cell['ok'] else 'no'} |")
    outcome = {True: "PASSES", False: "FAILS", None: "is not judged"}[verdict["passed"]]
    print(f"\nStage 3b {outcome}.")
    if verdict["dense"]:
        print("KC has a larger dense share than KA at " + ", ".join(f"k={k} seed {s}" for k, s in verdict["dense"])
              + ": the plan calls for the rerun with a rank-2 adapter, and the rule then applies to those runs.")


def pilot_tables(finals: list[dict], runs: Path) -> None:
    print("| Pilot | L0 as trained | Matched loss increase (validation rows) | Matched explained variance | KL |\n|---|---|---|---|---|")
    for f in sorted(finals, key=lambda f: f["run"]):
        m = f["eval_matched"]
        print(f"| {f['run']} | {f['eval']['l0']:.2f} | {m['ce_delta']:.4f} | {m['explained_variance']:.4f} | {m['kl']:.4f} |")
    try:
        print(f"\nRates chosen: {finetune.chosen_rates(finals)}")
    except ValueError as error:
        print(f"\nRates not chosen yet: {error}")


def crosslayer_tables(finals: list[dict], runs: Path) -> None:
    """Stage 5a: BatchTopK under its four gates beside the threshold arm, per budget, and the rule."""
    by_key = {reading.run_key(f): f for f in finals}
    seeds = crosslayer.SEEDS
    for k in crosslayer.KS:
        target = t4.N_LAYERS * k
        cell: dict = {name: [] for name in ("training", *crosslayer.DEPLOYABLE, "gthr-v2")}
        for seed in seeds:
            scores = runs / f"s5-CL-BatchTopK-k{k}-s{seed}" / "scores.json"
            ours = by_key.get(("CL-gthr-v2", k, seed))
            if not scores.exists() or ours is None:
                cell = None
                break
            scored = json.loads(scores.read_text())["scores"]
            for name in ("training", *crosslayer.DEPLOYABLE):
                cell[name].append(scored[name])
            cell["gthr-v2"].append(ours["eval"])
        print(f"\nTotal budget {target}\n")
        if cell is None:
            print("not every seed is scored yet")
            continue
        print("| Gate | L0, by seed | FVU | Loss increase, all MLPs replaced | KL | Never fire | Largest per-layer L0 gap from BatchTopK in training |\n|---|---|---|---|---|---|---|")
        for name, label in (("training", "BatchTopK, its training selection"), ("published", "BatchTopK, the paper's per-latent thresholds"),
                            ("quantile", "BatchTopK, quantile-matched thresholds"), ("global", "BatchTopK, one calibrated threshold"),
                            ("gthr-v2", "One threshold, as trained")):
            rows = cell[name]
            gap = max(abs(a - b) for e, r in zip(rows, cell["training"]) for a, b in zip(e["l0_per_layer"], r["l0_per_layer"]))
            print(f"| {label} | {', '.join(f'{e['l0']:.1f}' for e in rows)} | {_pm([e['fvu'] for e in rows])} | "
                  f"{_pm([e['ce_delta'] for e in rows])} | {_pm([e['kl'] for e in rows])} | {percent(statistics.fmean(e['dead_frac'] for e in rows))} | {gap:.1f} |")
        verdict = crosslayer.rule(cell, target)
        d_fvu, d_loss = verdict["ours_deficit"]
        print(f"\nThe threshold arm: within 1% of the target in every seed: {'yes' if verdict['ours_on_target'] else 'no'}; "
              f"against BatchTopK in training: FVU {d_fvu:+.4f}, loss increase {d_loss:+.4f}; within both margins: {'yes' if verdict['ours_within'] else 'no'}.")
        for gate, text in verdict["deployable"].items():
            print(f"- BatchTopK, {gate}: {text}")
        print(f"Claim at this budget: {'yes' if verdict['claim'] else 'no'}")


def controller_reads(finals: list[dict], runs: Path) -> None:
    """Stage 1's reads from stage 2's checkpoints, and the count under a running-mean threshold."""
    seeds, by_key = controller.SEEDS, {reading.run_key(f): f for f in finals}

    def read(arm, k, name):
        return [json.loads((runs / f"c2-{arm}-k{k}-s{seed}" / name).read_text()) for seed in seeds
                if (runs / f"c2-{arm}-k{k}-s{seed}" / name).exists()]

    print("The cut's noise and the gate's elasticity on held-out batches (mean over seeds; batches of the size the run trained with)\n")
    print("| Arm | k | Coefficient of variation of the batch's cut | Elasticity at the cut | Elasticity at the run's own gate |\n|---|---|---|---|---|")
    for arm in sorted({key[0] for key in by_key}):
        contexts = arm.rsplit("-b", 1)[1]
        for k in controller.KS:
            rows = [r["by_batch_contexts"][contexts] for r in read(arm, k, "read-gate.json")]
            if rows:
                mean = lambda key: statistics.fmean(row[key] for row in rows)  # noqa: E731
                print(f"| {arm} | {k} | {mean('cut_cv'):.1%} | {mean('elasticity_at_cut'):.2f} | {mean('elasticity_at_gate'):.2f} |")
    print("\nBatchTopK's cut on held-out batches of each size, from the 32-context dictionaries\n\n| k | 8 contexts | 32 | 128 |\n|---|---|---|---|")
    for k in controller.KS:
        rows = read("BatchTopK-b32", k, "read-gate.json")
        print(f"| {k} | " + " | ".join(f"{statistics.fmean(r['by_batch_contexts'][n]['cut_cv'] for r in rows):.1%}" for n in ("8", "32", "128")) + " |")
    print("\nPrice per latent, about 1.0M tokens that no run trained on (32-context dictionaries)\n")
    print("| Arm | k | Live latents | 10th percentile | Median | 90th | 90th over 10th, by seed | Rank correlation with firing rate | with mean activation |\n|---|---|---|---|---|---|---|---|---|")
    ratios = []
    for arm in ("BatchTopK-b32", "warm-10+bw-0.03-b32"):
        for k in controller.KS:
            rows = read(arm, k, "read-price.json")
            if not rows:
                continue
            mean = lambda key: statistics.fmean(row[key] for row in rows)  # noqa: E731
            ratios += [row["p90_over_p10"] for row in rows]
            print(f"| {arm} | {k} | {mean('live'):.0f} | {mean('p10'):.3f} | {mean('p50'):.3f} | {mean('p90'):.3f} | "
                  f"{', '.join(f'{row['p90_over_p10']:.1f}' for row in rows)} | "
                  f"{mean('rank_correlation_with_firing_rate'):+.2f} | {mean('rank_correlation_with_mean_activation'):+.2f} |")
    if ratios:
        print(f"\nRatios from {min(ratios):.1f} to {max(ratios):.1f}; the plan's prediction for stage 3b from the largest: {finetune.predicted(max(ratios))}"
              f", from the smallest: {finetune.predicted(min(ratios))}.")
    averaged = Path("reports/data/2026-11-15-averaged-threshold.json")
    if averaged.exists():
        again = json.loads(averaged.read_text())
        print("\nThe new controller's L0 on the test rows: with the threshold as the last step left it, and with its running mean "
              "(memory of BatchTopK's own inference threshold); nothing trained again\n")
        print("| Arm | k | Last value, by seed | Furthest from k | Running mean, by seed | Furthest from k | Explained variance, last value | running mean |\n|---|---|---|---|---|---|---|---|")
        for arm in sorted({key[0] for key in by_key if key[0].startswith("gthr-v2")}):
            for k in controller.KS:
                if any(f"c2-{arm}-k{k}-s{seed}" not in again for seed in seeds):
                    continue  # its checkpoints were on a machine already destroyed
                last = [by_key[arm, k, seed]["eval"] for seed in seeds]
                mean = [again[f"c2-{arm}-k{k}-s{seed}"] for seed in seeds]
                far = lambda values: max(abs(v / k - 1) for v in values)  # noqa: E731
                print(f"| {arm} | {k} | {', '.join(f'{e['l0']:.2f}' for e in last)} | {far([e['l0'] for e in last]):.1%} | "
                      f"{', '.join(f'{e['l0']:.2f}' for e in mean)} | {far([e['l0'] for e in mean]):.1%} | "
                      f"{statistics.fmean(e['explained_variance'] for e in last):.4f} | {statistics.fmean(e['explained_variance'] for e in mean):.4f} |")


DEAD_ARMS = ("BatchTopK", "gthr-v2", "warm-10+bw-0.03")
DEAD_STEPS = (3750, 5000, 7500, 10000, 15000, 20000, 25000, 30000, 37499)


def _dead_read(runs: Path, name: str) -> dict | None:
    path = runs / name / "read-dead.json"
    return json.loads(path.read_text()) if path.exists() else None


def dead_logs(finals: list[dict], runs: Path) -> None:
    """Step 1 of the plan of 2026-11-16, as far as stage 4's logs and results go (its checkpoints were not kept)."""
    gated = [f for f in finals if "eval_matched" in f and run_key(f)[0] in DEAD_ARMS and run_key(f)[1] in dead.KS]
    traces = {f["run"]: _trace(runs, f["run"]) for f in gated}
    print("Dead latents three ways (mean over seeds; the held-out count needs a checkpoint)\n\n"
          "| Arm | k | Seeds | Never fire on the 1M evaluation tokens | Never fire on 10M held-out tokens | Silent for 10M tokens at the end of training | "
          "Most silent at any logged step |\n|---|---|---|---|---|---|---|")
    groups: dict = {}
    for f in gated:
        groups.setdefault(run_key(f)[:2], []).append(f)
    for (arm, k), members in sorted(groups.items(), key=lambda item: (item[0][1], DEAD_ARMS.index(item[0][0]))):
        reads = [r for r in (_dead_read(runs, f["run"]) for f in members) if r is not None]
        held = percent(statistics.fmean(r["held_out"]["never_fired"] for r in reads)) + f" ({len(reads)} read)" if reads else "not read"
        print(f"| {arm} | {k} | {len(members)} | {percent(statistics.fmean(f['eval_matched']['dead_frac'] for f in members))} | {held} | "
              f"{percent(statistics.fmean(traces[f['run']][-1]['dead_frac'] for f in members))} | "
              f"{percent(statistics.fmean(max(row['dead_frac'] for row in traces[f['run']]) for f in members))} |")
    print("\nShare of latents silent for 10M tokens, over training (the hand-over from BatchTopK's selection is at step 3,750)\n\n"
          f"| k | Arm | Seed | {' | '.join(f'{step:,}' for step in DEAD_STEPS)} |\n|---|---|---|{'---|' * len(DEAD_STEPS)}")
    for f in sorted(gated, key=lambda f: (run_key(f)[1], DEAD_ARMS.index(run_key(f)[0]), controller.SEEDS.index(f["seed"]))):
        by_step = {row["step"]: row for row in traces[f["run"]]}
        near = lambda step: by_step[min(by_step, key=lambda s: abs(s - step))]  # noqa: E731
        print(f"| {run_key(f)[1]} | {run_key(f)[0]} | {f['seed']} | {' | '.join(percent(near(step)['dead_frac']) for step in DEAD_STEPS)} |")
    print("\nThe auxiliary loss's unweighted error (the dead latents' reconstruction of the residual, as a share of the residual's variance; "
          "1 is no better than nothing), over the logged steps on which a latent was dead\n\n| Arm | k | Runs | Lowest | Mean | Highest |\n|---|---|---|---|---|---|")
    for (arm, k), members in sorted(groups.items(), key=lambda item: (item[0][1], DEAD_ARMS.index(item[0][0]))):
        errors = [row["aux_loss"] * 32 for f in members for row in traces[f["run"]] if row["dead_frac"] > 0]
        print(f"| {arm} | {k} | {len(members)} | {min(errors):.4f} | {statistics.fmean(errors):.4f} | {max(errors):.4f} |")


def dead_tables(finals: list[dict], runs: Path) -> None:
    """The plan of 2026-11-16: the pilots, the tuned setting, both arms at both settings, the outcome at k = 256."""
    finals = [f for f in finals if "eval_matched" in f and run_key(f)[1] in dead.KS]
    reads = {f["run"]: r for f in finals if (r := _dead_read(runs, f["run"])) is not None}
    pilots = sorted((f for f in finals if f["run"].startswith("dl-BatchTopK+") and f["seed"] == dead.PILOT_SEED), key=lambda f: (run_key(f)[1], f["run"]))
    print("The pilots: BatchTopK on seed 0 (the first row at each budget is stage 4's run under T1's setting)\n\n"
          "| k | Window | Coefficient | Validation explained variance | Test explained variance | Loss increase | Never fire on the 1M evaluation tokens | "
          "Never fire on 10M held-out tokens | Silent for 10M tokens at the end |\n|---|---|---|---|---|---|---|---|---|")
    for k in dead.KS:
        reference = [f for f in finals if run_key(f) == ("BatchTopK", k, dead.PILOT_SEED)]
        for f in reference + [p for p in pilots if run_key(p)[1] == k]:
            r, e = reads.get(f["run"]), f["eval_matched"]
            setting = dead.T1_SETTING if f in reference else (r["aux"]["dead_tokens"], r["aux"]["coefficient"]) if r else None
            cells = ["n/a", "n/a"] if setting is None else [f"{setting[0] / 1e6:g}M", f"1/{round(1 / setting[1])}"]
            print(f"| {k} | {cells[0]} | {cells[1]} | {'not read' if r is None else format(r['val']['explained_variance'], '.4f')} | {e['explained_variance']:.4f} | "
                  f"{e['ce_delta']:.4f} | {percent(e['dead_frac'])} | {'not read' if r is None else percent(r['held_out']['never_fired'])} | "
                  f"{'not read' if r is None else percent(r['training']['silent'])} |")
    try:
        tuned = dead.chosen([r for r in reads.values() if r["aux"] is not None])
    except ValueError as error:
        print(f"\nNo tuned setting yet: {error}.")
        return
    print("\nTuned setting: " + "; ".join(f"k = {k}: window {tuned[k][0] / 1e6:g}M tokens, coefficient 1/{round(1 / tuned[k][1])}" for k in dead.KS))
    print("\nBoth arms at both settings, count-matched (mean over the seeds present)\n\n| k | Arm | Setting | Seeds | Explained variance | Loss increase | "
          "Never fire on the 1M evaluation tokens | Never fire on 10M held-out tokens | Silent for 10M tokens at the end |\n|---|---|---|---|---|---|---|---|---|")
    for k in dead.KS:
        for arm in dead.ARMS:
            for setting, label in ((dead.T1_SETTING, "T1's"), (tuned[k], "tuned")):
                members = [f for f in finals if run_key(f)[:2] == (dead.arm_name(arm, setting), k)]
                if not members:
                    continue
                m, rs = [f["eval_matched"] for f in members], [reads[f["run"]] for f in members if f["run"] in reads]
                held = f"{percent(statistics.fmean(r['held_out']['never_fired'] for r in rs))} ({len(rs)} read)" if rs else "not read"
                silent = f"{percent(statistics.fmean(r['training']['silent'] for r in rs))} ({len(rs)} read)" if rs else "not read"
                print(f"| {k} | {arm} | {label} | {len(members)} | {_pm([e['explained_variance'] for e in m])} | {_pm([e['ce_delta'] for e in m])} | "
                      f"{percent(statistics.fmean(e['dead_frac'] for e in m))} | {held} | {silent} |")
    pairs = [(dead.arm_name(dead.ARMS[1], setting), dead.arm_name(dead.ARMS[0], setting)) for k in dead.KS for setting in (dead.T1_SETTING, tuned[k])]
    for k in dead.KS:
        _versus(finals, f"The warm start against BatchTopK at k = {k}, count-matched, setting against the same setting",
                [(dead.arm_name(dead.ARMS[1], s), dead.arm_name(dead.ARMS[0], s)) for s in (dead.T1_SETTING, tuned[k])], [k], dead.SEEDS)
    del pairs
    warm = sorted((f for f in finals if run_key(f)[0].startswith(dead.ARMS[1]) and f["run"] in reads and "thresholds" in reads[f["run"]]), key=lambda f: f["run"])
    if warm:
        print("\nRead 3: the warm start's thresholds against firing rates on the held-out tokens\n\n| Run | Rank correlation of threshold with firing rate | "
              "of threshold over mean activation with firing rate | Median threshold by decade of firing rate, rarest first |\n|---|---|---|---|")
        for f in warm:
            t = reads[f["run"]]["thresholds"]
            decades = ", ".join(f"1e{row['log10_rate'][0]}: {row['median_threshold']:.3f}" for row in t["by_rate_decade"])
            print(f"| {f['run']} | {t['rank_correlation_with_firing_rate']:+.2f} | {t['rank_correlation_of_threshold_over_mean_activation_with_firing_rate']:+.2f} | {decades} |")
    reach = []
    for f in sorted(finals, key=lambda f: (run_key(f)[1], f["run"])):
        rows = [row for row in _trace(runs, f["run"]) if "aux_reached" in row and row["dead_frac"] > 0]
        if rows:
            coefficient = yaml.safe_load((runs / f["run"] / "config.yaml").read_text())["trainable"]["aux"]["coefficient"]
            late = [row for row in rows if row["step"] >= 30000]
            reach.append((f, rows, late, coefficient))
    if reach:
        print("\nWhat the auxiliary loss can reach: the share of dead latents with a positive pre-activation somewhere in the batch, and the "
              "loss's unweighted error (1 is no better than nothing), over the logged steps with a dead latent\n\n"
              "| Run | Share reached, mean | from step 30,000 | Unweighted error, mean | lowest | Most silent at any logged step, by its own window | Silent at the end, by its own window |\n|---|---|---|---|---|---|---|")
        for f, rows, late, coefficient in reach:
            trace = _trace(runs, f["run"])
            print(f"| {f['run']} | {percent(statistics.fmean(r['aux_reached'] for r in rows))} | "
                  f"{percent(statistics.fmean(r['aux_reached'] for r in late)) if late else 'n/a'} | "
                  f"{statistics.fmean(r['aux_loss'] / coefficient for r in rows):.3f} | {min(r['aux_loss'] / coefficient for r in rows):.3f} | "
                  f"{percent(max(r['dead_frac'] for r in trace))} | {percent(trace[-1]['dead_frac'])} |")
    print("\nThe rule, read at each budget (the outcome is the one at k = 256)\n")
    for k in dead.KS:
        cell = dead.read_budget(finals, tuned, k)
        if cell is None:
            print(f"- k = {k}: not every run is in.")
            continue
        correlations = [reads[f["run"]]["thresholds"]["rank_correlation_with_firing_rate"] for f in warm if run_key(f)[1] == k]
        mechanism = all(c > dead.MECHANISM_CORRELATION for c in correlations) if correlations else None
        lead = cell["lead"]
        print(f"- k = {k}: best settings {cell['best']}; dead rate {percent(cell['dead'][dead.ARMS[0]])} for BatchTopK and {percent(cell['dead'][dead.ARMS[1]])} for the warm start "
              f"({'within' if cell['dead_matched'] else 'more than'} 2 points); the warm start {lead['standing']} (explained variance {lead['d_ev']:+.4f}, "
              f"by seed {', '.join(f'{d:+.4f}' for d in lead['d_ev_by_seed'])}; loss increase {lead['d_loss_share']:+.1%}); a pilot halved BatchTopK's dead rate: {cell['halved']}; "
              f"read 3 shows the mechanism: {mechanism}. Outcome: {dead.outcome(finals, tuned, mechanism, k)}.")


def _neuron_rows(finals: list[dict], setting) -> None:
    by_cell: dict = {}
    for f in finals:
        test, arm, k, seed = neurons.key(f)
        if test == setting.test and "eval_matched" in f:
            by_cell.setdefault((k, arm), []).append(f)
    doubled = setting.test in neurons.LONG.values()
    print(f"\n### {setting.model}{' (doubled cells: twice the steps; these runs are the ones the rule reads)' if doubled else ''}\n\n| K | Share | Arm | Seeds | Active, matched (on target) | KL | Loss increase | Never kept | "
          "Lead of the learned mask, by seed |\n|---|---|---|---|---|---|---|---|---|")
    total = setting.n_layers * setting.n_neurons
    order = [neurons.LEARNED, *neurons.UNTRAINED, *neurons.REFERENCES, *neurons.MODIFYING]
    for (k, arm), members in sorted(by_cell.items(), key=lambda item: (item[0][0], order.index(item[0][1]) if item[0][1] in order else 99, item[0][1])):
        m = [f["eval_matched"] for f in members]
        on = all(neurons.on_target(e, k) for e in m)
        lead = neurons.lead(finals, neurons.LEARNED, arm, setting, k) if arm != neurons.LEARNED else None
        lead_text = "" if lead is None else f"{', '.join(f'{v:+.0%}' for v in lead['by_seed'])} ({lead['standing']})"
        print(f"| {k} | {k / total:.0%} | {arm} | {len(members)} | {statistics.fmean(e['active'] for e in m):.0f} ({'yes' if on else 'NO'}) | "
              f"{_pm([e['kl'] for e in m])} | {_pm([e['ce_delta'] for e in m])} | {percent(statistics.fmean(e['never_active_frac'] for e in m))} | {lead_text} |")


def neuron_tables(finals: list[dict], runs: Path) -> None:
    """The plan of 2026-11-17, gates 1 and 3: every arm at a matched count, the best untrained arm, the rule."""
    finals = [f for f in finals if f["run"].split("-")[0] in ("ng", "nq", "nq15", "ngl", "nql", "nq15l")]
    for setting in (neurons.GPT2, neurons.QWEN, neurons.QWEN15):
        if any(neurons.key(f)[0] == setting.test for f in finals):
            _neuron_rows(finals, setting)
            if setting.test in neurons.LONG and any(neurons.key(f)[0] == neurons.LONG[setting.test] for f in finals):
                _neuron_rows(finals, dataclasses.replace(setting, test=neurons.LONG[setting.test]))
    print("\n### The best untrained arm, the learned mask's lead over it, and the reference\n\n| Model | K | Best untrained | Lead by seed | "
          "Standing | Learned KL over attribution KL |\n|---|---|---|---|---|---|")
    for setting in (neurons.GPT2, neurons.QWEN, neurons.QWEN15):
        competitors = neurons.UNTRAINED if setting.test != "nq15" else [a for a in neurons.gate3_arms(finals) if a in neurons.UNTRAINED]
        for k in neurons.budgets(setting):
            best = neurons.best_untrained(finals, setting, k, competitors)
            lead = neurons.lead(finals, neurons.LEARNED, best, setting, k) if best else None
            mine, ref = neurons.mean_kl(finals, setting, neurons.LEARNED, k), neurons.mean_kl(finals, setting, "attribution", k)
            if best is None and mine is None:
                continue
            print(f"| {setting.model} | {k} | {best or 'not all in'} | {'' if lead is None else ', '.join(f'{v:+.1%}' for v in lead['by_seed'])} | "
                  f"{'' if lead is None else lead['standing']} | {'' if mine is None or ref is None else f'{mine / ref:.2f}'} |")
    print("\n### The share at which KL falls under 0.1 nats (interpolated in log share)\n")
    for setting in (neurons.GPT2, neurons.QWEN):
        for arm in (neurons.LEARNED, "topk-uniform", "attribution"):
            crossing = neurons.kl_crossing(finals, setting, arm)
            print(f"- {setting.model}, {arm}: {'none of the five budgets' if crossing is None else f'{crossing:.1%}'}")
    checks = [f for f in finals if f.get("validation")]
    if checks:
        print("\n### Validation points of trained runs (KL at 90% and at 100% of training)\n\n| Run | 90% | 100% | Change |\n|---|---|---|---|")
        for f in sorted(checks, key=lambda f: f["run"]):
            v = f["validation"]
            change = v[-1]["kl"] / v[0]["kl"] - 1 if len(v) > 1 else None
            print(f"| {f['run']} | {v[0]['kl']:.4f} | {v[-1]['kl']:.4f} | {'' if change is None else f'{change:+.1%}'} |")
    one = neurons.gate1(finals)
    print(f"\nGate 1 outcome: {one['outcome'] or 'not every cell is in'}")
    if any(neurons.key(f)[0] == "nq15" for f in finals):
        arms = neurons.gate3_arms(finals)
        print(f"Gate 3 outcome (arms {arms}): {neurons.gate3(finals, arms)['outcome'] or 'not every cell is in'}")


def _threshold_agreement(runs: Path, names: list[str]) -> float | None:
    """Mean Spearman correlation of thresholds over all neurons between every pair of seeds' checkpoints."""
    import itertools

    import torch

    from lsae.evaluation.reads import rank_correlation

    tensors = []
    for name in names:
        path = runs / name / "checkpoint.pt"
        if not path.exists():
            return None
        tensors.append(torch.load(path, map_location="cpu", weights_only=True)["trainable"]["threshold"].flatten().numpy())
    pairs = [rank_correlation(a, b) for a, b in itertools.combinations(tensors, 2)]
    return statistics.fmean(pairs) if pairs else None


def _ablation_block(finals: list[dict], t3_finals: dict, spec, runs: Path) -> None:
    setting, ks, seed = spec.setting, spec.ks, spec.sweep_seed
    reading = neuron_ablations.reading(finals, spec)
    print(f"\n## {setting.model}\n\n| Ablation | K | Learned mask's lead, by seed | Mean | Within 15% |\n|---|---|---|---|---|")
    for ablation, by_k in reading["rows"].items():
        for k, lead in by_k.items():
            if lead is None:
                print(f"| {ablation} | {k} | not all in | | |")
                continue
            print(f"| {ablation} | {k} | {', '.join(f'{v:+.1%}' for v in lead['by_seed'])} | {lead['mean']:+.1%} | {'yes' if lead['mean'] < neuron_ablations.WITHIN else 'no'} |")
    print("\nWith dropped neurons at zero: the learned mask's lead over top-k under the same off value\n\n| K | Off value | Lead by seed | Mean |\n|---|---|---|---|")
    for k in ks:
        for label, lead in (("zero", reading["zero_off"][k]), ("mean", neurons.lead(finals, neurons.LEARNED, "topk-uniform", setting, k))):
            if lead is not None:
                print(f"| {k} | {label} | {', '.join(f'{v:+.1%}' for v in lead['by_seed'])} | {lead['mean']:+.1%} |")
    stops = reading["stops"]
    print(f"\nStops the direction: {'not every run is in' if stops is None else (', '.join(stops) or 'none')}")
    print(f"\n### The fixed coefficient: where each value lands (seed {seed}, as trained)\n\n| K | Factor | Coefficient | Active | Miss from K |\n|---|---|---|---|---|")
    for k in ks:
        points = neuron_ablations.sweep_points(finals, t3_finals, k, spec)
        if points is None:
            print(f"| {k} | sweep not complete | | | |")
            continue
        for factor, (coefficient, active) in zip(neuron_ablations.SWEEP, points):
            print(f"| {k} | x{factor:g} | {coefficient:.3g} | {active:.0f} | {active / k - 1:+.1%} |")
        interp = next((f for f in finals if f["run"] == f"{setting.test}-M-fixed-interp-K{k}-s{seed}"), None)
        if interp is not None:
            print(f"| {k} | interpolated | | {interp['eval']['active']:.0f} | {interp['eval']['active'] / k - 1:+.1%} |")
    print(f"\n### The learned mask's allocation across layers, matched, mean over seeds\n\n| K | Active by layer |\n|---|---|")
    for k in neurons.budgets(setting):
        cell = list(neurons._cell(finals, setting, neurons.LEARNED, k).values())
        if cell:
            mean = [statistics.fmean(layer) for layer in zip(*[e["active_per_layer"] for e in cell])]
            print(f"| {k} | {', '.join(f'{v:.0f}' for v in mean)} |")
    print("\n### Rank agreement of thresholds between seeds (Spearman over all neurons, mean over pairs)\n")
    for k in neurons.budgets(setting):
        names = [f"{spec.old}-M-dual-K{k}-s{s}" if k in setting.budgets else f"{setting.test}-M-dual-K{k}-s{s}" for s in neurons.SEEDS]
        agreement = _threshold_agreement(runs, names)
        print(f"- K = {k}: {'checkpoints not all here' if agreement is None else f'{agreement:.3f}'}")


def neuron_ablation_tables(finals: list[dict], runs: Path) -> None:
    """Gate 2 of the plan of 2026-11-17 on GPT-2 small, and the final run matrix's repeat on Qwen2.5-0.5B: each
    ablation against the learned mask, the zero off value, the fixed-coefficient sweep, allocation, seed agreement."""
    t3_finals = {f["run"]: f for f in finals if f["run"].startswith(("t3-", "t3q-"))}
    finals = [f for f in finals if f["run"].startswith(("ng-", "ngl-", "nq-", "nql-"))]
    for spec in (neuron_ablations.GPT2, neuron_ablations.QWEN):
        _ablation_block(finals, t3_finals, spec, runs)


def neuron_price_tables(finals: list[dict], runs: Path) -> None:
    """Gate 2's price read (plan of 2026-11-17): the marginal read, its exact check, the average beside it, the prediction."""
    from lsae.evaluation.prices import prediction

    reads = {f["run"]: json.loads((runs / f["run"] / "read-prices.json").read_text())
             for f in finals if (runs / f["run"] / "read-prices.json").exists()}
    print("| Run | Neurons read | Marginal p10 | p50 | p90 | 90th over 10th | Share at or under zero | Rank agreement with the exact toggle | "
          "Exact p10 | Exact p90 | Exact ratio | Average read (h) ratio |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name, r in sorted(reads.items()):
        e = r["exact_spread"]
        print(f"| {name} | {r['read']} | {r['p10']:.2e} | {r['p50']:.2e} | {r['p90']:.2e} | {r['ratio']:.3g} | {r['share_not_positive']:.0%} | "
              f"{r['rank_correlation_marginal_exact']:+.2f} | {e['p10']:.2e} | {e['p90']:.2e} | {e['ratio']:.3g} | {r['h_spread']['ratio']:.1f} |")
    models = {"GPT-2 small": ("ng", "t3"), "Qwen2.5-0.5B": ("nq", "t3q"), "Qwen2.5-1.5B": ("nq15", "nq15l")}
    print()
    for model, tests in models.items():
        mine = {n: r for n, r in reads.items() if n.split("-")[0] in tests}
        topk = [r for n, r in sorted(mine.items()) if "topk-uniform" in n]
        learned = [r for n, r in sorted(mine.items()) if "M-dual" in n]
        if not (topk and learned):
            continue
        correlation = [r["rank_correlation_marginal_exact"] for r in topk + learned]
        verdict = prediction([r["ratio"] for r in topk], [r["ratio"] for r in learned], correlation)
        if verdict.startswith("read on the exact"):
            exact = prediction([r["exact_spread"]["ratio"] for r in topk], [r["exact_spread"]["ratio"] for r in learned], [1.0] * len(correlation))
            verdict += f"; on the exact figures alone: {exact}"
        width = lambda rows: statistics.fmean(r["p90"] - r["p10"] for r in rows)  # noqa: E731
        print(f"- {model}: prediction {verdict}. Width of the marginal read (90th minus 10th percentile): "
              f"{width(topk):.2e} under top-k, {width(learned):.2e} under learned thresholds ({width(topk) / width(learned):.1f} times narrower)")


def gate4_pilot_table(finals: list[dict], runs: Path) -> None:
    """Gate 4's pilot (plan of 2026-11-17): faithfulness on MIB's IOI test split against the share of MLP neurons kept."""
    path = runs / "g4-pilot-gpt2" / "final.json"
    if not path.exists():
        print("the pilot has not run")
        return
    f = json.loads(path.read_text())
    print(f"Examples kept: {f['examples']}\n")
    print("| Arm | K | Share kept | Faithfulness, by seed | Mean | Last-position KL, mean |\n|---|---|---|---|---|---|")
    for arm in ("B", "A", "topk-uniform", "attribution"):
        cells: dict = {}
        for r in f["arms"].get(arm, []):
            cells.setdefault(r["k"], []).append(r)
        for k, rows in sorted(cells.items()):
            print(f"| {arm} | {k} | {statistics.fmean(r['share'] for r in rows):.3f} | {', '.join(format(r['faithfulness'], '.3f') for r in rows)} | "
                  f"{statistics.fmean(r['faithfulness'] for r in rows):.3f} | {statistics.fmean(r['kl_last'] for r in rows):.4f} |")
    print(f"\nEvery neuron kept: faithfulness {f['full_budget']['faithfulness']:.4f}")
    r = f["reinitialised"]
    print(f"\nRe-initialised GPT-2 small at K = {r['k']}: arm B's lead over top-k on the last position's KL "
          f"{', '.join(f'{v:+.1%}' for v in r['lead_over_topk_random'])}; on the trained model {', '.join(f'{v:+.1%}' for v in r['lead_over_topk_trained'])}")
    a = f["answer"]
    print(f"\nThe pilot's answer: {a['answer']} (curve monotone and ending at the model: {a['curve_ok']}; control gains under half: {a['control_ok']})")


def _rise(runs: Path, name: str) -> tuple[float, float, float]:
    """The training KL in windows of 1% of the steps, after warm-up: (largest rise, later window over the lowest
    earlier one; the lowest window; the last window)."""
    rows = _trace(runs, name)
    cfg = yaml.safe_load((runs / name / "config.yaml").read_text())
    w = max(len(rows) // 100, 5)
    windows = [statistics.fmean(r["kl"] for r in rows[i:i + w]) for i in range(cfg["optim"]["warmup_steps"], len(rows) - w + 1, w)]
    lowest, rise = windows[0], 1.0
    for v in windows:
        lowest = min(lowest, v)
        rise = max(rise, v / lowest)
    return rise, min(windows), windows[-1]


def neuron_drift_table(finals: list[dict], runs: Path) -> None:
    """The drift check of 19 Nov: the learned mask at Qwen2.5-0.5B 30%, seed 42, with one setting changed."""
    from lsae.experiments import neurons
    k = neurons.DRIFT_K
    by_name = {f["run"]: f for f in finals}
    lpct = [by_name[f"nq-L-pct-K{k}-s{s}"]["eval_matched"]["kl"] for s in neurons.SEEDS]
    reference = statistics.fmean(lpct)
    print(f"L-pct (one threshold per layer) at K = {k}: test KL {reference:.4f} (mean of three seeds); fixed at or below {(1 - neurons.LEAD) * reference:.4f}\n")
    print("| Run | Steps | Rate | Kernel | Validation KL, end | Test KL, matched | Active, matched | Lower than L-pct by | Training KL: lowest after warm-up, end, largest rise |\n|---|---|---|---|---|---|---|---|---|")
    names = [f"nq-M-dual-K{k}-s42", f"nql-M-dual-K{k}-s42"] + [c["run"]["name"] for c in neurons.drift_configs()]
    variants = []
    for name in names:
        if name not in by_name:
            print(f"| {name} | not run |")
            continue
        f = by_name[name]
        cfg = yaml.safe_load((runs / name / "config.yaml").read_text())
        rise, low, end = _rise(runs, name)
        em = f["eval_matched"]
        print(f"| {name} | {f['steps']} | {cfg['optim']['lr']:g} | {cfg['trainable']['mask']['bandwidth']:g} | {f['validation'][-1]['kl']:.4f} | "
              f"{em['kl']:.4f} | {em['active']:.0f} | {1 - em['kl'] / reference:+.1%} | {low:.3f}, {end:.3f}, x{rise:.2f} |")
        if name in [c["run"]["name"] for c in neurons.drift_configs()]:
            variants.append((f["validation"][-1]["kl"], name, em["kl"]))
    if len(variants) == 4:
        _, name, kl = min(variants)
        gain = 1 - kl / reference
        outcome = "fixed" if gain >= neurons.LEAD else "gap closed" if gain > 0 else "not fixed"
        print(f"\nRead (lowest validation KL): {name}, test KL {kl:.4f}, {gain:+.1%} against L-pct: **{outcome}** (one seed: preliminary)")


def neuron_joint_table(finals: list[dict], runs: Path) -> None:
    """The joint correction test of 19 Nov: the joint arm against top-k with the correction, cell by cell, and the rule."""
    from lsae.experiments import neurons
    finals = [f for f in finals if neurons._NAME.fullmatch(f["run"])]
    r = neurons.joint_reading(finals)
    arms = (neurons.JOINT, neurons.JOINT_COMPETITOR, "M-dual+rcorr", neurons.LEARNED)
    print("| Model | K | Arm | Seeds | Active, matched | KL | Joint lower by, by seed | Standing |\n|---|---|---|---|---|---|---|---|")
    for model, k, _ in neurons.JOINT_CELLS:
        setting = neurons.MODELS[model]
        cell = r["cells"].get((model, k))
        for arm in arms:
            scored = neurons._cell(finals, setting, arm, k)
            if not scored:
                continue
            kls = [scored[s]["kl"] for s in sorted(scored)]
            mark = ", ".join(f"{v:+.1%}" for v in cell["by_seed"]) if cell and arm == neurons.JOINT_COMPETITOR else ""
            standing = f"{cell['standing']} (mean {cell['mean']:+.1%})" if cell and arm == neurons.JOINT_COMPETITOR else ""
            print(f"| {setting.model} | {k} | {arm} | {len(kls)} | {statistics.fmean(v['active'] for v in scored.values()):.0f} | {_pm(kls)} | {mark} | {standing} |")
    verdict = {None: "not every run is in", True: "the correction becomes part of the method",
               False: "the correction stays a stronger competitor"}[r["method"]]
    print(f"\nRule (beats at 5% on both models): **{verdict}**")


def neuron_diagnosis_table(finals: list[dict], runs: Path) -> None:
    """The drift diagnosis of 20 Nov: matched-count validation curves, and the measurements on frozen snapshots."""
    def load(name):
        path = runs / name / "diagnosis.json"
        return json.loads(path.read_text()) if path.exists() else None
    curves = [("nq-M-dual-snap-K35016-s42", "Qwen 30%, rate 0.1 (drifting)"), ("ng-M-dual-snap-K11064-s42", "GPT-2 30% (healthy)"),
              ("nq-M-dual-snap-K5832-s42", "Qwen 5% (healthy)"), ("nq-M-dual-acc4-K35016-s42", "Qwen 30%, four times the batch"),
              ("nq-M-dual-frozen-K35016-s42", "Qwen 30%, multiplier frozen"), ("nq-M-dual-perlayer-snap-K35016-s42", "Qwen 30%, one budget per layer"),
              ("nq-M-dual-bw0.4-K35016-s42", "Qwen 30%, kernel 0.4"), ("nq-M-dual-lr0.01-long-K35016-s42", "Qwen 30%, rate 0.01, four times the steps"),
              ("nq-topk-uniform+rcorr-curve-K35016-s42", "Qwen 30%, top-k with the correction")]
    print("| Run | What it is | Validation KL at K, by fraction of training (0, 10%, 20%, ... 100%) | Early low | Peak after it | End |\n|---|---|---|---|---|---|")
    for name, what in curves:
        d = load(name)
        if d is None:
            print(f"| {name} | {what} | not run |")
            continue
        t = d["trajectory"]
        n = t[-1]["step"]
        picks = [min(t, key=lambda p: abs(p["step"] - f * n)) for f in [i / 10 for i in range(11)]]
        kls = [p["kl"] for p in t]
        early = min(range(1, len(kls)), key=lambda i: kls[i] if t[i]["step"] <= 0.2 * n else float("inf"))
        peak = max(kls[early:])
        print(f"| {name} | {what} | {' '.join(f'{p[chr(107) + chr(108)]:.3f}' for p in picks)} | {kls[early]:.3f} | {peak:.3f} (x{peak / kls[early]:.2f}) | {kls[-1]:.3f} |")
    print("\nMeasurements (medians over layers or neurons):\n")
    print("| Run | Point | Step | Threshold (median) | Step / threshold | Band share | Scored tokens a step | In-band tokens a neuron a step | Gradient mean / spread (KL) | Share under 0.5 | Sign agreement, estimate vs real | Rank correlation |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name, what in curves[:3]:
        d = load(name)
        if d is None or "measured" not in d:
            continue
        cfg = yaml.safe_load((runs / name / "config.yaml").read_text())
        store = json.loads((Path(cfg["data"]["token_file"]).with_suffix(".json")).read_text()) if Path(cfg["data"]["token_file"]).with_suffix(".json").exists() else None
        length = store["context_length"] if store else None
        scored = cfg["data"]["batch_contexts"] * (length - 1) if length else None
        for point, m in d["measured"].items():
            band = statistics.median(r["band_share"] for r in m["units"])
            print(f"| {name} | {point} | {d['points'][point]} | {statistics.median(r['theta_median'] for r in m['units']):.2f} | "
                  f"{statistics.median(r['step_over_theta'] for r in m['units']):.3f} | {band:.3f} | {scored} | {band * scored:.0f} | "
                  f"{m['consistency']['kl']['median_ratio']:.2f} | {m['consistency']['kl']['share_under_half']:.2f} | "
                  f"{m['direction']['sign_agreement']:.2f} | {m['direction']['rank_correlation']:.2f} |")
    print("\nAt the middle point (the drifting run's worst snapshot; the healthy runs at the same fraction):\n")
    print("| Run | KL drifted / start | Most KL recovered by putting one layer back | Layers back, summed | Start choice at drifted budgets | Drifted choice at start budgets | Count per token, 1st / 10th percentile of K | KL, tenth with fewest / rest |\n|---|---|---|---|---|---|---|---|")
    for name, what in curves[:3]:
        d = load(name)
        if d is None or "measured" not in d:
            continue
        m = d["measured"]["mid"]
        ld, b, s = m["layer_damage"], m["budgets_or_choice"], m["starvation"]
        best = max(ld["layers"], key=lambda r: r["recovered"])
        print(f"| {name} | {ld['drifted_kl']:.3f} / {ld['start_kl']:.3f} | layer {best['layer']}: {best['recovered']:+.4f} | "
              f"{sum(r['recovered'] for r in ld['layers']):+.3f} | {b['start_choice_drifted_budgets']['kl']:.3f} | "
              f"{b['drifted_choice_start_budgets']['kl']:.3f} | {s['count_over_k']['0.01']:.2f} / {s['count_over_k']['0.1']:.2f} | "
              f"{s['kl_fewest_tenth']:.3f} / {s['kl_rest']:.3f} |")


def neuron_rate_table(finals: list[dict], runs: Path) -> None:
    """The rate choice in all twelve cells (addenda of 21 and 23 Nov) and the fair correction test of 23 Nov."""
    from lsae.experiments import neurons as N
    finals = [f for f in finals if N._NAME.fullmatch(f["run"])]
    cells = N.REMAINING_CELLS + N.RATE_CELLS
    r = N.rate_reading(finals, cells)
    print("| Model | K | Share | Validation KL at K, rate 0.1 | rate 0.01 | Rate kept | Best untrained | Lead by seed | Standing | At rate 0.1 | Rate 0.01's test KL against rate 0.1's |\n|---|---|---|---|---|---|---|---|---|---|---|")
    for (test, k), c in sorted(r["cells"].items(), key=lambda x: (N.SETTINGS[x[0][0]].n_neurons, x[0][1])):
        S = N.SETTINGS[test]
        old = N.lead(finals, N.LEARNED, c["best_untrained"], S, k)
        print(f"| {S.model} | {k} | {k / (S.n_layers * S.n_neurons):.0%} | {c['validation'][0.1]:.4f} | {c['validation'][0.01]:.4f} | {c['rate']:g} | "
              f"{c['best_untrained']} | {', '.join(f'{v:+.0%}' for v in c['lead']['by_seed'])} | {c['standing']} | {old['mean']:+.0%} ({old['standing']}) | {c['cost_at_rate_0_01']:+.1%} |")
    print(f"\nCells read: {len(r['cells'])} of {len(cells)}. High-share limit lifted (lead at Qwen2.5-0.5B 30% and 50% and Qwen2.5-1.5B 30%): **{N.rate_reading(finals)['high_shares']}**")
    f = N.fair_reading(finals)
    if f is None:
        return
    print(f"\nFair correction test, Qwen2.5-0.5B K = {N.DRIFT_K}: correction rates chosen {f['rates']}\n")
    print("| Arm | Seeds | Active, matched | KL | Lower than top-k with the correction by, by seed | Standing |\n|---|---|---|---|---|---|")
    for arm, key in ((N.JOINT_SLOW, "joint"), (f["competitor"], None), (N.SLOW, "mask_alone")):
        cell = N._cell(finals, N.QWEN, arm, N.DRIFT_K)
        kls = [cell[s]["kl"] for s in N.SEEDS if s in cell]
        v = f[key] if key else None
        print(f"| {arm} | {len(kls)} | {statistics.fmean(c['active'] for c in cell.values()):.0f} | {_pm(kls)} | "
              f"{', '.join(format(x, '+.1%') for x in v['by_seed']) if v else ''} | {v['standing'] + f' (mean {v[chr(109)+chr(101)+chr(97)+chr(110)]:+.1%})' if v else ''} |")


def neuron_all_table(finals: list[dict], runs: Path) -> None:
    """Every arm that has run under the neuron plans (lead author, 25 Nov): test KL at a matched count per model and
    share, with what each arm trains; then the loss increase for the same rows and cells. Everything is read from
    ``runs/`` (results, configs, the circuit check's files); ``lsae.experiments.allarms`` holds the grouping and flags."""
    import yaml

    from lsae.experiments import allarms as A
    from lsae.experiments import neurons as N

    cols = A.columns()
    col_of = {(model, k): i for i, (model, _, k) in enumerate(cols)}
    named = [f for f in finals if A.run_key(f["run"])]
    reading = N.rate_reading([f for f in named if f["run"].split("-")[0] not in A.T3], N.REMAINING_CELLS + N.RATE_CELLS)
    kept = {(A.MODEL_OF[test], k): c["rate"] for (test, k), c in reading["cells"].items()}
    configs: dict = {}

    def config_of(directory: Path) -> dict | None:
        if directory not in configs:
            path = directory / "config.yaml"
            configs[directory] = yaml.safe_load(path.read_text()) if path.exists() else None
        return configs[directory]

    later = {A.run_key(f["run"])[1] for f in named if A.run_key(f["run"])[0] not in A.T3}
    rows: dict = {}
    outside: list[str] = []

    def add(final: dict, directory: Path, set_aside: str | None = None) -> None:
        test, arm, k, seed = A.run_key(final["run"])
        model = A.MODEL_OF[test]
        if (model, k) not in col_of:
            outside.append(final["run"])
            return
        if test in A.T3 and arm in later and set_aside is None:
            return   # run again under the later plans: shown there, at a matched count
        config = config_of(directory)
        start = (config or {}).get("run", {}).get("init_from")
        source_dir = runs / Path(start).name if start else None
        source = config_of(source_dir) if source_dir else None
        source_final = json.loads((source_dir / "final.json").read_text()) if source_dir and (source_dir / "final.json").exists() else None
        variant = f"set aside: {set_aside}" if set_aside else "twice the steps" if test in A.DOUBLED else "T3's run" if test in A.T3 else ""
        rows.setdefault((arm, variant), {}).setdefault((model, k), []).append(
            {"final": final, "config": config, "seed": seed, "test": test, "set_aside": set_aside is not None,
             "threshold_rate": A.threshold_rate(config, final["steps"], source) if config else None,
             "parameters": A.trained_parameters(config, model, final["steps"]) if config else None,
             "steps": A.steps_text(final["steps"], source_final["steps"] if source_final else None),
             "rate": A.rate_text(config, final["steps"], source) if config else "?"})

    for f in named:
        add(f, runs / f["run"])
    for path in sorted((runs / "_superseded").glob("*/*/final.json")):
        f = json.loads(path.read_text())
        if A.run_key(f.get("run", "")):
            add(f, path.parent, set_aside=path.parent.parent.name)
    failed: dict = {}
    for directory in sorted(runs.iterdir()):
        key = A.run_key(directory.name)
        if key and directory.is_dir() and not (directory / "final.json").exists():
            test, arm, k, seed = key
            variant = "twice the steps" if test in A.DOUBLED else ""
            failed.setdefault((arm, variant), {}).setdefault((A.MODEL_OF[test], k), []).append(directory.name)
            rows.setdefault((arm, variant), {})

    def superseded(arm: str, variant: str, cell: tuple, members: list[dict]) -> bool:
        if any(m["set_aside"] for m in members):
            return True
        if variant == "" and cell in rows.get((arm, "twice the steps"), {}):
            return True
        return any(cell in rows.get((arm + N.TUNED.removeprefix(N.JOINT_COMPETITOR), v), {}) for v in ("", "twice the steps"))

    def by_model(row: dict, field) -> str:
        values: dict = {}
        for (model, _), members in row.items():
            values.setdefault(model, set()).update(field(m) for m in members if m["config"])
        distinct = {tuple(sorted(v)) for v in values.values()}
        if len(distinct) == 1:
            return " or ".join(next(iter(distinct)))
        return "; ".join(f"{A.MODEL_NAMES[m]}: {' or '.join(sorted(values[m]))}" for m in ("gpt2", "qwen", "qwen15") if values.get(m))

    def meta(row: dict) -> list[str]:
        if not row:
            return ["", "", "", ""]
        return [by_model(row, lambda m: A.count_text(m["parameters"][0])), by_model(row, lambda m: A.count_text(m["parameters"][1])),
                by_model(row, lambda m: m["steps"]), by_model(row, lambda m: m["rate"])]

    # the circuit check: faithfulness on MIB IOI (GPT-2 small), from the design check's and the pilot's own files
    circuit: dict = {}
    share_k = {k: (model, k) for model, _, k in cols if model == "gpt2"}

    def circuit_add(label: str, k: int, value: float, flags: str = "") -> None:
        if k in share_k:
            circuit.setdefault(label, {}).setdefault(share_k[k], {"values": [], "flags": flags})["values"].append(value)

    for file, tag in (("stC-design-gpt2/final.json", "design check"), ("stC-design-gpt2/prompt_baseline.json", "design check, per-prompt baselines")):
        path = runs / file
        if path.exists():
            for r in json.loads(path.read_text())["rows"]:
                if tag.endswith("baselines") and not r["arm"].startswith("prompt-"):
                    continue
                circuit_add(f"{r['arm']} ({tag})", r["k"], r["faithfulness"])
    pilot = runs / "g4-pilot-gpt2/final.json"
    if pilot.exists():
        for arm, members in json.loads(pilot.read_text())["arms"].items():
            for r in members:
                circuit_add(f"{arm} (pilot of 18 Nov)", r["k"], r["faithfulness"], flags="s")

    head = "| Arm (config name) | What it is | Selection trained | Weights added | Steps | Rate | " + " | ".join(
        f"{A.MODEL_NAMES[model]} {share:.0%}" for model, share, _ in cols) + " |"
    rule = "|" + "---|" * (6 + len(cols))

    def table(value, title: str, with_meta: bool) -> None:
        print(f"\n### {title}\n")
        print(head if with_meta else "| Arm (config name) | " + " | ".join(f"{A.MODEL_NAMES[m]} {s:.0%}" for m, s, _ in cols) + " |")
        print(rule if with_meta else "|" + "---|" * (1 + len(cols)))
        group = None
        for key in sorted(rows, key=A.row_order):
            arm, variant = key
            if A.group_of(arm) != group:
                group = A.group_of(arm)
                print(f"| **{A.GROUPS[group]}** |" + " |" * ((5 if with_meta else 0) + len(cols)))
            cells = [""] * len(cols)
            for cell, members in rows[key].items():
                cells[col_of[cell]] = value(arm, variant, cell, members)
            for cell, names in failed.get(key, {}).items():
                if with_meta and cell in col_of:
                    cells[col_of[cell]] = (cells[col_of[cell]] + " " if cells[col_of[cell]] else "no result ") + "f"
            label = f"`{arm}`" + (f" ({variant})" if variant else "")
            print("| " + " | ".join([label] + ([A.name_of(arm)] + meta(rows[key]) if with_meta else []) + cells) + " |")
        if with_meta:
            print(f"| **{A.GROUPS[-1]}** (cells: faithfulness on MIB IOI, higher is better; not KL) |" + " |" * (5 + len(cols)))
            for label, found in circuit.items():
                cells = [""] * len(cols)
                for cell, c in found.items():
                    flags = ("1" if len(c["values"]) == 1 else "") + c["flags"]
                    cells[col_of[cell]] = f"{A.mean_spread(c['values'], 3)} ({len(c['values'])}) {flags}".strip()
                print("| " + " | ".join([label, "", "", "", "", ""] + cells) + " |")

    def kl_cell(arm, variant, cell, members) -> str:
        flags = A.cell_flags(members, cell[1], kept.get(cell), superseded(arm, variant, cell, members))
        return f"{A.mean_spread([A.scored(m['final'])['kl'] for m in members])} ({len(members)}) {flags}".strip()

    def loss_cell(arm, variant, cell, members) -> str:
        return A.mean_spread([A.scored(m["final"])["ce_delta"] for m in members], 3)

    print("Generated by `scripts/tables.py neuron-all` from `runs/`. Each cell: test KL at a matched count, mean ± standard "
          "deviation over seeds, (number of seeds), flags. An empty cell was never run. Selection trained: thresholds or gates; "
          "weights added: the add-on's matrices, scalars and offsets. Steps \"a + b\": b steps on a mask trained for a.")
    print("\nFlags: " + "; ".join(f"**{flag}** {text}" for flag, text in A.FLAGS.items()) + ".")
    print(f"\nThe rate the rate choice kept, by cell: " + ", ".join(
        f"{A.MODEL_NAMES[model]} {share:.0%}: {kept[(model, k)]:g}" for model, share, k in cols if (model, k) in kept) + ".")
    table(kl_cell, "Test KL at a matched count", True)
    table(loss_cell, "Loss increase (cross-entropy of the masked model less the model's, nats), same rows and cells", False)
    shown_later = sorted({A.run_key(f["run"])[1] for f in named if A.run_key(f["run"])[0] in A.T3 and A.run_key(f["run"])[1] in later})
    print(f"\nNot shown twice: T3's own runs of arms run again under the later plans ({', '.join(f'`{a}`' for a in shown_later)}). "
          f"Runs at a budget that is not a column ({len(outside)}: uniform top-k a little below and above each of T3's budgets): "
          f"{', '.join(sorted({A.run_key(n)[0] + '-' + A.run_key(n)[1] + '-K' + str(A.run_key(n)[2]) for n in outside}))}.")


def qwen3_tables(finals: list[dict], runs: Path) -> None:
    """The plan of 25 Nov for Qwen3-0.6B and Qwen3-1.7B: the four arms at the four shares at their kept rates, the
    count needed for a fixed KL, and sparse probing (``lsae.experiments.qwen3``, ``lsae.experiments.probing``)."""
    from lsae.experiments import allarms as A
    from lsae.experiments import neurons as N
    from lsae.experiments import probing as P
    from lsae.experiments import qwen3 as Q

    def probing(name: str) -> dict | None:
        path = runs / name / "probing.json"
        return json.loads(path.read_text()) if path.exists() else None

    for setting in Q.SETTINGS:
        total = setting.n_layers * setting.n_neurons
        print(f"\n## {setting.model} ({setting.n_layers} layers x {setting.n_neurons:,} neurons)\n")
        print("### Rates kept (seed 42, validation KL at K)\n\n| Share | K | Mask at 0.1 | Mask at 0.01 | Kept | Correction, by rate | Kept |\n|---|---|---|---|---|---|---|")
        for k in setting.budgets:
            scores = {rate: Q._final(finals, Q.mask_config(setting, k, N.SEEDS[0], rate)["run"]["name"]) for rate in Q.MASK_RATES}
            shown = [f"{f['validation_matched']['kl']:.4f}" if f and "validation_matched" in f else "" for f in scores.values()]
            corr = Q._corrected_scores(finals, setting, k)
            kept = (Q.mask_rate(finals, setting, k), Q.corrected_rate(finals, setting, k))
            print(f"| {k / total:.0%} | {k:,} | {shown[0]} | {shown[1]} | {'' if kept[0] is None else format(kept[0], 'g')} | "
                  f"{', '.join(f'{rate:g}: {v:.4f}' for rate, v in sorted(corr.items()))} | {'' if kept[1] is None else format(kept[1], 'g')} |")
        for title, field, digits in (("Test KL at a matched count", "kl", 4), ("Loss increase (nats)", "ce_delta", 3)):
            print(f"\n### {title}: mean ± standard deviation over seeds (seeds)\n\n| Method | " + " | ".join(f"{k / total:.0%} (K = {k:,})" for k in setting.budgets) + " |")
            print("|---|" + "---|" * len(setting.budgets))
            for method in Q.METHODS:
                cells = []
                for k in setting.budgets:
                    arm = Q.arms(finals, setting, k)[method]
                    scores = Q.cell(finals, setting, arm, k) if arm else {}
                    off = [s for s, e in scores.items() if not N.on_target(e, k)]
                    cells.append(f"{A.mean_spread([e[field] for e in scores.values()], digits)} ({len(scores)}){' x' if off else ''}" if scores else "")
                print(f"| {method} | " + " | ".join(cells) + " |")
        print("\nx: a seed's matched count is more than 1% from K.")
        print("\n### Against top-k with the trained correction, by the rule of 19 Nov (lower in every seed, 15% on the mean)\n\n| Share | Learned mask | Learned mask + trained correction |\n|---|---|---|")
        for k in setting.budgets:
            names = Q.arms(finals, setting, k)
            theirs = Q.cell(finals, setting, names[Q.METHODS[1]], k) if names[Q.METHODS[1]] else {}
            cells = []
            for method in Q.METHODS[2:]:
                mine = Q.cell(finals, setting, names[method], k) if names[method] else {}
                if not all(s in mine and s in theirs for s in N.SEEDS):
                    cells.append("")
                    continue
                a, b = [mine[s]["kl"] for s in N.SEEDS], [theirs[s]["kl"] for s in N.SEEDS]
                lower = 1 - statistics.fmean(a) / statistics.fmean(b)
                standing = "beats" if all(x < y for x, y in zip(a, b)) and lower >= N.JOINT_BEATS else "is beaten" if all(
                    y < x for x, y in zip(a, b)) and statistics.fmean(b) <= (1 - N.JOINT_BEATS) * statistics.fmean(a) else "neither"
                cells.append(f"{lower:+.1%} ({standing})")
            print(f"| {k / total:.0%} | " + " | ".join(cells) + " |")
        print("\n### The count needed for a fixed KL (interpolated in log count against log KL; share of all neurons; times top-k alone's count)\n\n| Method | " + " | ".join(f"KL {level:g}" for level in Q.LEVELS) + " |")
        print("|---|" + "---|" * len(Q.LEVELS))
        top = Q.curve(finals, setting, Q.METHODS[0])
        base = {level: Q.count_for_kl(top, level) if len(top) == len(setting.budgets) else None for level in Q.LEVELS}
        for method in Q.METHODS:
            points, cells = Q.curve(finals, setting, method), []
            for level in Q.LEVELS:
                count = Q.count_for_kl(points, level) if len(points) == len(setting.budgets) else None
                if count is None:
                    cells.append("")
                elif isinstance(count, str):
                    cells.append("under 1%" if count == "under" else "over 30%")
                else:
                    ratio = f", x{count / base[level]:.2f}" if isinstance(base[level], float) else ""
                    cells.append(f"{count:,.0f} ({count / total:.1%}{ratio})")
            print(f"| {method} | " + " | ".join(cells) + " |")
        unmasked = probing(f"{setting.test}-unmasked-probe")
        print("\n### Sparse probing: mean test AUC over the datasets, by k (seed 42 of each arm; all MLP neurons, last token)\n")
        print("| Model probed | Share | Datasets | " + " | ".join(f"k = {k}" for k in P.KS) + " | Fits at exactly 0.5, k = 1 / 16 / 128 | Against the unmasked model at k = 16 (k = 128) | Against top-k alone at k = 16 (k = 128) |")
        print("|---|---|---|" + "---|" * (len(P.KS) + 3))

        def collapsed(found: dict) -> str:
            """Datasets whose probe gave a test AUC of exactly 0.5 (every coefficient zeroed by the chosen penalty)."""
            return " / ".join(str(sum(1 for rows in found["by_dataset"].values() for r in rows if r["k"] == k and r["test_auc"] == 0.5)) for k in (1, 16, 128))

        def versus(a: dict, b: dict | None) -> str:
            if b is None:
                return ""
            return " (".join(f"{r['mean']:+.3f} ± {r['se']:.3f}, {r['standing']}" for r in (P.paired(a["by_dataset"], b["by_dataset"], k) for k in (16, 128))) + ")"

        if unmasked:
            print(f"| Unmasked | 100% | {unmasked['datasets']} | " + " | ".join(f"{unmasked['mean_test_auc'][str(k)]:.3f}" for k in P.KS) + f" | {collapsed(unmasked)} | | |")
        for k in setting.budgets:
            names = Q.arms(finals, setting, k)
            topk = probing(f"{setting.test}-topk-uniform-K{k}-s{N.SEEDS[0]}")
            for method in Q.METHODS:
                found = probing(f"{setting.test}-{names[method]}-K{k}-s{N.SEEDS[0]}") if names[method] else None
                if found is None:
                    continue
                against_topk = versus(found, topk) if method != Q.METHODS[0] else ""
                print(f"| {method} | {k / total:.0%} | {found['datasets']} | " + " | ".join(f"{found['mean_test_auc'][str(kk)]:.3f}" for kk in P.KS)
                      + f" | {collapsed(found)} | {versus(found, unmasked)} | {against_topk} |")


TABLES = {"qwen3": qwen3_tables, "neuron-all": neuron_all_table, "neuron-rates": neuron_rate_table, "neuron-diagnosis": neuron_diagnosis_table, "neuron-drift": neuron_drift_table, "neuron-joint": neuron_joint_table, "gate4-pilot": gate4_pilot_table, "neuron-prices": neuron_price_tables, "neurons": neuron_tables, "neuron-ablations": neuron_ablation_tables, "dead-logs": dead_logs, "dead": dead_tables, "controller-reads": controller_reads, "high-l0": high_l0_tables, "scale": scale_tables, "finetune": finetune_tables, "finetune-pilot": pilot_tables,
          "crosslayer": crosslayer_tables, "controller": controller_tables, "sweep-reads": sweep_reads, "screen": screen_tables, "screen-long": screen_tables, "screen-wide": screen_tables,
          "screen-gpu": screen_tables, "screen-gpu-wide": screen_tables, "t1": t1_tables, "t1s": t1_tables, "t3": t3_tables, "t3q": t3_tables, "t4": t4_tables, "t5": t5_tables}


TEST_OF = {"qwen3": ("nq06", "nq17"), "neuron-all": ("ng", "ngl", "nq", "nql", "nq15", "nq15l", "t3", "t3q"), "neuron-rates": ("ng", "ngl", "nq", "nql", "nq15", "nq15l"), "neuron-diagnosis": ("nq", "ng"), "neuron-drift": ("nq", "nql"), "neuron-joint": ("ng", "ngl", "nq", "nql"), "gate4-pilot": ("ng",), "neuron-prices": ("ng", "t3", "nq", "t3q", "nq15", "nq15l"), "neurons": ("ng", "nq", "nq15", "ngl", "nql", "nq15l"), "neuron-ablations": ("ng", "ngl", "t3", "nq", "nql", "t3q"), "sweep-reads": "screen-gpu", "controller-reads": "controller", "dead-logs": "scale", "dead": ("dead", "scale")}  # a table that reads another test's runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("test", choices=sorted(TABLES))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()
    finals = [json.loads(p.read_text()) for p in sorted(args.runs.glob("*/final.json"))]
    wanted = TEST_OF.get(args.test, args.test)
    finals = [f for f in finals if f.get("test") in (wanted if isinstance(wanted, tuple) else (wanted,))]
    if not finals:
        print(f"no finished {args.test} runs in {args.runs}")
        return
    TABLES[args.test](finals, args.runs)


if __name__ == "__main__":
    main()
