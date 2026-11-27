"""The improvement loop of 27 Nov (plans/2026-11-27-improvement-loop.md): its runs' configs.

Every run is one of the plan of 25 Nov's Qwen3 arms, or a variant of one, with the probe on
(``lsae.training.probe``): the last 8 validation contexts are the probe batch, the 592 before them are scored at
exactly K at the end (``validation_at_k``, what the loop chooses on; the first 400 validation contexts solve the
scale, as the matched scoring does), and five log-spaced snapshots are kept on the machine. Runs are named
``il06-<arm>-K<K>-s<seed>`` (``il17`` on Qwen3-1.7B), so none shares a name with a run of the earlier plans.

Round 1 is the diagnosis: the three arms of the report of 26 Nov again with the probe, and at 5% the runs that
separate the explanations in the round log.
"""

import copy
import json
from pathlib import Path

from lsae.experiments import neurons
from lsae.experiments.neurons import JOINT, LEARNED, SLOW_RATE
from lsae.training.probe import snapshot_fractions

SETTINGS = {"il06": neurons.QWEN3_06, "il17": neurons.QWEN3_17}
OLD = {"il06": "nq06", "il17": "nq17"}                  # the test whose finished runs a start or a reference comes from
PROBE_CONTEXTS = 8
DEEP_POINTS = 14
SEED = neurons.SEEDS[0]
# what the report of 26 Nov kept on Qwen3-0.6B, by K: the mask's rate and the correction's
KEPT_06 = {868: (0.1, 1e-4), 4312: (0.1, 1e-4), 8596: (SLOW_RATE, 1e-5), 25816: (SLOW_RATE, 1e-5)}


def probed(c: dict, test: str, arm: str, reference: str | None = None) -> dict:
    """``c`` as a run of the loop: renamed, the probe on, snapshots at five log-spaced steps."""
    c = copy.deepcopy(c)
    setting = SETTINGS[test]
    k = round(c["eval"]["matched"]["target_l0"])
    c["run"].update({"name": f"{test}-{arm}-K{k}-s{c['run']['seed']}", "test": test, "arm": arm})
    low, high = setting.val
    solve = c["eval"]["matched"]["contexts"]
    c["log"]["probe"] = {"rows": [high - PROBE_CONTEXTS, high], "deep_points": DEEP_POINTS,
                         "final_rows": [low + solve, high - PROBE_CONTEXTS],
                         "reference": None if reference is None else f"starts/{reference}"}
    trained = c["optim"].get("train_contexts", 0) > 0
    c["log"]["snapshot_at"] = snapshot_fractions(1 if trained else 0)
    return c


def old_name(test: str, arm: str, k: int, seed: int = SEED) -> str:
    return f"{OLD[test]}-{arm}-K{k}-s{seed}"


def mask_alone(test: str, k: int, rate: float) -> str:
    """The finished mask-alone run of 26 Nov at this cell and rate (a reference, or a start)."""
    return old_name(test, LEARNED if rate == neurons.LR else neurons.SLOW, k)


def baseline(test: str, k: int, seed: int, rate: float, arm: str = "topk-rcorr") -> dict:
    """Uniform top-k with the trained correction (re-mixing, bypass, offset), the correction trained at ``rate``."""
    return probed(neurons.config(f"topk-uniform+rcorr-{neurons.rate_tag(rate)}", SETTINGS[test], k, seed, lr=rate), test, arm)


def mask(test: str, k: int, seed: int, rate: float, arm: str = "mask") -> dict:
    c = neurons.config(LEARNED, SETTINGS[test], k, seed)
    c["optim"]["lr"] = rate
    return probed(c, test, arm)


def joint(test: str, k: int, seed: int, mask_rate: float, correction_rate: float, arm: str = "joint",
          form: str = "recon_skip") -> dict:
    """Thresholds and the correction trained together from the first step, the count held at K by the multiplier."""
    c = neurons.config(JOINT, SETTINGS[test], k, seed, lr=correction_rate)
    c["optim"]["lr"] = mask_rate
    c["trainable"]["correction"] = form
    return probed(c, test, arm, reference=mask_alone(test, k, mask_rate))


def frozen_mask(test: str, k: int, seed: int, mask_rate: float, correction_rate: float) -> dict:
    """The finished mask-alone run's thresholds, fixed, and the correction trained on top of them."""
    start = mask_alone(test, k, mask_rate)
    c = neurons.config("M-dual+rcorr", SETTINGS[test], k, seed, lr=correction_rate, start=start)
    return probed(c, test, "maskfrozen-rcorr", reference=start)


def top_k_variant(test: str, k: int, seed: int, rate: float, arm: str, per_layer: list[int] | None = None,
                  score: str | None = None, form: str = "recon_skip") -> dict:
    """The baseline with another fixed selection (an allocation across layers, a score, no neurons at all) or
    another form of the correction."""
    c = neurons.config(f"topk-uniform+rcorr-{neurons.rate_tag(rate)}", SETTINGS[test], k, seed, lr=rate)
    if per_layer is not None:
        if len(per_layer) != SETTINGS[test].n_layers:
            raise ValueError(f"{arm}: one count per layer, {len(per_layer)} given")
        c["trainable"]["mask"]["k"] = list(per_layer)
        c["eval"]["matched"]["target_l0"] = float(sum(per_layer))
    if score is not None:
        c["trainable"]["mask"].update({"score": score, "seed": seed})
    c["trainable"]["correction"] = form
    return probed(c, test, arm)


def allocation(final: dict, k: int) -> list[int]:
    """A finished run's kept count per layer at its matched scoring, as whole numbers that sum to ``k`` (the
    largest remainders are rounded up)."""
    shares = final["eval_matched"]["active_per_layer"]
    scaled = [v * k / sum(shares) for v in shares]
    whole = [int(v) for v in scaled]
    for layer in sorted(range(len(scaled)), key=lambda i: scaled[i] - whole[i], reverse=True)[:k - sum(whole)]:
        whole[layer] += 1
    return whole


def read_final(runs: Path, name: str) -> dict:
    return json.loads((Path(runs) / name / "final.json").read_text())


def timing_configs(test: str = "il06", n_steps: int = 100) -> list[dict]:
    """The full-size check before round 1: 100 steps of the three arms at 5% with the probe on, scored on a few
    contexts, so the probe's overhead and every file it writes are seen before a real run depends on them."""
    setting = SETTINGS[test]
    k = setting.budgets[1]
    out = []
    for c in (baseline(test, k, SEED, 1e-4, "topk-rcorr-check"), mask(test, k, SEED, neurons.LR, "mask-check"),
              joint(test, k, SEED, neurons.LR, 1e-4, "joint-check")):
        contexts = c["data"]["batch_contexts"] * c["optim"].get("accumulate", 1)
        c["optim"]["train_contexts"] = n_steps * contexts
        c["trainable"]["mask"].pop("average_from_step", None)
        c["log"].update({"validate_at": [1.0], "snapshot_at": [1.0]})
        c["log"]["probe"]["final_rows"] = [setting.val[0] + 400, setting.val[0] + 464]
        c["eval"].update({"split": "val", "contexts": setting.pilot_eval_contexts})
        out.append(c)
    return out


def round1_configs(runs: Path, test: str = "il06") -> list[dict]:
    """The diagnosis, seed 42 (the round log says what each run separates):

    - at 1%, 5% and 30%: the tuned baseline, the mask alone and the joint arm of 26 Nov again, with the probe;
    - at 5%: the finished mask's thresholds fixed under a trained correction; the correction with no neuron kept;
      with 154 neurons a layer kept at random; the baseline and the joint arm with the bypass removed (re-mixing
      and offset only); top-k with the correction under the mask-alone run's and the joint run's split of K
      across layers.
    """
    setting = SETTINGS[test]
    out = []
    for k in (setting.budgets[0], setting.budgets[1], setting.budgets[3]):
        mask_rate, correction_rate = KEPT_06[k]
        out += [baseline(test, k, SEED, correction_rate), mask(test, k, SEED, mask_rate),
                joint(test, k, SEED, mask_rate, correction_rate)]
    k = setting.budgets[1]
    mask_rate, rate = KEPT_06[k]
    out.append(frozen_mask(test, k, SEED, mask_rate, rate))
    out.append(top_k_variant(test, 0, SEED, rate, "none-rcorr", per_layer=[0] * setting.n_layers))
    out.append(top_k_variant(test, k, SEED, rate, "random-rcorr", score="random"))
    out.append(top_k_variant(test, k, SEED, rate, "topk-remix", form="recon"))
    out.append(joint(test, k, SEED, mask_rate, rate, arm="joint-remix", form="recon"))
    for arm, source in (("topk-maskalloc-rcorr", mask_alone(test, k, mask_rate)), ("topk-jointalloc-rcorr", old_name(test, JOINT, k))):
        out.append(top_k_variant(test, k, SEED, rate, arm, per_layer=allocation(read_final(runs, source), k)))
    return out
