# Final run matrix, rented part: the ablation grid on Qwen2.5-0.5B, and price reads on three models

Plan: `plans/archive/2026-11-17-icml-neuron-basis.md`, "If the route is ICML: final run matrix" (the ablation block on the
second model, and the price read on every model but Gemma-2-2B). Run on rented machines with the lead author's yes
of 19 Nov (cap $12, from the plan's reserve). Date: 2026-11-19. Tables from `python scripts/tables.py
neuron-ablations` and `neuron-prices`.

## 1. Outcome

**Gate 2's reading holds on the second model.** On Qwen2.5-0.5B at 5% and 10% active nothing stops the direction:
the learned mask leads one learned threshold per layer by 49% and 32%, and a static hard-concrete mask by 88% and
93%, in every seed. One multiplier per layer comes within 1% to 2%, as on GPT-2 small, so sharing the budget across
layers is again not the source. With dropped neurons at zero the lead over top-k under the same off value is 47% to
63%, so the gain is not tied to the mean off value; on this model the learned mask itself loses only 1% to 10% when
its dropped neurons go to zero.

**The price read is mixed on all three models,** as on GPT-2 alone: the marginal read and the exact toggle disagree
in rank (−0.12 to +0.41), and the spread is unbounded under both masks. One pattern holds across models and is
reported descriptively, with no rule: the width of the marginal read (90th minus 10th percentile) narrows under
learned thresholds by 25.7 times on GPT-2 small, 1.5 times on Qwen2.5-0.5B and 1.3 times on Qwen2.5-1.5B, in the
same order as the learned mask's gains at 5% (79%, 53%, 57% — the 1.5B gain does not fit the order).

**The fixed-coefficient sweep** at five multiples of the multiplier's own value misses the budget by 6.5% to 75% on
Qwen2.5-0.5B (17% to 73% on GPT-2 small); the multiplier lands within 1% in one run.

## 2. What was run

| Block | Runs | Commit(s) |
|---|---|---|
| Ablation grid on Qwen2.5-0.5B at K = 5,832 and 11,664: one threshold per layer, one multiplier per layer, zero off value (learned and top-k), three seeds; the fixed coefficient at 0.25 and 4 times (T3's sweep had 0.5, 1, 2, seed 0); the static gate's two pilots, then its chosen rate on three seeds | 30 + 6 (five rerun after a machine failed its GPU check) | 693da45, 7e68f7b, 1217724 |
| Price reads: top-k and the learned mask at 5% on Qwen2.5-0.5B (T3's runs) and Qwen2.5-1.5B (the doubled runs), three seeds | 12 | 693da45 |

Qwen reads use 1,800 test contexts (about 460,000 tokens) and an exact toggle on 200 neurons over 200 contexts
(100 on 1.5B, to stay inside the cap). Spend: $10.68 of the $12 approved; no machine is running.

## 3. Results


## gpt2

| Ablation | K | Learned mask's lead, by seed | Mean | Within 15% |
|---|---|---|---|---|
| M-layer | 1848 | +77.4%, +77.7%, +79.6% | +78.2% | no |
| M-layer | 3684 | +78.7%, +79.0%, +78.9% | +78.9% | no |
| M-dual-perlayer | 1848 | +1.0%, +1.2%, +1.0% | +1.0% | yes |
| M-dual-perlayer | 3684 | +1.9%, +1.7%, +1.6% | +1.7% | yes |
| HC-static | 1848 | +95.0%, +94.3%, +95.1% | +94.8% | no |
| HC-static | 3684 | +95.7%, +95.0%, +96.6% | +95.7% | no |
| M-dual-zero | 1848 | +22.0%, +21.2%, +21.7% | +21.6% | no |
| M-dual-zero | 3684 | +22.4%, +22.0%, +21.7% | +22.0% | no |

With dropped neurons at zero: the learned mask's lead over top-k under the same off value

| K | Off value | Lead by seed | Mean |
|---|---|---|---|
| 1848 | zero | +87.9%, +88.0%, +87.9% | +88.0% |
| 1848 | mean | +84.2%, +84.5%, +84.4% | +84.4% |
| 3684 | zero | +92.1%, +92.1%, +92.0% | +92.1% |
| 3684 | mean | +85.7%, +86.0%, +85.8% | +85.8% |

Stops the direction: none

### The fixed coefficient: where each value lands (seed 42, as trained)

| K | Factor | Coefficient | Active | Miss from K |
|---|---|---|---|---|
| 1848 | x0.25 | 4.92e-05 | 3196 | +73.0% |
| 1848 | x0.5 | 9.84e-05 | 2170 | +17.4% |
| 1848 | x1 | 0.000197 | 1456 | -21.2% |
| 1848 | x2 | 0.000394 | 955 | -48.3% |
| 1848 | x4 | 0.000787 | 631 | -65.8% |
| 1848 | interpolated | | 1857 | +0.5% |
| 3684 | x0.25 | 1.79e-05 | 6355 | +72.5% |
| 3684 | x0.5 | 3.57e-05 | 4365 | +18.5% |
| 3684 | x1 | 7.15e-05 | 2942 | -20.1% |
| 3684 | x2 | 0.000143 | 1946 | -47.2% |
| 3684 | x4 | 0.000286 | 1274 | -65.4% |
| 3684 | interpolated | | 3684 | +0.0% |

### The learned mask's allocation across layers, matched, mean over seeds

| K | Active by layer |
|---|---|
| 732 | 72, 47, 51, 59, 54, 58, 56, 60, 63, 65, 71, 70 |
| 1848 | 163, 113, 126, 144, 144, 151, 158, 154, 162, 160, 176, 189 |
| 3684 | 271, 214, 267, 284, 379, 356, 358, 309, 298, 287, 294, 357 |
| 11064 | 631, 960, 1008, 919, 1092, 1076, 1099, 950, 905, 791, 781, 841 |
| 18432 | 950, 1542, 1577, 1549, 1707, 1679, 1767, 1679, 1652, 1514, 1441, 1379 |

### Rank agreement of thresholds between seeds (Spearman over all neurons, mean over pairs)

- K = 732: 0.874
- K = 1848: 0.868
- K = 3684: 0.847
- K = 11064: 0.823
- K = 18432: 0.837

## Qwen/Qwen2.5-0.5B

| Ablation | K | Learned mask's lead, by seed | Mean | Within 15% |
|---|---|---|---|---|
| M-layer | 5832 | +48.9%, +48.8%, +48.6% | +48.8% | no |
| M-layer | 11664 | +31.4%, +31.3%, +32.3% | +31.7% | no |
| M-dual-perlayer | 5832 | +1.8%, +1.8%, +2.2% | +1.9% | yes |
| M-dual-perlayer | 11664 | +1.2%, +1.2%, +1.6% | +1.3% | yes |
| HC-static | 5832 | +88.0%, +87.5%, +87.3% | +87.6% | no |
| HC-static | 11664 | +92.7%, +92.9%, +92.0% | +92.5% | no |
| M-dual-zero | 5832 | +10.1%, +10.5%, +10.7% | +10.4% | yes |
| M-dual-zero | 11664 | +0.7%, +1.1%, +1.3% | +1.0% | yes |

With dropped neurons at zero: the learned mask's lead over top-k under the same off value

| K | Off value | Lead by seed | Mean |
|---|---|---|---|
| 5832 | zero | +63.2%, +63.0%, +63.0% | +63.1% |
| 5832 | mean | +54.5%, +54.4%, +54.3% | +54.4% |
| 11664 | zero | +47.3%, +46.9%, +47.0% | +47.1% |
| 11664 | mean | +41.1%, +40.9%, +40.8% | +40.9% |

Stops the direction: none

### The fixed coefficient: where each value lands (seed 0, as trained)

| K | Factor | Coefficient | Active | Miss from K |
|---|---|---|---|---|
| 5832 | x0.25 | 2.36e-05 | 10014 | +71.7% |
| 5832 | x0.5 | 4.72e-05 | 6222 | +6.7% |
| 5832 | x1 | 9.45e-05 | 3882 | -33.4% |
| 5832 | x2 | 0.000189 | 2435 | -58.2% |
| 5832 | x4 | 0.000378 | 1541 | -73.6% |
| 11664 | x0.25 | 8.89e-06 | 19783 | +69.6% |
| 11664 | x0.5 | 1.78e-05 | 12420 | +6.5% |
| 11664 | x1 | 3.55e-05 | 7696 | -34.0% |
| 11664 | x2 | 7.11e-05 | 4748 | -59.3% |
| 11664 | x4 | 0.000142 | 2965 | -74.6% |

### The learned mask's allocation across layers, matched, mean over seeds

| K | Active by layer |
|---|---|
| 2328 | 209, 81, 67, 68, 90, 68, 88, 104, 75, 83, 57, 64, 70, 81, 95, 131, 148, 77, 68, 126, 132, 79, 105, 163 |
| 5832 | 383, 195, 194, 189, 209, 203, 253, 283, 259, 228, 179, 182, 200, 231, 240, 336, 324, 202, 188, 286, 299, 201, 249, 316 |
| 11664 | 617, 405, 429, 430, 433, 460, 547, 581, 545, 478, 397, 381, 421, 477, 496, 658, 596, 431, 407, 542, 550, 398, 459, 523 |
| 35016 | 1395, 1168, 1274, 1330, 1346, 1489, 1625, 1577, 1490, 1364, 1265, 1134, 1271, 1410, 1506, 1823, 1736, 1581, 1555, 1722, 1667, 1399, 1392, 1471 |
| 58368 | 2138, 1965, 2104, 2190, 2294, 2483, 2551, 2525, 2419, 2297, 2222, 2066, 2236, 2379, 2510, 2773, 2745, 2675, 2671, 2807, 2751, 2538, 2457, 2532 |

### Rank agreement of thresholds between seeds (Spearman over all neurons, mean over pairs)

- K = 2328: 0.668
- K = 5832: 0.589
- K = 11664: 0.548
- K = 35016: 0.438
- K = 58368: 0.325

## Price reads, three models

| Run | Neurons read | Marginal p10 | p50 | p90 | 90th over 10th | Share at or under zero | Rank agreement with the exact toggle | Exact p10 | Exact p90 | Exact ratio | Average read (h) ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ng-topk-uniform-K1848-s0 | 36181 | -3.59e-03 | 5.36e-04 | 6.71e-03 | inf | 42% | +0.31 | -1.85e-02 | 1.63e-02 | inf | 30.2 |
| ng-topk-uniform-K1848-s1 | 36199 | -3.59e-03 | 5.21e-04 | 6.63e-03 | inf | 42% | +0.39 | -1.70e-02 | 1.68e-02 | inf | 30.3 |
| ng-topk-uniform-K1848-s42 | 36203 | -3.63e-03 | 5.28e-04 | 6.71e-03 | inf | 42% | +0.41 | -1.13e-02 | 1.95e-02 | inf | 30.4 |
| nq-topk-uniform-K5832-s0 | 116390 | -3.47e-04 | 1.17e-04 | 7.28e-04 | inf | 35% | -0.01 | -5.38e-02 | 6.50e-02 | inf | 9.4 |
| nq-topk-uniform-K5832-s1 | 116382 | -3.43e-04 | 1.19e-04 | 7.21e-04 | inf | 35% | +0.03 | -3.72e-02 | 4.07e-02 | inf | 9.4 |
| nq-topk-uniform-K5832-s42 | 116400 | -3.50e-04 | 1.19e-04 | 7.37e-04 | inf | 35% | +0.25 | -5.31e-02 | 2.92e-02 | inf | 9.4 |
| nq15-topk-uniform-K12544-s0 | 250494 | -2.13e-04 | 6.64e-05 | 4.34e-04 | inf | 35% | +0.19 | -5.53e-02 | 5.74e-02 | inf | 9.0 |
| nq15-topk-uniform-K12544-s1 | 250468 | -2.07e-04 | 6.67e-05 | 4.23e-04 | inf | 35% | -0.01 | -7.22e-02 | 7.85e-02 | inf | 8.9 |
| nq15-topk-uniform-K12544-s42 | 250476 | -2.12e-04 | 6.70e-05 | 4.31e-04 | inf | 35% | +0.09 | -8.60e-02 | 7.25e-02 | inf | 9.0 |
| nq15l-M-dual-K12544-s0 | 237853 | -1.86e-04 | 2.04e-05 | 2.97e-04 | inf | 34% | +0.00 | -5.63e-02 | 8.48e-02 | inf | 41.8 |
| nq15l-M-dual-K12544-s1 | 238150 | -1.81e-04 | 2.02e-05 | 2.91e-04 | inf | 34% | -0.05 | -5.15e-02 | 8.78e-02 | inf | 41.4 |
| nq15l-M-dual-K12544-s42 | 238199 | -1.81e-04 | 2.02e-05 | 2.94e-04 | inf | 34% | -0.05 | -7.15e-02 | 6.20e-02 | inf | 41.8 |
| t3-M-dual-K1848-s0 | 36715 | -1.29e-04 | 8.03e-05 | 2.75e-04 | inf | 26% | -0.12 | -1.41e-02 | 2.05e-02 | inf | 9.3 |
| t3-M-dual-K1848-s1 | 36718 | -1.23e-04 | 7.95e-05 | 2.72e-04 | inf | 26% | +0.10 | -1.32e-02 | 1.50e-02 | inf | 9.4 |
| t3-M-dual-K1848-s42 | 36725 | -1.34e-04 | 7.92e-05 | 2.68e-04 | inf | 26% | +0.02 | -1.38e-02 | 7.07e-03 | inf | 9.3 |
| t3q-M-dual-K5832-s0 | 112976 | -2.47e-04 | 5.28e-05 | 4.52e-04 | inf | 29% | -0.01 | -3.78e-02 | 4.58e-02 | inf | 25.6 |
| t3q-M-dual-K5832-s1 | 112966 | -2.49e-04 | 5.26e-05 | 4.45e-04 | inf | 28% | +0.06 | -6.41e-02 | 5.15e-02 | inf | 25.9 |
| t3q-M-dual-K5832-s42 | 112948 | -2.55e-04 | 5.35e-05 | 4.46e-04 | inf | 29% | +0.07 | -4.61e-02 | 4.27e-02 | inf | 25.5 |

- GPT-2 small: prediction read on the exact figures alone: the marginal read and the exact toggle disagree; on the exact figures alone: mixed. Width of the marginal read (90th minus 10th percentile): 1.03e-02 under top-k, 4.00e-04 under learned thresholds (25.7 times narrower)
- Qwen2.5-0.5B: prediction read on the exact figures alone: the marginal read and the exact toggle disagree; on the exact figures alone: mixed. Width of the marginal read (90th minus 10th percentile): 1.08e-03 under top-k, 6.98e-04 under learned thresholds (1.5 times narrower)
- Qwen2.5-1.5B: prediction read on the exact figures alone: the marginal read and the exact toggle disagree; on the exact figures alone: mixed. Width of the marginal read (90th minus 10th percentile): 6.40e-04 under top-k, 4.77e-04 under learned thresholds (1.3 times narrower)

## 4. What this means for the plan

Section 4 of the paper can state the ablation result on two models instead of one. Contribution 2 stays cut; the
narrowing of prices under learned thresholds can be shown as a description, with the caveat that the estimators
disagree.

## 5. Not run, and caveats

- **The interpolated fixed coefficient on Qwen was not run:** it would have taken the block past its $12 cap.
- **The static gate never reaches its budget in training on Qwen either** (about 102,000 open gates at the end
  against K = 5,832); inference keeps exactly K. As on GPT-2, the lead over it overstates the gap to a properly
  trained static gate, and the no-stop reading does not depend on it.
- **The price check compares different quantities** (the exact toggle re-decides later gates, the marginal read
  holds them), as the final review found; on 1.5B the toggle covers 25,600 tokens.
- Gemma-2-2B's price read and ablations, and the frozen-commit reruns of every headline number, wait for the cluster.

## 6. Next

The cluster: Gemma-2-2B (main result, price read, transcoder comparison) and the frozen-commit reruns.
