# The rate choice in every cell, and the fair correction test

Plan: `plans/archive/2026-11-17-icml-neuron-basis.md`, addenda of 21 and 23 Nov (rules committed before the runs: b19fb95,
413ead8, 8128804). Date: 2026-11-24. Tables from `python scripts/tables.py neuron-rates`.

## 1. Outcome

**Rate choice: the high-share limit is not lifted.** With the thresholds' rate chosen per cell on validation between
0.1 and 0.01, the learned mask is ahead of the best untrained mask in all twelve cells, but at Qwen2.5-0.5B 30% and
50% and Qwen2.5-1.5B 30% by 25%, 14% and 22%, under the 30% in every seed that the rule calls a lead (unresolved,
fail, unresolved). Gate 1 read again with the chosen rate passes as before (GPT-2 small 5 of 5; Qwen2.5-0.5B 3 of 5,
its 10% lead up from 36% to 43%).

**Fair correction test (Qwen2.5-0.5B 30%): neither arm beats tuned top-k with the correction.** Rule: beats if KL is
lower in every seed and at least 15% lower on average. The joint arm (thresholds at 0.01 trained with the
correction) is 14.0% lower in every seed, one point short. The learned mask alone is 13% higher.

## 2. What was run

| Part | Runs | Commit |
|---|---|---|
| Rate 0.01, five Qwen cells (21 Nov) | 14, three of them rerun on 23 Nov after a machine hung in set-up; the momentum run | b19fb95 |
| Rate 0.01, remaining cells: GPT-2 small at five budgets, Qwen2.5-0.5B at 2% and 10% | 21 (five rerun after a GPU died) | 90814be |
| Validation KL at K for every learned run of the twelve cells, both rates | 72 scores | b19fb95, 90814be |
| Fair test pilots, seed 42, 5,000 steps: joint arm at correction rates 1e-5, 1e-4, 1e-3; top-k with the correction at 1e-5 | 4 | 90814be |
| Fair test, three seeds, 10,000 steps: joint arm and top-k with the correction, both at 1e-5 | 6 | cb5378f |

## 3. Results

| Model | K | Share | Validation KL at K, rate 0.1 | rate 0.01 | Rate kept | Best untrained | Lead by seed | Standing | At rate 0.1 | Rate 0.01's test KL against rate 0.1's |
|---|---|---|---|---|---|---|---|---|---|---|
| gpt2 | 732 | 2% | 0.6266 | 0.8194 | 0.1 | topk-greedy | +70%, +70%, +70% | lead | +70% (lead) | +31.1% |
| gpt2 | 1848 | 5% | 0.3231 | 0.4391 | 0.1 | topk-greedy | +79%, +80%, +80% | lead | +79% (lead) | +35.9% |
| gpt2 | 3684 | 10% | 0.2005 | 0.2472 | 0.1 | topk-greedy | +80%, +81%, +81% | lead | +81% (lead) | +22.7% |
| gpt2 | 11064 | 30% | 0.0575 | 0.0590 | 0.1 | topk-greedy | +69%, +70%, +70% | lead | +70% (lead) | +2.8% |
| gpt2 | 18432 | 50% | 0.0210 | 0.0209 | 0.01 | topk-greedy | +51%, +49%, +50% | lead | +50% (lead) | -0.2% |
| Qwen/Qwen2.5-0.5B | 2328 | 2% | 1.4461 | 1.7152 | 0.1 | topk-realloc | +60%, +60%, +60% | lead | +60% (lead) | +17.9% |
| Qwen/Qwen2.5-0.5B | 5832 | 5% | 0.8809 | 0.9101 | 0.1 | topk-greedy | +53%, +53%, +53% | lead | +53% (lead) | +3.1% |
| Qwen/Qwen2.5-0.5B | 11664 | 10% | 0.5596 | 0.5019 | 0.01 | L-pct | +43%, +43%, +43% | lead | +36% (lead) | -10.2% |
| Qwen/Qwen2.5-0.5B | 35016 | 30% | 0.1964 | 0.1134 | 0.01 | L-pct | +25%, +24%, +25% | unresolved | -30% (fail) | -41.9% |
| Qwen/Qwen2.5-0.5B | 58368 | 50% | 0.0916 | 0.0289 | 0.01 | L-pct | +14%, +14%, +13% | fail | -174% (fail) | -68.4% |
| Qwen/Qwen2.5-1.5B | 12544 | 5% | 0.7089 | 0.7777 | 0.1 | topk-realloc | +57%, +57%, +57% | lead | +57% (lead) | +8.8% |
| Qwen/Qwen2.5-1.5B | 75264 | 30% | 0.2273 | 0.0756 | 0.01 | L-pct | +22%, +22%, +22% | unresolved | -135% (fail) | -66.7% |

Cells read: 12 of 12. High-share limit lifted (lead at Qwen2.5-0.5B 30% and 50% and Qwen2.5-1.5B 30%): **False**

Fair correction test, Qwen2.5-0.5B K = 35016: correction rates chosen {'joint': 1e-05, 'topk': 1e-05}

| Arm | Seeds | Active, matched | KL | Lower than top-k with the correction by, by seed | Standing |
|---|---|---|---|---|---|
| M-dual+rcorr-joint-t0.01 | 3 | 35006 | 0.0866 ± 0.0002 | +14.0%, +13.9%, +14.0% | neither (mean +14.0%) |
| topk-uniform+rcorr-tuned | 3 | 35016 | 0.1007 ± 0.0002 |  |  |
| M-dual-lr0.01 | 3 | 35019 | 0.1139 ± 0.0001 | -13.3%, -13.3%, -12.9% | neither (mean -13.2%) |

Pilots (validation KL at the end of training): joint arm 0.089, 0.176, 0.609 at 1e-5, 1e-4, 1e-3; top-k with the
correction 0.104, 0.186, 0.656. Momentum (Adam's first moment 0.99, rate 0.1, Qwen2.5-0.5B 30%, seed 42): the
matched-count validation curve rises from 0.215 to 0.299 (x1.39; the rule asked for under x1.05) and ends at 0.199:
it does not remove the drift.

## 4. What this means for the plan

- **The rate choice belongs in the method and changes five cells.** Rate 0.01 is kept at GPT-2 50% (a tie), Qwen2.5-0.5B
  10%, 30%, 50% and Qwen2.5-1.5B 30%; rate 0.1 everywhere else, where 0.01 would cost 3% to 36%. No one rate serves
  every cell.
- **The paper's claim on Qwen at high shares** becomes: ahead of every untrained mask at every share, by 53% to 60%
  at 2% to 5%, 43% at 10%, and 14% to 25% from 30% up. Before, it lost from 30%.
- **The correction was undertuned everywhere we compared against it.** At this cell a correction rate of 1e-5 takes
  top-k with the correction from 0.174 to 0.101. Every earlier comparison with the correction, the 5% verdict of
  19 Nov included, used a grid whose lowest rate was 1e-4; at 5% the correction may be stronger than reported.
- **Learned thresholds add to a correction, by 14% here.** That is a consistent gain (every seed within 0.1 point)
  and one point under the bar, so by the rule the correction stays a competitor. The mask without a correction
  loses to tuned top-k with one at 30%, as it does at 5%.

## 5. Not run, and caveats

- **1e-5 is the edge of the correction grid** for both arms; a lower rate was not tried and could move both.
- **The correction's grid at the other cells was not extended.** The 5% comparisons (GPT-2 small, both Qwen models)
  still rest on {1e-4, 1e-3}.
- The re-allocated top-k baseline keeps its allocation from the rate-0.1 learned runs.
- Rate 0.01 was not run on GPT-2 with the convergence rule's doubling; its runs are at the base steps.
- Machines: one hung in set-up for its whole deadline on 21 Nov (three runs lost, rerun); one was kept idle to its
  deadline by a bad file list of mine; one GPU died and one replacement never answered on 23 Nov (five runs moved).
  Spend from 21 to 24 Nov: $18.80 (credit $109.61 to $90.81): $8.76 on the first rate wave against about $5
  estimated; reruns $0.81 (estimate $1.20); fair test $4.46 (cap $4.50); remaining cells $4.77 (cap $4, over by
  $0.77, the dead machines and the replacement).

## 6. Next

For the lead author: whether to extend the correction's grid downward at 5% on the three models (the comparison the
paper's "stronger class" paragraph rests on), before the paper states how far the correction is ahead.
