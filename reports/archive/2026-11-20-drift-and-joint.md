# The drift check and the joint correction test

Plan: `plans/archive/2026-11-17-icml-neuron-basis.md`, addenda of 19 Nov (the joint test, commit 0f650e7; the drift check,
6929f8f), both rules committed before any run. Date: 2026-11-20. Tables from `python scripts/tables.py neuron-drift`
and `python scripts/tables.py neuron-joint`.

## 1. Outcome

**Drift check: gap closed (one seed, preliminary).** With a threshold rate of 0.01 in place of 0.1 the learned mask
at Qwen2.5-0.5B 30% reaches test KL 0.114, 24.8% below one threshold per layer (`L-pct`, 0.151), where gate 1's run
was 28.7% above it. Rule: the variant with the lowest validation KL is read; fixed if at least 30% below `L-pct`,
gap closed if below by less, not fixed otherwise. The rise of the training KL after warm-up is gone (×1.06, against
×1.77 at rate 0.1).

**Joint test: the correction stays a stronger competitor.** Rule: the correction becomes part of the method if the
joint arm (thresholds and correction trained together) beats top-k with the correction at 5% on both models (KL
lower in every seed and at least 15% lower on average). It beats on GPT-2 at 5% (26% lower in every seed) and is
level on Qwen2.5-0.5B at 5% (+1.2% on average, one seed higher).

## 2. What was run

| Test | Runs | Model, K | Seeds | Steps | Configs | Commit |
|---|---|---|---|---|---|---|
| Drift check | learned mask at rate 0.01; at 0.03; kernel width 0.05; 500 steps | Qwen2.5-0.5B, 35,016 (30%) | 42 | 5,000 (500) | `configs/neurons-drift/` | 4ab290a |
| Joint test | `M-dual+rcorr-joint`: T3's learned-mask settings plus the published correction (y R + x S + b, R from the identity), both trained from the first step, correction at its comparator's rate (1e-4 in all four cells) | GPT-2 1,848 and 11,064; Qwen2.5-0.5B 5,832 and 35,016 | 42, 0, 1 | 5,000; 2,500; 5,000; 10,000 (the comparator's) | `configs/neurons-joint/` | 8696bfd |

16 runs on 7 rented RTX 4090s, $5.06 in all. Both read at a matched count on the test rows (2,000 contexts for Qwen,
1,000 for GPT-2), the count solved on the validation rows.

## 3. Results

### Drift check (Qwen2.5-0.5B, K = 35,016, seed 42)

`L-pct` at K = 35016: test KL 0.1514 (mean of three seeds); fixed at or below 0.1060.

| Run | Steps | Rate | Kernel | Validation KL, end | Test KL, matched | Active, matched | Lower than L-pct by | Training KL: lowest after warm-up, end, largest rise |
|---|---|---|---|---|---|---|---|---|
| nq-M-dual-K35016-s42 | 5000 | 0.1 | 0.2 | 0.1935 | 0.1948 | 35048 | -28.7% | 0.159, 0.198, x1.77 |
| nql-M-dual-K35016-s42 | 10000 | 0.1 | 0.2 | 0.1923 | 0.1968 | 35004 | -29.9% | 0.168, 0.196, x1.88 |
| nq-M-dual-lr0.01-K35016-s42 | 5000 | 0.01 | 0.2 | 0.1127 | 0.1138 | 35035 | +24.8% | 0.112, 0.114, x1.06 |
| nq-M-dual-lr0.03-K35016-s42 | 5000 | 0.03 | 0.2 | 0.1213 | 0.1224 | 35026 | +19.1% | 0.120, 0.122, x1.09 |
| nq-M-dual-bw0.05-K35016-s42 | 5000 | 0.1 | 0.05 | 0.3240 | 0.3250 | 34982 | -114.6% | 0.181, 0.328, x2.20 |
| nq-M-dual-short-K35016-s42 | 500 | 0.1 | 0.2 | 0.1696 | 0.1722 | 35016 | -13.7% | 0.148, 0.182, x1.37 |

Read (lowest validation KL): nq-M-dual-lr0.01-K35016-s42, test KL 0.1138, +24.8% against L-pct: **gap closed** (one seed: preliminary)

The first two rows are gate 1's runs, for reference. "Largest rise": the training KL in windows of 1% of the steps
after warm-up, the largest ratio of a window to the lowest window before it.

### Joint test

| Model | K | Arm | Seeds | Active, matched | KL | Joint lower by, by seed | Standing |
|---|---|---|---|---|---|---|---|
| gpt2 | 1848 | M-dual+rcorr-joint | 3 | 1836 | 0.1225 ± 0.0008 |  |  |
| gpt2 | 1848 | topk-uniform+rcorr | 3 | 1848 | 0.1659 ± 0.0001 | +26.0%, +26.7%, +25.8% | beats (mean +26.2%) |
| gpt2 | 1848 | M-dual+rcorr | 3 | 1841 | 0.2023 ± 0.0049 |  |  |
| gpt2 | 1848 | M-dual | 3 | 1840 | 0.3241 ± 0.0005 |  |  |
| gpt2 | 11064 | M-dual+rcorr-joint | 3 | 11054 | 0.0313 ± 0.0002 |  |  |
| gpt2 | 11064 | topk-uniform+rcorr | 3 | 11064 | 0.0365 ± 0.0010 | +13.4%, +12.6%, +16.9% | neither (mean +14.3%) |
| gpt2 | 11064 | M-dual+rcorr | 3 | 11059 | 0.0347 ± 0.0011 |  |  |
| gpt2 | 11064 | M-dual | 3 | 11052 | 0.0578 ± 0.0001 |  |  |
| Qwen/Qwen2.5-0.5B | 5832 | M-dual+rcorr-joint | 3 | 5831 | 0.4246 ± 0.0052 |  |  |
| Qwen/Qwen2.5-0.5B | 5832 | topk-uniform+rcorr | 3 | 5832 | 0.4300 ± 0.0155 | -1.6%, +4.3%, +0.8% | neither (mean +1.2%) |
| Qwen/Qwen2.5-0.5B | 5832 | M-dual+rcorr | 3 | 5831 | 0.4645 ± 0.0170 |  |  |
| Qwen/Qwen2.5-0.5B | 5832 | M-dual | 3 | 5831 | 0.8786 ± 0.0019 |  |  |
| Qwen/Qwen2.5-0.5B | 35016 | M-dual+rcorr-joint | 3 | 34993 | 0.2098 ± 0.0032 |  |  |
| Qwen/Qwen2.5-0.5B | 35016 | topk-uniform+rcorr | 3 | 35016 | 0.1742 ± 0.0041 | -21.6%, -19.8%, -20.0% | neither (mean -20.5%) |
| Qwen/Qwen2.5-0.5B | 35016 | M-dual+rcorr | 3 | 35011 | 0.1938 ± 0.0025 |  |  |
| Qwen/Qwen2.5-0.5B | 35016 | M-dual | 3 | 34990 | 0.1961 ± 0.0006 |  |  |

Rule (beats at 5% on both models): **the correction stays a stronger competitor**

`M-dual+rcorr` (the correction trained after the learned mask, which was itself trained off budget; gates 1 and 2) and
`M-dual` (the learned mask alone) are shown for reference and carry no rule. Training KL, largest rise after warm-up
(seed 42): joint 1.10 and 1.18 on GPT-2, 1.32 at Qwen 5%, 2.41 at Qwen 30%; top-k with the correction 1.14 at Qwen 5%
and 1.56 at Qwen 30%.

## 4. What this means for the plan

- **The loss from 30% on Qwen is at least partly a tuning failure.** Rate 0.1 was set on GPT-2 in T3 and carried to
  Qwen unchanged. On one seed a rate ten times lower turns a 29% loss to `L-pct` into a 25% lead, short of the 30%
  the plan calls a lead. If three seeds confirm it, and it holds at 50% and on Qwen2.5-1.5B, the paper's limit to
  low shares becomes a statement about the rate, and gate 1 on Qwen would read differently. Until then the
  paper's claim stays the one in the decision memo (low shares only).
- **Training thresholds and correction together pays only on GPT-2.** On GPT-2 at 5% the joint arm is 26% below
  top-k with the correction and 62% below the learned mask alone. On Qwen at 5% it is level with top-k with the
  correction: there the correction does nearly all the work (0.88 for the mask alone, 0.42 for either corrected arm).
  The paper's biggest threat stays where it was: on Qwen, a trained correction on plain top-k matches anything the
  learned thresholds add.
- The joint test's Qwen 30% cell ran at rate 0.1, the setting the drift check has just found poor there; its −20% is
  read as the rule fixed it, but it says little about the joint arm at a working rate.

## 5. Not run, and caveats

- **The drift check is one seed and one cell.** The rule called it preliminary; nothing is claimed from it alone.
- **The rate was chosen on one cell.** It has not been run at 5% or 10%, where rate 0.1 works and the lead is the
  paper's main result; a lower rate could cost something there.
- **The rise is not only the thresholds'.** Top-k with the correction, which trains no thresholds, also rises after
  warm-up at Qwen 30% (×1.56). Lowering the threshold rate removes the rise in the mask alone, but why training on
  Qwen at high shares rises at all is not understood.
- **The narrower kernel was much worse** (0.325) and the short schedule ended at 0.172. Neither was the read setting.
- One drift machine failed set-up; its two runs ran on another machine from the same commit. The collector started
  without the vast.ai key could not destroy the failed machine; it was destroyed by hand after 12 minutes ($0.09).
- The joint arm's count on the toy unit test sits under its budget, because the correction makes the bound slack.
  On the real models every joint cell is on target (within 0.7% of K).

## 6. Next

For the lead author's yes, the follow-up the drift rule names: the learned mask at rate 0.01 on three seeds at
Qwen2.5-0.5B 5%, 30% and 50% and Qwen2.5-1.5B 5% and 30% (14 runs; seed 42 at 0.5B 30% is done), the method's rate then
chosen per cell on validation between 0.1 and 0.01. Estimate about 8 GPU-hours, $4 to $5 with set-up.
