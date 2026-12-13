# Why the learned mask drifts on Qwen2.5 at high shares

Plan: `plans/archive/2026-11-20-debug-high-percentage-activations` (lead author, 20 Nov). Date: 2026-11-21. Tables from
`python scripts/tables.py neuron-diagnosis`. Code: commit 8eb95e9.

## 1. Outcome

**The drift is noise in the per-neuron training signal, made large on Qwen by short contexts.** By the plan's table:
four times the batch removes the rise (x1.02, against x1.42) and ends at KL 0.127 instead of 0.194; a wider kernel
shrinks it (x1.13, end 0.149). Freezing the multiplier (x1.18) and giving each layer its own budget (x1.13) leave it.
A Qwen step scores 2,040 tokens (8 contexts of 256) against GPT-2's 8,184 (8 of 1,024), and a smaller share of them
sits near each threshold, so a Qwen neuron gets about 130 tokens of signal a step against GPT-2's 1,800 at the start.
Its gradient's mean over batches is 0.24 of its spread, against 2.48 on GPT-2. Adam turns that noise into full-size
steps. One seed per run: preliminary.

## 2. What was run

| Step | Runs | Cell | Seed | Notes |
|---|---|---|---|---|
| 0 | the learned mask again with 21 snapshots: the drifting cell and two healthy ones | Qwen2.5-0.5B 30% (K = 35,016); GPT-2 30% (11,064); Qwen2.5-0.5B 5% (5,832) | 42 | each snapshot scored at K (scale solved on 100 validation contexts, 400 others scored) |
| 1 | six measurements on frozen snapshots, at the start, at the drifting run's worst snapshot (step 1,500, 30% of training; the healthy runs at the same fraction) and at the end | the three above | 42 | `lsae.experiments.drift`; direction on 200 neurons and 32 contexts, consistency over 16 batches |
| 2 | one suspect removed per run: four times the batch (by accumulation, 5,000 steps, the data read four times); multiplier frozen at gate 1's final value (0.209, the hinge kept); one budget per layer; kernel 0.4; rate 0.01 for 20,000 steps; top-k with the correction, validation scored at 20 points | Qwen2.5-0.5B 30% | 42 | 11 snapshots each, scored at K |

10 runs and a 40-step full-size check of the measurements, on 5 rented RTX 4090s, .37 (plan: $4 to $6).

## 3. Results

| Run | What it is | Validation KL at K, by fraction of training (0, 10%, 20%, ... 100%) | Early low | Peak after it | End |
|---|---|---|---|---|---|
| nq-M-dual-snap-K35016-s42 | Qwen 30%, rate 0.1 (drifting) | 0.353 0.234 0.269 0.278 0.271 0.260 0.242 0.224 0.210 0.201 0.194 | 0.195 | 0.278 (x1.42) | 0.194 |
| ng-M-dual-snap-K11064-s42 | GPT-2 30% (healthy) | 0.738 0.062 0.062 0.062 0.061 0.061 0.060 0.059 0.058 0.057 0.057 | 0.061 | 0.062 (x1.01) | 0.057 |
| nq-M-dual-snap-K5832-s42 | Qwen 5% (healthy) | 3.855 1.007 0.988 0.983 0.965 0.957 0.932 0.918 0.900 0.892 0.880 | 0.988 | 0.988 (x1.00) | 0.880 |
| nq-M-dual-acc4-K35016-s42 | Qwen 30%, four times the batch | 0.353 0.183 0.187 0.185 0.179 0.166 0.153 0.143 0.136 0.130 0.127 | 0.183 | 0.187 (x1.02) | 0.127 |
| nq-M-dual-frozen-K35016-s42 | Qwen 30%, multiplier frozen | 0.353 0.237 0.273 0.279 0.276 0.259 0.243 0.225 0.212 0.203 0.195 | 0.237 | 0.279 (x1.18) | 0.195 |
| nq-M-dual-perlayer-snap-K35016-s42 | Qwen 30%, one budget per layer | 0.353 0.244 0.267 0.275 0.274 0.260 0.246 0.229 0.215 0.206 0.198 | 0.244 | 0.275 (x1.13) | 0.198 |
| nq-M-dual-bw0.4-K35016-s42 | Qwen 30%, kernel 0.4 | 0.353 0.202 0.229 0.227 0.220 0.206 0.189 0.174 0.163 0.156 0.149 | 0.202 | 0.229 (x1.13) | 0.149 |
| nq-M-dual-lr0.01-long-K35016-s42 | Qwen 30%, rate 0.01, four times the steps | 0.353 0.120 0.120 0.119 0.118 0.117 0.116 0.115 0.113 0.113 0.113 | 0.120 | 0.120 (x1.00) | 0.113 |
| nq-topk-uniform+rcorr-curve-K35016-s42 | Qwen 30%, top-k with the correction | 0.477 0.394 0.330 0.326 0.329 0.307 0.258 0.227 0.206 0.193 0.186 | 0.330 | 0.361 (x1.09) | 0.186 |

Measurements (medians over layers or neurons):

| Run | Point | Step | Threshold (median) | Step / threshold | Band share | Scored tokens a step | In-band tokens a neuron a step | Gradient mean / spread (KL) | Share under 0.5 | Sign agreement, estimate vs real | Rank correlation |
|---|---|---|---|---|---|---|---|---|---|---|---|
| nq-M-dual-snap-K35016-s42 | start | 0 | 1.16 | 0.086 | 0.064 | 2040 | 131 | 0.24 | 0.81 | 0.55 | 0.09 |
| nq-M-dual-snap-K35016-s42 | mid | 1500 | 1.38 | 0.072 | 0.061 | 2040 | 125 | 0.18 | 0.94 | 0.53 | 0.07 |
| nq-M-dual-snap-K35016-s42 | end | 5000 | 1.13 | 0.088 | 0.063 | 2040 | 129 | 0.18 | 0.94 | 0.49 | -0.04 |
| ng-M-dual-snap-K11064-s42 | start | 0 | 1.00 | 0.100 | 0.222 | 8184 | 1821 | 2.48 | 0.12 | 0.65 | 0.41 |
| ng-M-dual-snap-K11064-s42 | mid | 750 | 1.09 | 0.092 | 0.085 | 8184 | 694 | 0.29 | 0.73 | 0.56 | -0.04 |
| ng-M-dual-snap-K11064-s42 | end | 2500 | 1.04 | 0.097 | 0.109 | 8184 | 893 | 0.29 | 0.74 | 0.54 | 0.00 |
| nq-M-dual-snap-K5832-s42 | start | 0 | 3.03 | 0.033 | 0.010 | 2040 | 21 | 0.27 | 0.74 | 0.54 | 0.01 |
| nq-M-dual-snap-K5832-s42 | mid | 1500 | 4.22 | 0.024 | 0.010 | 2040 | 20 | 0.19 | 0.94 | 0.53 | 0.03 |
| nq-M-dual-snap-K5832-s42 | end | 5000 | 4.34 | 0.023 | 0.009 | 2040 | 19 | 0.20 | 0.95 | 0.51 | 0.02 |

At the middle point (the drifting run's worst snapshot; the healthy runs at the same fraction):

| Run | KL drifted / start | Most KL recovered by putting one layer back | Layers back, summed | Start choice at drifted budgets | Drifted choice at start budgets | Count per token, 1st / 10th percentile of K | KL, tenth with fewest / rest |
|---|---|---|---|---|---|---|---|
| nq-M-dual-snap-K35016-s42 | 0.281 / 0.347 | layer 1: +0.0099 | -0.009 | 0.364 | 0.289 | 0.78 / 0.90 | 0.219 / 0.284 |
| ng-M-dual-snap-K11064-s42 | 0.062 / 0.737 | layer 1: -0.0054 | -0.261 | 0.760 | 0.068 | 0.85 / 0.92 | 0.048 / 0.063 |
| nq-M-dual-snap-K5832-s42 | 0.990 / 3.833 | layer 12: -0.0153 | -1.017 | 3.707 | 1.035 | 0.56 / 0.75 | 0.795 / 1.004 |

"Band share": the share of a neuron's tokens within half the kernel width of its threshold, where the estimator
has a gradient. "In-band tokens a neuron a step": band share times scored tokens a step. "Gradient mean / spread":
per neuron, over 16 batches, then the median over neurons. "Sign agreement": for 200 neurons, the sign of the
estimator's derivative against the sign of the real change in KL when the threshold moves by 0.05 either way.

## 4. What this means for the plan

- **Step 0: the drift is real.** On fixed validation rows at a matched count, the Qwen 30% mask goes from 0.195 at
  5% of training to 0.278 at 30%, and ends at 0.194: after the first 5% the run gains nothing. GPT-2 30% and Qwen 5%
  fall throughout.
- **Noise, by the plan's table.** Four times the batch removes the rise and ends 35% lower (0.127, 16% under
  `L-pct`'s 0.151). The wider kernel, which gives each neuron more tokens of signal, shrinks it. The multiplier and
  the cross-layer budget are cleared. The damage is not in one layer (putting any one layer back recovers at most
  0.01) and not in the per-layer budgets (swapping budgets recovers nothing); no token is starved (the 1st
  percentile keeps 0.78 K, and tokens with fewer neurons have lower KL, not higher).
- **Why Qwen and not GPT-2:** the tokens of signal each neuron gets a step, 14 times fewer on Qwen at the start.
  Two causes multiply: Qwen's token file has 256-token contexts against GPT-2's 1,024 (chosen when Qwen's 152k
  vocabulary was found to limit memory), and at 30% fewer of a Qwen neuron's tokens sit near its threshold (6%
  against 22%). The plan's guess that Qwen's cut-off sits in a *denser* region is contradicted: it is sparser.
- **The rate-0.01 fix is real, not a delay.** Over 20,000 steps the validation KL falls from 0.120 to 0.113 and
  never rises. A rate ten times lower makes the noise's random walk ten times shorter.
- **Top-k with the correction does not drift.** On fixed rows its KL falls throughout (0.48 to 0.19, one bump of
  0.03). Its x1.56 "rise" in the last report came from training batches, and that caveat is withdrawn.
- **The estimator's direction for a single neuron is poor in every cell.** Sign agreement with the real effect is
  0.49 to 0.56 after the start everywhere, healthy cells included (0.65 only on GPT-2 at the start, where the rank
  correlation is 0.41), and the real effect is 3 to 160 times larger than the estimate (medians over the 200 neurons; 3 on GPT-2 at the start, 160 on Qwen 30% at the start). Since it holds in the
  healthy cells too, it does not explain the drift; it says that what training gets right, it gets in aggregate
  over many neurons and steps, not neuron by neuron.

For the method: the rate (or the tokens a step) must be set per model, chosen on validation. The fix that costs
nothing is rate 0.01; four times the batch costs four times the compute and does slightly worse (0.127 against 0.113).

## 5. Not run, and caveats

- **One seed for every run.** The curves are smooth and the differences large, but nothing here is three seeds.
- **Why Qwen 5% does not drift is not settled.** Its neurons get even fewer tokens of signal (about 20 a step) and
  its gradient is as noisy, yet its KL falls throughout. One candidate: its thresholds are three to four times larger,
  so a step of 0.1 is 2% to 3% of a threshold against 9% at 30%. Not tested.
- **The layer check was measured against the start, as the plan says, but the start (0.347) is worse than the
  drifted mask (0.281).** Putting a layer back to the start therefore cannot show where the drift's damage sits.
  The right reference is the best early snapshot (step 250, 0.195): about 10 minutes of GPU, not run.
- **The direction check is one move size (0.05) on 32 contexts.** Repeating it at another size, and on more
  contexts, would show how robust the 0.5 agreement and the size gap are. Not run.
- The four-times-the-batch run read the training data four times; the others read it once.
- The step 0 machine's first start failed because `fleet.py launch-script` builds no token files; I sent the Qwen
  file and built the GPT-2 one on the machine (hashes checked) and restarted it, about 10 minutes lost. The script
  path still has that gap.

## 6. Next

The rate-0.01 follow-up already proposed (three seeds at Qwen2.5-0.5B 5%, 30%, 50% and Qwen2.5-1.5B 5%, 30%; about
8 GPU-hours, $4 to $5), now with a mechanism behind it; it waits for the lead author's yes.
