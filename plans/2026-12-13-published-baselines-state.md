# Published baselines: state (14 Dec 2026, 04:00 UTC)

Brief: `2026-12-13-published-baselines.md` (the 17:35 PT revision). Goal set by the lead author on 13 Dec: run the
plan to the end of stage E, so that the full Qwen3-0.6B results exist.

## Where it stands

- **Stage A: done but for R1 with a leading BOS** (running on `pb-a`). M3 (P) at the four budgets: 5.43, 4.75, 3.44,
  1.73 nats with each layer at K, worse than top-k alone (3.85, 2.63, 1.49, 0.80). At the Goodfire report's own P25
  to P75 band it costs 0.12 nats, so the rule is implemented as described and fails only this far out. R1 without
  BOS: 3.44 nats on its own checkpoint; its loading matches the model card (116 active features in total, 19.5%
  unexplained variance).
- **Stage B (M2): 6 of 12 runs in.** Seed 42: 0.5430, 0.4396, 0.3313 (two seeds), 0.2514 at 32 to 256, within 3% of
  top-k + trained correction either way.
- **Stage C (M1): 4 of 8 in.** 64 a layer on three seeds: 0.4459 (the method beats it by the rule, -18.5%); 128 on
  seed 42: 0.3324. It ends where top-k + trained correction ends. It needs 31 GB, so it runs on L40S cards.
- **Stage D (M3 (C)): 2 of 4 in.** 0.4779 at 64 and 0.3859 at 128 on seed 42 (each layer at K).
- **Stage E: decided.** M1 is close (24.7% above the method at 64 on seed 42; the line is 25%): its seeds 0 and 1
  at 32 and 256 are running (`pb-e1` to `pb-e3`; the fourth goes on `pb-a`). M3 (C) is not close (34% and 37%
  above at 64 and 128): no more seeds.
- Machines up (14 Dec, UTC): `pb-a` 65745917 L40S (R1 with BOS, then the band-share diagnostic); `pb-b1` to `pb-b4`
  65747758, 65748423, 65748430, 65748438 (M2, second and third runs); `pb-c1` to `pb-c4` 65752306, 65752309,
  65752311, 65752322 (M1, second runs); `pb-d1`, `pb-d2` 65748450, 65748458 (M3 (C) at 32 and 256); `pb-e1`,
  `pb-e2` 65761342, 65761346 (L40S) and `pb-e3` 65761348 (RTX 6000 Ada). `pb-x` 65753923 is destroyed ($0.39):
  it ran the home-regime check and the top-k alone rows.
- Postmortems written and indexed for every run fetched so far (19). Waiting: the runs still on machines.
- Money: credit $199.80 at 01:36 UTC. About $9 an hour is rented now; about $12 spent by 04:00. Cap $40.

## Next three actions

1. `pb-a`: fetch R1 with BOS and the band shares; then the single-precision error-term check of R1 (the bfloat16
   one gives 4.0e-4 nats, not zero) and M1 at 256 on seed 1.
2. Fetch each machine as it finishes (`ops/fetch_mine.sh` in the scratchpad: the stock fetch times out on the
   2,000 plot files shipped with the commit), verify its expected files (`ops/verify.py`), destroy it; digest,
   postmortem, index line per run.
3. M1's divergence test on each run's log; the report section in `reports/2026-12-12-consolidated-results.md`
   from `scripts/published_tables.py --write`; the final state and commit.

Added to the brief's run list: the paper's top-k alone row at the four budgets with its checkpoint kept (for its
benchmark scores; 64 and 128 reproduce the reported 2.6327 and 1.4917 exactly), and M3 (P) at the report's three
bands as a check of the implementation. Both without training, on `pb-x`.

## Rules in force that differ from the skill

- No approvals inside the $40 cap; no tuning of any baseline; no run on a model larger than Qwen3-0.6B.
- One postmortem per run, as the skill says; baselines are not changed after one.

## Appendix A.1 of Shabalin and Piotrowski on the rank-1 term (read 14 Dec, arXiv 2610.24521v1, HTML)

> "recon+skip+rank1 adds a per-neuron rank-1 contribution gated on the (sign-split) activation, with positive and
> negative-activation regimes receiving independent rank-1 vectors."

> "Optimization uses Muon [Liu et al., 2025] for 2D weight matrices and Adam for 1D parameters (biases and
> per-neuron rank-1 vectors)."

Figure 3(a): "Rank-1: above plus a per-neuron rank-1 contribution gated on activation." Section 2.1: "treat each
neuron as two features — one per sign of a_i". The paper gives no formula and no initialisation for the term. The
phrase "one-dimensional parameters" is not in it; the wording is "1D parameters".

**Reading chosen: reading 1, labelled "our reading of the rank-1 form".** Reason: the paper calls the rank-1 vectors
1D parameters trained with Adam, apart from the 2D matrices trained with Muon. Reading 2's vectors, one of size
d_model per neuron, form a matrix of d_mlp by d_model, which that sentence would have put with the matrices. So for
each layer and each sign there is a vector p of size d_mlp and a vector q of size d_model, and the layer's output
gains (sum of p_i over the kept neurons of that sign) times q. The sign is that of the neuron value a_i, as in the
paper's section 2.1.

A third reading fits the wording as well and is not one of the brief's two, so it is not run: one trained gain per
neuron and sign on the neuron's own output direction (a vector of size d_mlp per sign).

**One departure from the brief, forced.** The brief says the rank-1 parameters start at zero. With p and q both at
zero the term's gradient is exactly zero for both (each one's gradient is proportional to the other), so the term
would never train and the arm would be top-k + trained correction run again. q starts at zero and p at the usual
start of a low-rank term's first factor (uniform within 1/sqrt(d_mlp), as in LoRA), drawn from the run's seed. The
term is still exactly zero at the start, so the arm starts identical to the arm it extends, which is the reason the
brief gives for zero.

## Scoring at exactly K: what the existing routine does

The brief says `eval_matched` brings each layer's mean count to K. It does not: it multiplies every threshold of
the mask by one common factor until the total over the 28 layers is 28 K on the 400 validation contexts; a layer's
own count is left free (`evaluation/mask.py`, `solve_mask_scale`). The method and both cut-off arms were scored
that way.

For M3 the brief asks for one factor per layer. Both are computed for M3 and labelled: "each layer at K" (the
brief's rule for this arm, the headline and what the benchmarks are scored at) and "total at K" (the routine every
other threshold arm is scored by). An M3 arm counts as close if either number is.

## Other choices the sources leave open

- M1, "top-k alone" at its start: the Goodfire report zeroes dropped neurons, so M1 starts as top-k by |a| with
  zero fill. The paper's own top-k alone row (2.63 at 64) sets dropped neurons to their mean; the two differ, and
  M1's starting KL is reported.
- M1's optimiser: Adam with the fused step, which is AdamW at weight decay 0. The input and output embeddings are
  separate parameters in the library's copy of the model and both are trained.
- M3's percentile: with n calibration tokens and kept share f, round(f n / 2) values lie beyond each edge; an edge
  is halfway between two neighbouring calibration values. A value on an edge or inside the band is ablated.
- Health numbers: "validation KL at the start and at the end" is read from the probe batch (the 8 held-out
  contexts every run measures at step 0 and at its last step), because the existing runs' logs have no other
  validation number before training.

## Predictions, written before stage A (seed 42, test KL at exactly K, unless said)

For reference, three-seed means at 32 / 64 / 128 / 256: top-k + trained correction 0.5455 / 0.4310 / 0.3317 /
0.2539; the method 0.4557 / 0.3632 / 0.2856 / 0.2252.

1. **M2** is within 2% of top-k + trained correction at every budget on the three-seed mean, which is inside the
   three-seed noise line (2.9%). The method's lead over it is its lead over top-k + trained correction.
2. **M3 (P)** at 64 a layer is between 1.2 and 2.2 nats (my point guess 1.6), below top-k alone (2.63) and above
   the earlier mask alone (0.99), because its bands were never trained and a band symmetric in percentile spends
   half its budget on the side of a skewed neuron that carries little. Its count before rescaling is above K.
3. **M3 (C)** at 64 a layer is between 0.42 and 0.47 (point guess 0.44): worse than the fixed cut-off (0.4037) and
   the method at every budget, about where top-k + trained correction is. Close by the brief's rule: more likely
   than not (about 65%).
4. **R1** is 3 to 9 nats on its own checkpoint with top-1 agreement under 30% and benchmark accuracy near chance.
   On unmodified inputs its unexplained variance is near the model card's 23%.
5. **M1** starts above 4 nats at 64 a layer and ends at about 0.75 (0.5 to 1.1), above top-k + trained correction:
   a masked MLP has no linear path round its kept neurons, which the correction's bypass gives the other arms.
   Below the method at any budget: about one chance in five. Still improving at its last step.

The lead author's predictions are in section 7 of the brief.
