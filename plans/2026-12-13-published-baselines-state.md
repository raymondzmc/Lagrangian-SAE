# Published baselines: state (14 Dec 2026, 02:20 UTC)

Brief: `2026-12-13-published-baselines.md` (the 17:35 PT revision). Goal set by the lead author on 13 Dec: run the
plan to the end of stage E, so that the full Qwen3-0.6B results exist.

## Where it stands

- Stages A, B and D are running; C waits for M1's memory reading. Code and unit tests: commits `2a9f98e` and
  `6c4c22e` (944 tests pass).
- Machines (label, instance, card, $/h; all rented 01:58 to 02:15 UTC on 14 Dec):
  - `pb-a` 65745917, L40S, 0.748, deadline 420 min: the full-size check of every arm, M3 (P) at the four budgets
    with benchmarks, R1 without and with a leading BOS. Built its token file itself (23 min).
  - `pb-b1` 65747758, RTX 4090, 0.384: the full-size check (M2, M3 (C), M3 (P), then M1 to see whether it fits
    24 GB), then M2 at 32 s42, 64 s0, 128 s1.
  - `pb-b2` 65748423, 0.411: M2 at 64 s42, 128 s0, 256 s1. `pb-b3` 65748430, 0.424: M2 at 128 s42, 256 s0, 32 s1.
    `pb-b4` 65748438, 0.421: M2 at 256 s42, 32 s0, 64 s1.
  - `pb-d1` 65748450, 0.398: M3 (C) at 64 and 32, seed 42. `pb-d2` 65748458, 0.422: M3 (C) at 128 and 256.
  - Every machine but `pb-a` got the token file from the laptop (80 s, in place of 23 min) and runs its own arm's
    100-step check first; its runs start only if the check's files appear. Deadlines 240 min.
- Each run is followed on its machine by its benchmark scoring (`scripts/remote/queue_scored.sh`).
- Waiting for a postmortem: nothing yet.
- Money: credit $199.80 at 01:36 UTC on 14 Dec. Committed so far: 7 machines, about $3.2 an hour together.
  Cap $40, no approvals inside it.

## Next three actions

1. Read `pb-b1`'s check (M1's peak memory and step time decide stage C's card); rent stage C.
2. Fetch each machine as it finishes (`fleet.py fetch`, then `destroy --finished`); digest and postmortem per run.
3. Stage E for any arm that is close (`derive_published.py e`); then the report section and the tables.

B, C and D run side by side. The brief's order guards a stop for money; the whole plan is estimated at $15 to $22
against a cap of $40, so no table can be left half done by the cap.

Added to the brief's run list, to fill its main table: the paper's top-k alone row at the four budgets with its
checkpoint kept (`il06-topk-alone-ck-*`, nothing trained), so that its benchmarks can be scored. Not yet launched.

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
