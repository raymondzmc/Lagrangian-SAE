# Postmortem: il06-topk-rcorr-K4312-s42

Sections 1 to 6 were written from `digest.md` and `scripts/logq.py` before this run's test KL was read. (o) is observed, (i) is inferred. "digest c" means section c of this run's digest; a logq citation gives the metric and step.

## 1. Health

- (o) Count exact at every token: 4312 of 4312 [digest c].
- (o) No non-finite value; 10 of 139 windows with a spike [digest c].
- (o) **Under-trained:** validation_kl still falls by 2.51% of itself over the last 10% of steps [digest c].
- (o) Validation is below training by 4.0% over the last 10% of steps (0.299 against 0.311): no over-fitting [digest c].

## 2. Timeline

- (o) Re-mixing matrix at 90% of its final change at step 2150, bypass matrix at step 2250 [digest e].
- (o) The correction's update-to-weight ratio is under 1e-4 only from step 4850, when the cosine schedule is near its floor [digest e].
- (o) Best probe KL is at the last step [digest e]. Between steps 220 and 1450 the probe KL does not improve (0.462, 0.508, 0.463, 0.435); it falls from 0.375 at step 2700 to 0.294 at step 5000 [digest f].
- (i) Most of the final quality arrives while the learning rate decays, which is what training limited by gradient noise looks like.

## 3. Comparison

- (o) Against the mask alone: 0.309 against 0.611 at exactly K, 49% lower [digest d].
- (o) Against the run of 26 Nov at this config and seed (0.306 at its own count, 400 contexts): within 1%, on other validation rows [digest d, round log].

## 4. Predictions

- Validation KL within 2% of the run of 26 Nov: **confirmed** (0.309 against 0.306).
- Correction at 90% of its final change before step 2500: **confirmed** (2150 and 2250).
- Bypass share higher at 1% and 5% than at 30%: **confirmed** (mean over layers 0.181, 0.149 and 0.033) [per-layer output_share_from_bypass, step 5000, the three baselines]. At 5% it is 0.15 to 0.33 in layers 0 to 9 and under 0.1 from layer 18 on [digest g].
- Still improving at the end: no. **Refuted**: it is (2.51%).

## 5. Where the gap comes from

- (o) By layer: the single-layer KL is largest in layers 0 to 5 (0.099 down to 0.053) and 27 (0.035) [digest g]. The 28 single-layer KLs sum to 0.90 against 0.294 with every layer replaced, so the corrections are fitted to each other and a layer replaced alone is not a fair measure of it (i).
- (o) By position: 0.422 on positions 1 to 15, 0.269 to 0.305 after [logq validation_kl_position_*, step 5000].
- (o) By token: 0.260 after frequent tokens, 0.325 after rare ones [logq validation_kl_frequent_tokens, validation_kl_rare_tokens, step 5000].

## 6. Surprises

- (o) The re-mixing matrix ends far from the identity: norm of (R - I) 2.7 to 3.7 in every layer, 17.6 over all [digest g, f], and only 0.10 of it lies in its 8 largest directions [logq correction_recon_top8_direction_share, step 5000]. It is a wholesale re-aiming of what the kept neurons write, not a low-rank fix.
- (o) Gradients are noise at this batch size: the correction's half-batch cosine is 0.08 at step 0, 0.15 at step 380 and 0.007 at step 5000 [logq correction_gradient_half_batch_cosine, il06-topk-rcorr-K4312-s42].
- (o) The kept set of a fixed top-k rule still changes by 0.2 per 100 steps at the end [digest e]: the activations of later layers move as the corrections before them train.

## 7. Verdict

- **baseline.** Test KL at exactly K 0.3070, the run of 26 Nov to four figures (0.3070). It is the 5% baseline at 5,000 steps. Next: the same run at 10,000 steps, because it is still improving by 2.5% per 500 steps at the end.
