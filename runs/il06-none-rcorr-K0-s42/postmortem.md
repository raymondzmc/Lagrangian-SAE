# Postmortem: il06-none-rcorr-K0-s42

Sections 1 to 6 were written from `digest.md` and `scripts/logq.py` before this run's test KL was read. (o) is observed, (i) is inferred. "digest c" means section c of this run's digest; a logq citation gives the metric and step.

## 1. Health

- (o) No neuron kept, as intended. No non-finite value, no spike window.
- (o) Not improving at the end by the rule (-0.52% over the last 10% of steps) [digest c].
- (o) Validation 2.6% below training.

## 2. Timeline

- (o) Bypass share at 90% at step 1550, re-mixing matrix at 2550, bypass matrix at 2900 [digest e].

## 3. Comparison

- (o) 1.56 nats against the 5% baseline's 0.309: **five times higher** [digest d]. Top-k alone with no correction is at 1.28 (run of 26 Nov), so a correction with no neurons is worse than 154 neurons a layer with no correction.

## 4. Predictions

- B true, within a factor of 2 of the baseline: **refuted** (factor 5.0).
- B false, above 1 nat: **confirmed**. The kept neurons carry most of the baseline's quality.
- output_share_from_kept_neurons 0 in every layer: **confirmed**.

## 5. Where the gap comes from

- (o) By layer: a linear map of the MLP's input replaces no layer well. Single-layer FVU is 1.28 on average (worse than writing the mean), and layer 2 alone costs 4.48 nats [per-layer single_layer_fvu and single_layer_kl, step 5000]. These are layers fitted to each other, read alone.

## 6. Surprises

- (o) With nothing else to use, the bypass carries 0.49 of a layer's output on average and up to 0.78 [per-layer output_share_from_bypass, step 5000].

## 7. Verdict

- **discard.** Test KL 1.5481. A diagnostic, not a candidate: it refutes B. Nothing follows from it.
