# Postmortem: il06-joint-cut-frozen-fresh-b1-K1792-s42

Round 6: the kept form (thresholds in the layer's cut-off, all from 1, rate 0.005, one-sided multiplier, the correction at 1e-4) with the kernel's width 0.5, 40,000 fresh contexts. Mask arms keep K neurons a token on average over tokens; top-k keeps the same count at every token. Sections 1 to 6 were written from the digest before this run's test KL was read. (o) observed, (i) inferred. Noise lines: 4.3% for one seed against the baseline, 2.9% for three-seed means; this arm's own data-order noise is about 0.3%.

## 1. Health

- (o) Count +63.6% from K at the end of training on the probe batch (2931); the common scale that brings the mean count to exactly K on validation rows is 1.3451; the multiplier ends at - [digest c, d].
- (o) No non-finite value; 5 spike windows.
- (o) **Under-trained:** validation_kl changes by -5.2% over the last 20% of tokens (top-k with the correction: -3.7%).
- (o) Validation 3.7% below training over the last 10% of steps.

## 2. Timeline

- (o) The re-mixing matrix reaches 90% of its change at step 2250 (kept form: 2200); nothing else trains.

## 3. Comparison

- (o) **0.4045 at K on average with the thresholds untrained (the cut-off rule alone, with the correction at 1e-4): -6.0% against top-k with the correction (0.4304); the kept form is -11.5% against this run at width 0.2 (0.3581) and -10.9% at width 0.5 (0.3605)**, 64 a layer, seed 42, matched tokens.
- (o) One trained threshold a layer (round 3): 0.3906. Old joint arm: 0.3807.

## 4. Predictions

- The count drifts from K as the correction trains: **confirmed** (+63.6% on the probe batch; scale at scoring 1.3451).
- Between top-k (0.4304) and one threshold a layer (0.3906): **confirmed** (0.4045).
- Within 4.3% of the kept form (under 0.374), so the thresholds' training adds nothing: **refuted**.
- At top-k or above: **refuted**.

## 5. Where the gap comes from

- (o) By token against the kept form (width 0.2): 0.293 against 0.323 after frequent tokens, 0.330 against 0.366 after rare ones; positions 1 to 15: 0.439 against 0.479 [logq, last step; the probe batch is 8 contexts, so a few percent here is noise].
- (o) The count varies by 564 neurons from token to token (standard deviation over probe tokens).

## 6. Surprises

- (o) Share of kept neurons inside own-count top-k 1.00 (1 by construction for a cut-off on magnitude; the kept form 0.863).

## 7. Verdict

- **baseline.** This run is Amendment 2's variable-count baseline at 64 a layer, 1e-4, seed 42. Test KL 0.4039 at 40,000 contexts: -5.7% against top-k with the correction (0.4282); the kept form at width 0.5 (0.3573) is -11.5% against it, at width 0.2 (0.3570) -11.6%; final slopes -5.2% (this run), -5.3% (kept form), -3.7% (top-k), all under-trained. As the remove-one ablation of the thresholds' training: training them is worth -10.9% on validation.
- Added 21:50 UTC: because this run's count drifted to 1.35 times K, it is scored far from where its correction trained, and the figures above overstate what the thresholds' training is worth. The baseline is run again with its cut-off kept calibrated (`cutoff-track-rcorr`); the ablation is read against that run.
