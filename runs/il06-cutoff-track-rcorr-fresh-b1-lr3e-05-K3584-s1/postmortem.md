# Postmortem: il06-cutoff-track-rcorr-fresh-b1-lr3e-05-K3584-s1

Amendment 2's variable-count baseline, kept calibrated: an untrained magnitude cut-off per layer that moves 5% of the way to each batch's own cut-off, with the trained correction at 3e-05 (128 a layer, seed 1; Qwen3-0.6B, 40,000 fresh contexts). The count is K on average over tokens; nothing about the selection is trained. Sections 1 to 6 were written from the digest before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) The count holds: 3559 neurons a token on the probe batch at the end (-0.7% from K); scale at scoring 1.000 [digest c, d].
- (o) No non-finite value; 0 spike windows.
- (o) **Under-trained:** validation_kl changes by -2.3% over the last 20% of tokens.
- (o) Validation 4.0% below training over the last 10% of steps.

## 2. Timeline

- (o) Only the correction trains; the cut-offs follow the activations.

## 3. Comparison

- (o) **0.3055 at K on average; -7.5% against top-k with the correction (0.3302)**; the frozen form (0.2869) is -6.1% against this run, at matched tokens.

## 4. Predictions

- The scale at scoring within 3% of 1: **confirmed** (1.000).
- Below top-k with the correction: **confirmed** (-7.5%).
- Above the frozen form: **confirmed** (the frozen form is -6.1%).

## 5. Where the gap comes from

- (o) The count varies by 732 neurons from token to token (standard deviation over probe tokens); inside a layer the largest magnitudes are kept.

## 6. Surprises

- (o) On Qwen3-0.6B keeping the cut-off calibrated changes the score at K little (no as-built run): the as-built run's correction, fitted at up to twice K, transfers to K almost without loss.

## 7. Verdict

- **baseline.** Test KL 0.3066 at K on average: -6.7% against top-k with the correction (0.3287); the frozen form (0.2846) is -7.1% against this run; slopes -2.3% (this run) and -5.8% (top-k), under-trained. The variable-count baseline at this setting.
