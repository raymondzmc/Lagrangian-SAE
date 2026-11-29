# Postmortem: il06-cutoff-track-rcorr-fresh-b1-lr0.0001-K1792-s0

Amendment 2's variable-count baseline, kept calibrated: an untrained magnitude cut-off per layer that moves 5% of the way to each batch's own cut-off, with the trained correction at 0.0001 (64 a layer, seed 0; Qwen3-0.6B, 40,000 fresh contexts). The count is K on average over tokens; nothing about the selection is trained. Sections 1 to 6 were written from the digest before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) The count holds: 1784 neurons a token on the probe batch at the end (-0.4% from K); scale at scoring 0.999 [digest c, d].
- (o) No non-finite value; 7 spike windows.
- (o) **Under-trained:** validation_kl changes by -4.6% over the last 20% of tokens.
- (o) Validation 2.8% below training over the last 10% of steps.

## 2. Timeline

- (o) Only the correction trains; the cut-offs follow the activations.

## 3. Comparison

- (o) **0.4089 at K on average; -5.7% against top-k with the correction (0.4337)**; the frozen form (0.3750) is -8.3% against this run, at matched tokens.
- (o) As first built (count drifting): 0.4064; tracked is +0.6% against it.

## 4. Predictions

- The scale at scoring within 3% of 1: **confirmed** (0.999).
- Below the drifting version at exactly K: **refuted** (+0.6%).
- Below top-k with the correction: **confirmed** (-5.7%).
- Above the frozen form: **confirmed** (the frozen form is -8.3%).

## 5. Where the gap comes from

- (o) The count varies by 381 neurons from token to token (standard deviation over probe tokens); inside a layer the largest magnitudes are kept.

## 6. Surprises

- (o) On Qwen3-0.6B keeping the cut-off calibrated changes the score at K little (+0.6%): the as-built run's correction, fitted at up to twice K, transfers to K almost without loss.

## 7. Verdict

- **baseline.** Test KL 0.4071 at K on average: -5.9% against top-k with the correction (0.4326); the frozen form (0.3737) is -8.2% against this run; slopes -4.6% (this run) and -4.2% (top-k), under-trained. The variable-count baseline at this setting.
