# Postmortem: il06-cutoff-track-rcorr-fresh-b1-lr0.0001-K896-s42

Amendment 2's variable-count baseline, kept calibrated: an untrained magnitude cut-off per layer that moves 5% of the way to each batch's own cut-off, with the trained correction at 0.0001 (32 a layer, seed 42; Qwen3-0.6B, 40,000 fresh contexts). The count is K on average over tokens; nothing about the selection is trained. Sections 1 to 6 were written from the digest before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) The count holds: 895 neurons a token on the probe batch at the end (-0.1% from K); scale at scoring 1.004 [digest c, d].
- (o) No non-finite value; 3 spike windows.
- (o) **Under-trained:** validation_kl changes by -4.1% over the last 20% of tokens.
- (o) Validation 3.6% below training over the last 10% of steps.

## 2. Timeline

- (o) Only the correction trains; the cut-offs follow the activations.

## 3. Comparison

- (o) **0.5151 at K on average; -6.0% against top-k with the correction (0.5481)**; the frozen form (0.4585) is -11.0% against this run, at matched tokens.
- (o) As first built (count drifting): 0.5309; tracked is -3.0% against it.

## 4. Predictions

- The scale at scoring within 3% of 1: **confirmed** (1.004).
- Below the drifting version at exactly K: **confirmed** (-3.0%).
- Below top-k with the correction: **confirmed** (-6.0%).
- Above the frozen form: **confirmed** (the frozen form is -11.0%).

## 5. Where the gap comes from

- (o) The count varies by 199 neurons from token to token (standard deviation over probe tokens); inside a layer the largest magnitudes are kept.

## 6. Surprises

- (o) On Qwen3-0.6B keeping the cut-off calibrated changes the score at K little (-3.0%): the as-built run's correction, fitted at up to twice K, transfers to K almost without loss.

## 7. Verdict

- **baseline.** Test KL 0.5119 at K on average: -5.4% against top-k with the correction (0.5413); the frozen form (0.4544) is -11.2% against this run; slopes -4.1% (this run) and -3.8% (top-k), under-trained. The variable-count baseline at this setting.
