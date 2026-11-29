# Postmortem: il06-cutoff-track-rcorr-fresh-b1-lr0.0003-K3584-s42

Amendment 2's variable-count baseline, kept calibrated: an untrained magnitude cut-off per layer that moves 5% of the way to each batch's own cut-off, with the trained correction at 0.0003 (128 a layer, seed 42; Qwen3-0.6B, 40,000 fresh contexts). The count is K on average over tokens; nothing about the selection is trained. Sections 1 to 6 were written from the digest before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) The count holds: 3567 neurons a token on the probe batch at the end (-0.5% from K); scale at scoring 1.000 [digest c, d].
- (o) No non-finite value; 6 spike windows.
- (o) **Under-trained:** validation_kl changes by -9.2% over the last 20% of tokens.
- (o) Validation 1.8% above training over the last 10% of steps.

## 2. Timeline

- (o) Only the correction trains; the cut-offs follow the activations.

## 3. Comparison

- (o) **0.3856 at K on average; +15.5% against top-k with the correction (0.3339)**; the frozen form (0.2837) is -26.4% against this run, at matched tokens.
- (o) As first built (count drifting): 0.3881; tracked is -0.6% against it.
- (o) The grid at this count: 0.0001: 0.3069, 0.0003: 0.3856, 3e-05: 0.3054. Best: 3e-05.

## 4. Predictions

- The scale at scoring within 3% of 1: **confirmed** (1.000).
- Below the drifting version at exactly K: **confirmed** (-0.6%).
- Below top-k with the correction: **refuted** (+15.5%).
- Above the frozen form: **confirmed** (the frozen form is -26.4%).

## 5. Where the gap comes from

- (o) The count varies by 606 neurons from token to token (standard deviation over probe tokens); inside a layer the largest magnitudes are kept.

## 6. Surprises

- (o) On Qwen3-0.6B keeping the cut-off calibrated changes the score at K little (-0.6%): the as-built run's correction, fitted at up to twice K, transfers to K almost without loss.

## 7. Verdict

- **reference.** Test KL 0.3809 at K on average: +15.3% against top-k with the correction (0.3303); the frozen form (0.2823) is -25.9% against this run; slopes -9.2% (this run) and -3.9% (top-k), under-trained. Not this arm's rate at this count.
