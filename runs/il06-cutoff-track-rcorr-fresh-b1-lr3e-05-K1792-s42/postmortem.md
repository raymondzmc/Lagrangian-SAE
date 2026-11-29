# Postmortem: il06-cutoff-track-rcorr-fresh-b1-lr3e-05-K1792-s42

Amendment 2's variable-count baseline, kept calibrated: an untrained magnitude cut-off per layer that moves 5% of the way to each batch's own cut-off, with the trained correction at 3e-05 (64 a layer, seed 42; Qwen3-0.6B, 40,000 fresh contexts). The count is K on average over tokens; nothing about the selection is trained. Sections 1 to 6 were written from the digest before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) The count holds: 1785 neurons a token on the probe batch at the end (-0.4% from K); scale at scoring 1.003 [digest c, d].
- (o) No non-finite value; 0 spike windows.
- (o) **Under-trained:** validation_kl changes by -2.5% over the last 20% of tokens.
- (o) Validation 2.3% below training over the last 10% of steps.

## 2. Timeline

- (o) Only the correction trains; the cut-offs follow the activations.

## 3. Comparison

- (o) **0.4288 at K on average; -0.4% against top-k with the correction (0.4304)**; the frozen form (0.3605) is -15.9% against this run, at matched tokens.
- (o) As first built (count drifting): 0.4218; tracked is +1.7% against it.
- (o) The grid at this count: 0.0001: 0.3982, 0.0003: 0.4595, 3e-05: 0.4288. Best: 0.0001.

## 4. Predictions

- The scale at scoring within 3% of 1: **confirmed** (1.003).
- Below the drifting version at exactly K: **refuted** (+1.7%).
- Below top-k with the correction: **confirmed** (-0.4%).
- Above the frozen form: **confirmed** (the frozen form is -15.9%).

## 5. Where the gap comes from

- (o) The count varies by 426 neurons from token to token (standard deviation over probe tokens); inside a layer the largest magnitudes are kept.

## 6. Surprises

- (o) On Qwen3-0.6B keeping the cut-off calibrated changes the score at K little (+1.7%): the as-built run's correction, fitted at up to twice K, transfers to K almost without loss.

## 7. Verdict

- **reference.** Test KL 0.4283 at K on average: +0.0% against top-k with the correction (0.4282); the frozen form (0.3573) is -16.6% against this run; slopes -2.5% (this run) and -3.7% (top-k), under-trained. Not this arm's rate at this count.
