# Postmortem: il17-cutoff-track-rcorr-fresh-b1-lr0.0001-K1792-s42

Amendment 2's variable-count baseline, kept calibrated: an untrained magnitude cut-off per layer that moves 5% of the way to each batch's own cut-off, with the trained correction at 0.0001 (64 a layer, seed 42; Qwen3-1.7B, 20,000 fresh contexts). The count is K on average over tokens; nothing about the selection is trained. Sections 1 to 6 were written from the digest before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) The count holds: 1768 neurons a token on the probe batch at the end (-1.3% from K); scale at scoring 1.005 [digest c, d].
- (o) No non-finite value; 24 spike windows.
- (o) **Under-trained:** validation_kl changes by -6.8% over the last 20% of tokens.
- (o) Validation 9.9% below training over the last 10% of steps.

## 2. Timeline

- (o) Only the correction trains; the cut-offs follow the activations.

## 3. Comparison

- (o) **0.5205 at K on average; -5.0% against top-k with the correction (0.5480)**; the frozen form (0.4727) is -9.2% against this run, at matched tokens.
- (o) As first built (count drifting): 0.6032; tracked is -13.7% against it.
- (o) The grid at this count: 0.0001: 0.5205, 0.0003: 0.6385, 1e-05: 0.5978, 3e-05: 0.5229. Best: 0.0001.

## 4. Predictions

- The scale at scoring within 3% of 1: **confirmed** (1.005).
- Below the drifting version at exactly K: **confirmed** (-13.7%).
- Below top-k with the correction: **confirmed** (-5.0%).
- Above the frozen form: **confirmed** (the frozen form is -9.2%).

## 5. Where the gap comes from

- (o) The count varies by 394 neurons from token to token (standard deviation over probe tokens); inside a layer the largest magnitudes are kept.

## 6. Surprises

- (o) On Qwen3-1.7B keeping the cut-off calibrated matters (-13.7% against the as-built run).

## 7. Verdict

- **baseline.** Test KL 0.5191 at K on average: -5.2% against top-k with the correction (0.5475); the frozen form (0.4726) is -9.0% against this run; slopes -6.8% (this run) and -7.2% (top-k), under-trained. The variable-count baseline at this setting.
