# Postmortem: il17-cutoff-track-rcorr-fresh-b1-lr0.0003-K1792-s42

Amendment 2's variable-count baseline, kept calibrated: an untrained magnitude cut-off per layer that moves 5% of the way to each batch's own cut-off, with the trained correction at 0.0003 (64 a layer, seed 42; Qwen3-1.7B, 20,000 fresh contexts). The count is K on average over tokens; nothing about the selection is trained. Sections 1 to 6 were written from the digest before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) The count holds: 1764 neurons a token on the probe batch at the end (-1.6% from K); scale at scoring 1.001 [digest c, d].
- (o) No non-finite value; 19 spike windows.
- (o) **Under-trained:** validation_kl changes by -9.5% over the last 20% of tokens.
- (o) Validation 6.7% below training over the last 10% of steps.

## 2. Timeline

- (o) Only the correction trains; the cut-offs follow the activations.

## 3. Comparison

- (o) **0.6385 at K on average; +16.5% against top-k with the correction (0.5480)**; the frozen form (0.4727) is -26.0% against this run, at matched tokens.
- (o) As first built (count drifting): 0.6910; tracked is -7.6% against it.
- (o) The grid at this count: 0.0001: 0.5205, 0.0003: 0.6385, 1e-05: 0.5978, 3e-05: 0.5229. Best: 0.0001.

## 4. Predictions

- The scale at scoring within 3% of 1: **confirmed** (1.001).
- Below the drifting version at exactly K: **confirmed** (-7.6%).
- Below top-k with the correction: **refuted** (+16.5%).
- Above the frozen form: **confirmed** (the frozen form is -26.0%).

## 5. Where the gap comes from

- (o) The count varies by 363 neurons from token to token (standard deviation over probe tokens); inside a layer the largest magnitudes are kept.

## 6. Surprises

- (o) On Qwen3-1.7B keeping the cut-off calibrated matters (-7.6% against the as-built run).

## 7. Verdict

- **reference.** Test KL 0.6355 at K on average: +16.1% against top-k with the correction (0.5475); the frozen form (0.4726) is -25.6% against this run; slopes -9.5% (this run) and -7.2% (top-k), under-trained. Not this arm's rate at this count.
