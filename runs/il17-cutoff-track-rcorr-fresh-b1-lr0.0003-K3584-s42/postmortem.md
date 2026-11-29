# Postmortem: il17-cutoff-track-rcorr-fresh-b1-lr0.0003-K3584-s42

Amendment 2's variable-count baseline, kept calibrated: an untrained magnitude cut-off per layer that moves 5% of the way to each batch's own cut-off, with the trained correction at 0.0003 (128 a layer, seed 42; Qwen3-1.7B, 20,000 fresh contexts). The count is K on average over tokens; nothing about the selection is trained. Sections 1 to 6 were written from the digest before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) The count holds: 3533 neurons a token on the probe batch at the end (-1.4% from K); scale at scoring 1.003 [digest c, d].
- (o) No non-finite value; 24 spike windows.
- (o) **Under-trained:** validation_kl changes by -10.8% over the last 20% of tokens.
- (o) Validation 6.7% below training over the last 10% of steps.

## 2. Timeline

- (o) Only the correction trains; the cut-offs follow the activations.

## 3. Comparison

- (o) **0.5892 at K on average; +45.5% against top-k with the correction (0.4049)**; the frozen form (0.3487) is -40.8% against this run, at matched tokens.
- (o) As first built (count drifting): 0.5968; tracked is -1.3% against it.
- (o) The grid at this count: 0.0001: 0.4175, 0.0003: 0.5892, 1e-05: 0.4061, 3e-05: 0.3684. Best: 3e-05.

## 4. Predictions

- The scale at scoring within 3% of 1: **confirmed** (1.003).
- Below the drifting version at exactly K: **confirmed** (-1.3%).
- Below top-k with the correction: **refuted** (+45.5%).
- Above the frozen form: **confirmed** (the frozen form is -40.8%).

## 5. Where the gap comes from

- (o) The count varies by 667 neurons from token to token (standard deviation over probe tokens); inside a layer the largest magnitudes are kept.

## 6. Surprises

- (o) On Qwen3-1.7B keeping the cut-off calibrated matters (-1.3% against the as-built run).

## 7. Verdict

- **reference.** Test KL 0.5820 at K on average: +43.2% against top-k with the correction (0.4063); the frozen form (0.3498) is -39.9% against this run; slopes -10.8% (this run) and -5.4% (top-k), under-trained. Not this arm's rate at this count.
