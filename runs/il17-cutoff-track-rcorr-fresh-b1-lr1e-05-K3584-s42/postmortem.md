# Postmortem: il17-cutoff-track-rcorr-fresh-b1-lr1e-05-K3584-s42

Amendment 2's variable-count baseline, kept calibrated: an untrained magnitude cut-off per layer that moves 5% of the way to each batch's own cut-off, with the trained correction at 1e-05 (128 a layer, seed 42; Qwen3-1.7B, 20,000 fresh contexts). The count is K on average over tokens; nothing about the selection is trained. Sections 1 to 6 were written from the digest before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) The count holds: 3547 neurons a token on the probe batch at the end (-1.0% from K); scale at scoring 1.004 [digest c, d].
- (o) No non-finite value; 1 spike windows.
- (o) **Under-trained:** validation_kl changes by -0.7% over the last 20% of tokens.
- (o) Validation 5.0% below training over the last 10% of steps.

## 2. Timeline

- (o) Only the correction trains; the cut-offs follow the activations.

## 3. Comparison

- (o) **0.4061 at K on average; +0.3% against top-k with the correction (0.4049)**; the frozen form (0.3487) is -14.1% against this run, at matched tokens.
- (o) As first built (count drifting): 0.4372; tracked is -7.1% against it.
- (o) The grid at this count: 0.0001: 0.4175, 0.0003: 0.5892, 1e-05: 0.4061, 3e-05: 0.3684. Best: 3e-05.

## 4. Predictions

- The scale at scoring within 3% of 1: **confirmed** (1.004).
- Below the drifting version at exactly K: **confirmed** (-7.1%).
- Below top-k with the correction: **refuted** (+0.3%).
- Above the frozen form: **confirmed** (the frozen form is -14.1%).

## 5. Where the gap comes from

- (o) The count varies by 850 neurons from token to token (standard deviation over probe tokens); inside a layer the largest magnitudes are kept.

## 6. Surprises

- (o) On Qwen3-1.7B keeping the cut-off calibrated matters (-7.1% against the as-built run).

## 7. Verdict

- **reference.** Test KL 0.4051 at K on average: -0.3% against top-k with the correction (0.4063); the frozen form (0.3498) is -13.7% against this run; slopes -0.7% (this run) and -5.4% (top-k), under-trained. Not this arm's rate at this count.
