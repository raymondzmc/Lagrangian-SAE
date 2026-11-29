# Postmortem: il17-cutoff-track-rcorr-fresh-b1-lr0.0001-K1792-s1

Amendment 2's variable-count baseline, kept calibrated: an untrained magnitude cut-off per layer that moves 5% of the way to each batch's own cut-off, with the trained correction at 0.0001 (64 a layer, seed 1; Qwen3-1.7B, 20,000 fresh contexts). The count is K on average over tokens; nothing about the selection is trained. Sections 1 to 6 were written from the digest before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) The count holds: 1765 neurons a token on the probe batch at the end (-1.5% from K); scale at scoring 1.001 [digest c, d].
- (o) No non-finite value; 26 spike windows.
- (o) **Under-trained:** validation_kl changes by -6.4% over the last 20% of tokens.
- (o) Validation 8.3% below training over the last 10% of steps.

## 2. Timeline

- (o) Only the correction trains; the cut-offs follow the activations.

## 3. Comparison

- (o) **0.5450 at K on average; -4.2% against top-k with the correction (0.5688)**; the frozen form (0.4621) is -15.2% against this run, at matched tokens.

## 4. Predictions

- The scale at scoring within 3% of 1: **confirmed** (1.001).
- Below top-k with the correction: **confirmed** (-4.2%).
- Above the frozen form: **confirmed** (the frozen form is -15.2%).

## 5. Where the gap comes from

- (o) The count varies by 350 neurons from token to token (standard deviation over probe tokens); inside a layer the largest magnitudes are kept.

## 6. Surprises

- (o) On Qwen3-1.7B keeping the cut-off calibrated matters (no as-built run at this setting against the as-built run).

## 7. Verdict

- **baseline.** Test KL 0.5423 at K on average: -4.4% against top-k with the correction (0.5672); the frozen form (0.4635) is -14.5% against this run; slopes -6.4% (this run) and -5.8% (top-k), under-trained. The variable-count baseline at this setting.
