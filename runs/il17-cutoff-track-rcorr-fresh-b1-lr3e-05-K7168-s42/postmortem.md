# Postmortem: il17-cutoff-track-rcorr-fresh-b1-lr3e-05-K7168-s42

Amendment 2's variable-count baseline, kept calibrated: an untrained magnitude cut-off per layer that moves 5% of the way to each batch's own cut-off, with the trained correction at 3e-05 (256 a layer, seed 42; Qwen3-1.7B, 20,000 fresh contexts). The count is K on average over tokens; nothing about the selection is trained. Sections 1 to 6 were written from the digest before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) The count holds: 7108 neurons a token on the probe batch at the end (-0.8% from K); scale at scoring 1.003 [digest c, d].
- (o) No non-finite value; 5 spike windows.
- (o) **Under-trained:** validation_kl changes by -4.5% over the last 20% of tokens.
- (o) Validation 8.2% below training over the last 10% of steps.

## 2. Timeline

- (o) Only the correction trains; the cut-offs follow the activations.

## 3. Comparison

- (o) **0.2646 at K on average; -10.3% against top-k with the correction (0.2952)**; the frozen form (0.2582) is -2.5% against this run, at matched tokens.

## 4. Predictions

- The scale at scoring within 3% of 1: **confirmed** (1.003).
- Below top-k with the correction: **confirmed** (-10.3%).
- Above the frozen form: **confirmed** (the frozen form is -2.5%).

## 5. Where the gap comes from

- (o) The count varies by 1440 neurons from token to token (standard deviation over probe tokens); inside a layer the largest magnitudes are kept.

## 6. Surprises

- (o) On Qwen3-1.7B keeping the cut-off calibrated matters (no as-built run at this setting against the as-built run).

## 7. Verdict

- **baseline.** Test KL 0.2659 at K on average: -10.1% against top-k with the correction (0.2958); the frozen form (0.2593) is -2.5% against this run; slopes -4.5% (this run) and -5.1% (top-k), under-trained. The variable-count baseline at this setting.
