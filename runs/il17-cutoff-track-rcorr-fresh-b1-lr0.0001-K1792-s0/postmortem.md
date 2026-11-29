# Postmortem: il17-cutoff-track-rcorr-fresh-b1-lr0.0001-K1792-s0

Amendment 2's variable-count baseline, kept calibrated: an untrained magnitude cut-off per layer that moves 5% of the way to each batch's own cut-off, with the trained correction at 0.0001 (64 a layer, seed 0; Qwen3-1.7B, 20,000 fresh contexts). The count is K on average over tokens; nothing about the selection is trained. Sections 1 to 6 were written from the digest before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) The count holds: 1763 neurons a token on the probe batch at the end (-1.6% from K); scale at scoring 0.999 [digest c, d].
- (o) No non-finite value; 20 spike windows.
- (o) **Under-trained:** validation_kl changes by -7.7% over the last 20% of tokens.
- (o) Validation 5.7% below training over the last 10% of steps.

## 2. Timeline

- (o) Only the correction trains; the cut-offs follow the activations.

## 3. Comparison

- (o) **0.5347 at K on average; -6.8% against top-k with the correction (0.5739)**; the frozen form (0.4743) is -11.3% against this run, at matched tokens.

## 4. Predictions

- The scale at scoring within 3% of 1: **confirmed** (0.999).
- Below top-k with the correction: **confirmed** (-6.8%).
- Above the frozen form: **confirmed** (the frozen form is -11.3%).

## 5. Where the gap comes from

- (o) The count varies by 364 neurons from token to token (standard deviation over probe tokens); inside a layer the largest magnitudes are kept.

## 6. Surprises

- (o) On Qwen3-1.7B keeping the cut-off calibrated matters (no as-built run at this setting against the as-built run).

## 7. Verdict

- **baseline.** Test KL 0.5380 at K on average: -6.4% against top-k with the correction (0.5748); the frozen form (0.4761) is -11.5% against this run; slopes -7.7% (this run) and -7.2% (top-k), under-trained. The variable-count baseline at this setting.
